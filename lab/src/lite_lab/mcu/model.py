"""Tier 3 (lite-mcu) QAT INT8 PyTorch model and bit-exact integer-only C simulator.

Architecture (zero dynamic heap, zero FPU on ESP32):
  Sparse Signed Hash BoW (num_buckets x D) -> L2 Norm -> Residual TinyMLP (D -> H -> D) -> L2 Norm
  Output: 64d INT8 (`int8_t[64]`, 64 bytes) and 64-bit binary (`uint32_t[2]`, 8 bytes).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from numpy.typing import NDArray
from torch import Tensor, nn

from lite_lab.mcu.hash_tokenizer import MAX_NORM_BYTES, extract_hashed_features


def _fake_quant_sym_int8(x: Tensor) -> tuple[Tensor, Tensor]:
    """Symmetric per-tensor INT8 Straight-Through Estimator (range [-127, 127])."""
    max_abs = torch.max(torch.abs(x)).detach()
    scale = torch.clamp(max_abs / 127.0, min=1e-8)
    q = torch.clamp(torch.round(x / scale), -127.0, 127.0)
    dq = q * scale
    # STE: forward uses quantized values, backward passes gradients through
    return x + (dq - x).detach(), scale


class LiteMcuStudent(nn.Module):
    """PyTorch QAT micro-student distilled from EmbeddingGemma-300m for ESP32."""

    def __init__(
        self,
        *,
        num_buckets: int = 8192,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        l2_eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.num_buckets = num_buckets
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.l2_eps = float(l2_eps)

        self.embed = nn.Embedding(num_buckets, embedding_dim)
        self.fc1 = nn.Linear(embedding_dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, embedding_dim, bias=True)
        self.res_alpha = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.qat_enabled: bool = False

        nn.init.normal_(self.embed.weight, mean=0.0, std=0.08)
        nn.init.kaiming_uniform_(self.fc1.weight, a=math.sqrt(5.0))
        nn.init.zeros_(self.fc1.bias)
        nn.init.kaiming_uniform_(self.fc2.weight, a=math.sqrt(5.0))
        nn.init.zeros_(self.fc2.bias)

    def forward_sparse(
        self,
        bucket_ids: Tensor,
        signs: Tensor,
        offsets: Tensor,
    ) -> Tensor:
        """Encode a batch of variable-length sparse hash sequences -> L2-normalized [B, D].

        Args:
            bucket_ids: [TotalFeatures] int64 bucket indices
            signs: [TotalFeatures] float32 (+1.0 or -1.0)
            offsets: [B + 1] int64 CSR-style segment offsets
        """
        w_e = _fake_quant_sym_int8(self.embed.weight)[0] if self.qat_enabled else self.embed.weight
        w1 = _fake_quant_sym_int8(self.fc1.weight)[0] if self.qat_enabled else self.fc1.weight
        w2 = _fake_quant_sym_int8(self.fc2.weight)[0] if self.qat_enabled else self.fc2.weight

        batch_size = int(offsets.shape[0]) - 1
        device = w_e.device

        # Gather & signed sum per sample
        if bucket_ids.numel() > 0:
            gathered = w_e[bucket_ids] * signs.unsqueeze(-1)  # [TotalFeatures, D]
            seg_lengths = offsets[1:] - offsets[:-1]  # [B]
            seg_ids = torch.repeat_interleave(
                torch.arange(batch_size, device=device, dtype=torch.long),
                seg_lengths,
            )
            pooled = torch.zeros((batch_size, self.embedding_dim), device=device, dtype=w_e.dtype)
            pooled.index_add_(0, seg_ids, gathered)
        else:
            pooled = torch.zeros((batch_size, self.embedding_dim), device=device, dtype=w_e.dtype)

        # Length-invariant L2 normalization (matches integer isqrt L2 norm in C!)
        x0 = F.normalize(pooled, p=2, dim=-1, eps=self.l2_eps)  # [B, D]
        if self.qat_enabled:
            x0, _ = _fake_quant_sym_int8(x0)

        h1 = F.relu(F.linear(x0, w1, self.fc1.bias))  # [B, H]
        if self.qat_enabled:
            h1, _ = _fake_quant_sym_int8(h1)

        y = F.linear(h1, w2, self.fc2.bias)  # [B, D]
        alpha = torch.clamp(self.res_alpha, min=0.05, max=4.0)
        combined = y + alpha * x0  # [B, D]
        return F.normalize(combined, p=2, dim=-1, eps=self.l2_eps)


# ---------------------------------------------------------------------------
# Bit-exact Integer-Only Quantized Specification (100% identical to C11!)
# ---------------------------------------------------------------------------


def isqrt_u64(n: int) -> int:
    """Exact floor(sqrt(n)) for unsigned 64-bit integer matching C11 bit-for-bit."""
    if n <= 0:
        return 0
    return math.isqrt(n)


def div_round_i64(num: int, den: int) -> int:
    """Exact symmetric half-away-from-zero integer division matching C11."""
    if den <= 0:
        raise ValueError("Denominator must be positive")
    if num >= 0:
        return (num + (den // 2)) // den
    return -(((-num) + (den // 2)) // den)


def clamp_i8(val: int) -> int:
    if val > 127:
        return 127
    if val < -127:
        return -127
    return val


def quantize_multiplier_fixed(real_scale: float, shift: int = 20) -> tuple[int, int]:
    """Convert float scale to `(int32_mul, shift)` with `mul / 2^shift ≈ real_scale`."""
    if real_scale <= 0.0:
        return 0, shift
    # Adjust shift so multiplier sits comfortably in [2^14, 2^28] without int64 overflow
    eff_shift = shift
    while real_scale * float(1 << eff_shift) < 16384.0 and eff_shift < 30:
        eff_shift += 1
    while real_scale * float(1 << eff_shift) > 268435456.0 and eff_shift > 0:
        eff_shift -= 1
    mul = max(1, int(round(real_scale * float(1 << eff_shift))))
    return mul, eff_shift


@dataclasses.dataclass(frozen=True)
class QuantizedMcuWeights:
    """Immutable integer-only weight package exported to `.bin` / `.h` for ESP32."""

    num_buckets: int
    embedding_dim: int
    hidden_dim: int
    embed_i8: NDArray[np.int8]  # [num_buckets, D]
    w1_i8: NDArray[np.int8]  # [H, D]
    b1_i32: NDArray[np.int32]  # [H]
    w2_i8: NDArray[np.int8]  # [D, H]
    b2_i32: NDArray[np.int32]  # [D]
    mul1: int
    shift1: int
    mul2: int
    shift2: int
    res_mul: int
    res_shift: int


def quantize_student_to_int8(
    model: LiteMcuStudent,
    calibration_texts: list[str],
) -> QuantizedMcuWeights:
    """Convert trained QAT `LiteMcuStudent` into exact integer-only `QuantizedMcuWeights`."""
    model.eval()
    with torch.no_grad():
        e_f = model.embed.weight.detach().cpu().numpy().astype(np.float64)
        w1_f = model.fc1.weight.detach().cpu().numpy().astype(np.float64)
        b1_f = model.fc1.bias.detach().cpu().numpy().astype(np.float64)
        w2_f = model.fc2.weight.detach().cpu().numpy().astype(np.float64)
        b2_f = model.fc2.bias.detach().cpu().numpy().astype(np.float64)
        alpha_f = float(torch.clamp(model.res_alpha.detach().cpu(), min=0.05, max=4.0).item())

    # 1. Quantize embedding table E -> int8 (scale cancels out in L2 norm of x0!)
    s_e = max(float(np.max(np.abs(e_f))) / 127.0, 1e-8)
    embed_i8 = np.clip(np.round(e_f / s_e), -127, 127).astype(np.int8)

    # x0_i8 has exact scale s_x0 = 1.0 / 127.0 (unit-norm vector scaled by 127)
    s_x0 = 1.0 / 127.0

    # 2. Quantize W1, b1
    s_w1 = max(float(np.max(np.abs(w1_f))) / 127.0, 1e-8)
    w1_i8 = np.clip(np.round(w1_f / s_w1), -127, 127).astype(np.int8)
    s_acc1 = s_x0 * s_w1
    b1_i32 = np.round(b1_f / s_acc1).astype(np.int32)

    # Calibrate h1 post-ReLU max activation on training/calibration texts
    h1_max_acc = 1.0
    for txt in calibration_texts[:2000]:
        buckets, signs = extract_hashed_features(txt, num_buckets=model.num_buckets)
        if not buckets:
            continue
        acc = np.zeros((model.embedding_dim,), dtype=np.int64)
        for b_id, sg in zip(buckets, signs, strict=True):
            acc += int(sg) * embed_i8[b_id].astype(np.int64)
        sq = int(np.sum((acc * 16) ** 2))
        if sq == 0:
            continue
        nrm = max(1, isqrt_u64(sq))
        x0_q = np.array(
            [clamp_i8(div_round_i64(int(v) * 16 * 127, nrm)) for v in acc], dtype=np.int32
        )
        h1_acc = b1_i32.astype(np.int64) + (w1_i8.astype(np.int64) @ x0_q.astype(np.int64))
        h1_relu = np.maximum(h1_acc, 0)
        cur_max = float(np.max(h1_relu))
        if cur_max > h1_max_acc:
            h1_max_acc = cur_max

    # Target h1_q in [0, 127]: h1_q = round(h1_acc * (127 / h1_max_acc))
    real_m1 = 127.0 / max(h1_max_acc, 1.0)
    mul1, shift1 = quantize_multiplier_fixed(real_m1, shift=20)
    # Effective real scale of h1_q is s_h1 = s_acc1 / (mul1 / 2^shift1)
    s_h1 = s_acc1 / (float(mul1) / float(1 << shift1))

    # 3. Quantize W2, b2
    s_w2 = max(float(np.max(np.abs(w2_f))) / 127.0, 1e-8)
    w2_i8 = np.clip(np.round(w2_f / s_w2), -127, 127).astype(np.int8)
    s_acc2 = s_h1 * s_w2
    b2_i32 = np.round(b2_f / s_acc2).astype(np.int32)

    # 4. Combine y_acc * s_acc2 + alpha_f * (x0_q * s_x0) in common Q14 fixed-point domain
    #    out_acc[k] = round(y_acc[k] * (s_acc2 * 16384)) + round(x0_q[k] * (alpha_f * s_x0 * 16384))
    common_gain = 16384.0
    mul2, shift2 = quantize_multiplier_fixed(s_acc2 * common_gain, shift=20)
    res_mul, res_shift = quantize_multiplier_fixed(alpha_f * s_x0 * common_gain, shift=14)

    return QuantizedMcuWeights(
        num_buckets=model.num_buckets,
        embedding_dim=model.embedding_dim,
        hidden_dim=model.hidden_dim,
        embed_i8=embed_i8,
        w1_i8=w1_i8,
        b1_i32=b1_i32,
        w2_i8=w2_i8,
        b2_i32=b2_i32,
        mul1=mul1,
        shift1=shift1,
        mul2=mul2,
        shift2=shift2,
        res_mul=res_mul,
        res_shift=res_shift,
    )


class IntegerMcuSimulator:
    """Pure integer-only simulator matching `runtime/mcu-esp32/src/lite_mcu.c` bit-for-bit."""

    def __init__(self, weights: QuantizedMcuWeights) -> None:
        self.w = weights

    def encode_i8(self, text: str | bytes) -> NDArray[np.int8]:
        """Encode UTF-8 text -> exact `int8[D]` using zero floating-point operations."""
        d = self.w.embedding_dim
        h = self.w.hidden_dim
        buckets, signs = extract_hashed_features(
            text, num_buckets=self.w.num_buckets, max_norm_len=MAX_NORM_BYTES
        )
        if not buckets:
            return np.zeros((d,), dtype=np.int8)

        # 1. Sparse signed int32 accumulation
        acc = [0] * d
        e_table = self.w.embed_i8
        for b_id, sg in zip(buckets, signs, strict=True):
            row = e_table[b_id]
            if sg > 0:
                for i in range(d):
                    acc[i] += int(row[i])
            else:
                for i in range(d):
                    acc[i] -= int(row[i])

        # 2. Integer L2 normalization of pooled embedding -> x0_q in [-127, 127]
        sq_sum = 0
        for i in range(d):
            v = acc[i] * 16
            sq_sum += v * v
        if sq_sum == 0:
            return np.zeros((d,), dtype=np.int8)
        norm0 = max(1, isqrt_u64(sq_sum))
        x0_q = [clamp_i8(div_round_i64(acc[i] * 16 * 127, norm0)) for i in range(d)]

        # 3. FC1 (int8 x int8 -> int32) + ReLU + fixed-point requantization -> h1_q
        den1 = 1 << self.w.shift1
        h1_q = [0] * h
        w1 = self.w.w1_i8
        b1 = self.w.b1_i32
        for j in range(h):
            s = int(b1[j])
            w_row = w1[j]
            for i in range(d):
                s += x0_q[i] * int(w_row[i])
            if s <= 0:
                h1_q[j] = 0
            else:
                h1_q[j] = clamp_i8(div_round_i64(s * self.w.mul1, den1))

        # 4. FC2 + fixed-point residual skip -> out_acc
        den2 = 1 << self.w.shift2
        den_res = 1 << self.w.res_shift
        out_acc = [0] * d
        w2 = self.w.w2_i8
        b2 = self.w.b2_i32
        for k in range(d):
            s = int(b2[k])
            w_row = w2[k]
            for j in range(h):
                s += h1_q[j] * int(w_row[j])
            y_part = div_round_i64(s * self.w.mul2, den2)
            r_part = div_round_i64(x0_q[k] * self.w.res_mul, den_res)
            out_acc[k] = y_part + r_part

        # 5. Final exact Integer L2 normalization -> int8[-127, 127]
        sq_out = 0
        for k in range(d):
            sq_out += out_acc[k] * out_acc[k]
        if sq_out == 0:
            return np.zeros((d,), dtype=np.int8)
        norm_out = max(1, isqrt_u64(sq_out))
        out_i8 = [clamp_i8(div_round_i64(out_acc[k] * 127, norm_out)) for k in range(d)]
        return np.asarray(out_i8, dtype=np.int8)

    def encode_bits_u32(self, text: str | bytes) -> list[int]:
        """Pack sign(out_i8[i] >= 0) into little-endian uint32 words matching C11."""
        vec = self.encode_i8(text)
        n_words = (len(vec) + 31) // 32
        words = [0] * n_words
        for i, v in enumerate(vec):
            if int(v) >= 0:
                words[i >> 5] |= 1 << (i & 31)
        return words

    def encode_batch_i8(self, texts: list[str]) -> NDArray[np.int8]:
        return np.vstack([self.encode_i8(t) for t in texts]).astype(np.int8)

    def encode_batch_f32_from_i8(self, texts: list[str]) -> NDArray[np.float32]:
        arr = self.encode_batch_i8(texts).astype(np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return (arr / np.maximum(norms, 1e-12)).astype(np.float32)


def pack_weights_to_binary(weights: QuantizedMcuWeights) -> bytes:
    """Serialize `QuantizedMcuWeights` to immutable little-endian binary blob for ESP32 Flash.

    Header layout (64 bytes, all little-endian):
      [0..4]   magic = b"LMCU"
      [4..8]   version = 1 (uint32)
      [8..12]  num_buckets (uint32)
      [12..16] embedding_dim (uint32)
      [16..20] hidden_dim (uint32)
      [20..24] mul1 (int32)
      [24..28] shift1 (uint32)
      [28..32] mul2 (int32)
      [32..36] shift2 (uint32)
      [36..40] res_mul (int32)
      [40..44] res_shift (uint32)
      [44..48] payload_bytes (uint32)
      [48..64] reserved zero padding (16 bytes)
    Payload layout (exact contiguous order, 4-byte aligned):
      1. embed_i8: [num_buckets, embedding_dim] int8
      2. w1_i8:    [hidden_dim, embedding_dim]  int8
      3. b1_i32:   [hidden_dim]                 int32
      4. w2_i8:    [embedding_dim, hidden_dim]  int8
      5. b2_i32:   [embedding_dim]              int32
    """
    import struct

    payload = (
        np.ascontiguousarray(weights.embed_i8, dtype="<i1").tobytes()
        + np.ascontiguousarray(weights.w1_i8, dtype="<i1").tobytes()
        + np.ascontiguousarray(weights.b1_i32, dtype="<i4").tobytes()
        + np.ascontiguousarray(weights.w2_i8, dtype="<i1").tobytes()
        + np.ascontiguousarray(weights.b2_i32, dtype="<i4").tobytes()
    )
    header = struct.pack(
        "<4sIIIIiIiIiII16s",
        b"LMCU",
        1,
        weights.num_buckets,
        weights.embedding_dim,
        weights.hidden_dim,
        weights.mul1,
        weights.shift1,
        weights.mul2,
        weights.shift2,
        weights.res_mul,
        weights.res_shift,
        len(payload),
        b"\x00" * 16,
    )
    assert len(header) == 64
    return header + payload


def unpack_weights_from_binary(blob: bytes) -> QuantizedMcuWeights:
    """Deserialize binary blob back into `QuantizedMcuWeights` (round-trip integrity check)."""
    import struct

    if len(blob) < 64:
        raise ValueError("Binary blob shorter than 64-byte header")
    (
        magic,
        version,
        num_buckets,
        d,
        h,
        mul1,
        shift1,
        mul2,
        shift2,
        res_mul,
        res_shift,
        payload_bytes,
        _,
    ) = struct.unpack("<4sIIIIiIiIiII16s", blob[:64])
    if magic != b"LMCU" or version != 1:
        raise ValueError(f"Invalid LMCU header: magic={magic!r}, version={version}")
    if len(blob) != 64 + payload_bytes:
        raise ValueError(f"Payload length mismatch: expected {64 + payload_bytes}, got {len(blob)}")

    off = 64
    n_e = num_buckets * d
    embed_i8 = np.frombuffer(blob, dtype="<i1", count=n_e, offset=off).reshape(num_buckets, d)
    off += n_e
    n_w1 = h * d
    w1_i8 = np.frombuffer(blob, dtype="<i1", count=n_w1, offset=off).reshape(h, d)
    off += n_w1
    b1_i32 = np.frombuffer(blob, dtype="<i4", count=h, offset=off).copy()
    off += h * 4
    n_w2 = d * h
    w2_i8 = np.frombuffer(blob, dtype="<i1", count=n_w2, offset=off).reshape(d, h)
    off += n_w2
    b2_i32 = np.frombuffer(blob, dtype="<i4", count=d, offset=off).copy()
    off += d * 4
    if off != len(blob):
        raise ValueError(f"Unconsumed trailing bytes: {len(blob) - off}")

    return QuantizedMcuWeights(
        num_buckets=num_buckets,
        embedding_dim=d,
        hidden_dim=h,
        embed_i8=embed_i8.copy(),
        w1_i8=w1_i8.copy(),
        b1_i32=b1_i32,
        w2_i8=w2_i8.copy(),
        b2_i32=b2_i32,
        mul1=mul1,
        shift1=shift1,
        mul2=mul2,
        shift2=shift2,
        res_mul=res_mul,
        res_shift=res_shift,
    )


def summarize_mcu_footprint(weights: QuantizedMcuWeights) -> dict[str, Any]:
    """Compute exact Flash (.rodata) and static SRAM (arena_buf) footprint for ESP32."""
    blob = pack_weights_to_binary(weights)
    # Arena layout in C: 512B norm_buf + D*4B acc + D*1B x0 + H*1B h1 + D*4B out_acc + margin
    d = weights.embedding_dim
    h = weights.hidden_dim
    min_arena_bytes = 512 + d * 4 + d + h + d * 4 + 256
    return {
        "flash_bytes": len(blob),
        "flash_kb": round(len(blob) / 1024.0, 2),
        "min_sram_arena_bytes": min_arena_bytes,
        "min_sram_arena_kb": round(min_arena_bytes / 1024.0, 2),
        "bytes_per_vec_i8": d,
        "bytes_per_vec_1bit": d // 8,
    }
