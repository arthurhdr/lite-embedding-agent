"""Unit tests for Tier 3 (`lite-mcu`) dictionary-free FNV-1a hasher and integer simulator."""

from __future__ import annotations

import numpy as np

from lite_lab.mcu.hash_tokenizer import (
    extract_hashed_features,
    fnv1a_32_bytes,
    normalize_utf8_bytes,
)
from lite_lab.mcu.model import (
    IntegerMcuSimulator,
    LiteMcuStudent,
    div_round_i64,
    isqrt_u64,
    pack_weights_to_binary,
    quantize_student_to_int8,
    unpack_weights_from_binary,
)


def test_utf8_normalization_folds_pt_br_accents_and_handles_edge_cases() -> None:
    assert normalize_utf8_bytes("Ação, Coração & Exceção!".encode()) == b"acao coracao excecao"
    assert normalize_utf8_bytes("  Lâmpada   do  ESCRITÓRIO 30%  ".encode()) == (
        b"lampada do escritorio 30"
    )
    assert normalize_utf8_bytes(b"") == b""
    assert normalize_utf8_bytes(b"   \t\n!!!???  ") == b""
    # Truncation safety at max_len - 1
    long_raw = b"a" * 1000
    assert len(normalize_utf8_bytes(long_raw, max_len=64)) == 63


def test_fnv1a_and_signed_hash_features_are_deterministic_and_bounded() -> None:
    h1 = fnv1a_32_bytes(b"luz", 0x77)
    h2 = fnv1a_32_bytes(b"luz", 0x77)
    assert h1 == h2
    assert 0 <= h1 <= 0xFFFFFFFF

    buckets, signs = extract_hashed_features("apagar as luzes do escritório", num_buckets=4096)
    assert len(buckets) > 10
    assert len(buckets) == len(signs)
    assert all(0 <= b < 4096 for b in buckets)
    assert all(s in (-1, 1) for s in signs)

    # Empty / punctuation-only returns empty feature lists
    assert extract_hashed_features("", num_buckets=4096) == ([], [])
    assert extract_hashed_features("!!!   ???", num_buckets=4096) == ([], [])


def test_integer_math_helpers_and_binary_roundtrip() -> None:
    assert isqrt_u64(0) == 0
    assert isqrt_u64(1) == 1
    assert isqrt_u64(15) == 3
    assert isqrt_u64(16) == 4
    assert isqrt_u64(10**12) == 10**6

    assert div_round_i64(5, 2) == 3
    assert div_round_i64(-5, 2) == -3
    assert div_round_i64(0, 7) == 0

    model = LiteMcuStudent(num_buckets=256, embedding_dim=64, hidden_dim=32)
    q_weights = quantize_student_to_int8(model, ["acender luz", "turn off lights"])
    blob = pack_weights_to_binary(q_weights)
    restored = unpack_weights_from_binary(blob)

    assert np.array_equal(q_weights.embed_i8, restored.embed_i8)
    assert np.array_equal(q_weights.w1_i8, restored.w1_i8)
    assert np.array_equal(q_weights.b1_i32, restored.b1_i32)
    assert np.array_equal(q_weights.w2_i8, restored.w2_i8)
    assert np.array_equal(q_weights.b2_i32, restored.b2_i32)
    assert q_weights.mul1 == restored.mul1 and q_weights.shift1 == restored.shift1

    sim = IntegerMcuSimulator(restored)
    # Empty text safely returns zero vector (zero division safe!)
    assert np.all(sim.encode_i8("") == 0)
    vec = sim.encode_i8("apagar as luzes do escritório")
    assert vec.shape == (64,)
    assert vec.dtype == np.int8
    assert int(np.max(np.abs(vec))) <= 127
    bits = sim.encode_bits_u32("apagar as luzes do escritório")
    assert len(bits) == 2
