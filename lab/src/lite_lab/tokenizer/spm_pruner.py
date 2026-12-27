"""Dual XLM-RoBERTa Unigram vocabulary pruner (`tokenizer.json` + `sentencepiece.bpe.model`).

Preserves the exact Fairseq XLM-RoBERTa ID mapping so Hugging Face `tokenizers` (Rust/ONNX)
and `llama.cpp` (`convert_hf_to_gguf.py` XLMRobertaModel reading `sentencepiece.bpe.model`)
produce 100% identical token IDs:
  - `tokenizer.json` (`N` tokens):
      0=`<s>`, 1=`<pad>`, 2=`</s>`, 3=`<unk>`,
      4..N-2 = `N-5` pruned Unigram normal pieces,
      N-1=`<mask>`
  - `sentencepiece.bpe.model` (`N-2` pieces):
      0=`<unk>`, 1=`<s>`, 2=`</s>`,
      3..N-3 = the exact same `N-5` normal pieces (`spm_id = tok_id - 1`)

Uses a pure-Python protobuf wire-format reader/writer for `ModelProto` so pruning is 100%
immune to `sentencepiece_model_pb2` vs. `protobuf` runtime version mismatches.
"""

from __future__ import annotations

import json
import struct
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

# Core PT-BR + EN + ASCII + CLI punctuation/digits preserved as atomic fallback pieces
ESSENTIAL_CHARS: frozenset[str] = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    "áàâãéêíóôõúüçÁÀÂÃÉÊÍÓÔÕÚÜÇ"
    " !?.,;:'\"-_/\\@#$%&*()[]{}+=<>|~`^"
)


# ---------------------------------------------------------------------------
# Pure-Python Protobuf Wire-Format Helpers for SentencePiece `ModelProto`
# ---------------------------------------------------------------------------


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        if pos >= len(buf):
            raise ValueError("Truncated varint in SentencePiece protobuf")
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
        if shift > 70:
            raise ValueError("Overflowing varint in SentencePiece protobuf")


def _encode_varint(val: int) -> bytes:
    if val < 0:
        val &= (1 << 64) - 1
    out = bytearray()
    while True:
        bits = val & 0x7F
        val >>= 7
        if val:
            out.append(bits | 0x80)
        else:
            out.append(bits)
            return bytes(out)


def _iter_proto_fields(buf: bytes) -> list[tuple[int, int, bytes]]:
    """Decode top-level protobuf fields as `(field_number, wire_type, raw_value_bytes)`."""
    fields: list[tuple[int, int, bytes]] = []
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:  # varint
            start = pos
            _, pos = _read_varint(buf, pos)
            fields.append((field_num, wire_type, buf[start:pos]))
        elif wire_type == 1:  # 64-bit
            fields.append((field_num, wire_type, buf[pos : pos + 8]))
            pos += 8
        elif wire_type == 2:  # length-delimited
            length, pos = _read_varint(buf, pos)
            fields.append((field_num, wire_type, buf[pos : pos + length]))
            pos += length
        elif wire_type == 5:  # 32-bit
            fields.append((field_num, wire_type, buf[pos : pos + 4]))
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type} at byte {pos}")
    return fields


def _encode_proto_field(field_num: int, wire_type: int, payload: bytes) -> bytes:
    tag = _encode_varint((field_num << 3) | wire_type)
    if wire_type == 2:
        return tag + _encode_varint(len(payload)) + payload
    return tag + payload


@dataclass(frozen=True)
class SpmPiece:
    """Decoded `SentencePiece` submessage (field 1 of `ModelProto`)."""

    piece: str
    score: float
    piece_type: int
    raw_bytes: bytes


def parse_spm_piece(raw: bytes) -> SpmPiece:
    """Decode a single `ModelProto.SentencePiece` submessage."""
    piece = ""
    score = 0.0
    piece_type = 1
    for fnum, wtype, val in _iter_proto_fields(raw):
        if fnum == 1 and wtype == 2:
            piece = val.decode("utf-8", errors="replace")
        elif fnum == 2 and wtype == 5 and len(val) == 4:
            score = float(struct.unpack("<f", val)[0])
        elif fnum == 3 and wtype == 0:
            piece_type, _ = _read_varint(val, 0)
    return SpmPiece(piece=piece, score=score, piece_type=piece_type, raw_bytes=raw)


def _update_trainer_spec_vocab_size(trainer_spec_raw: bytes, new_vocab_size: int) -> bytes:
    """Update `TrainerSpec.vocab_size` (field 4, varint) preserving all other fields verbatim."""
    out = bytearray()
    updated = False
    for fnum, wtype, val in _iter_proto_fields(trainer_spec_raw):
        if fnum == 4 and wtype == 0:
            out.extend(_encode_proto_field(4, 0, _encode_varint(new_vocab_size)))
            updated = True
        else:
            out.extend(_encode_proto_field(fnum, wtype, val))
    if not updated:
        out.extend(_encode_proto_field(4, 0, _encode_varint(new_vocab_size)))
    return bytes(out)


def prune_sentencepiece_model_bytes(
    spm_bytes: bytes,
    keep_spm_indices: Sequence[int],
) -> bytes:
    """Prune a binary `sentencepiece.bpe.model` keeping only `keep_spm_indices` in order.

    Preserves `NormalizerSpec`, `DenormalizerSpec`, and all other `ModelProto` fields
    byte-for-byte while updating `TrainerSpec.vocab_size` to `len(keep_spm_indices)`.
    """
    top_fields = _iter_proto_fields(spm_bytes)
    orig_pieces: list[bytes] = [val for fnum, wtype, val in top_fields if fnum == 1 and wtype == 2]
    other_fields = [
        (fnum, wtype, val) for fnum, wtype, val in top_fields if not (fnum == 1 and wtype == 2)
    ]

    if not orig_pieces:
        raise ValueError("Source sentencepiece.bpe.model contains zero SentencePiece entries")

    out = bytearray()
    for idx in keep_spm_indices:
        if not (0 <= idx < len(orig_pieces)):
            raise IndexError(f"SPM index {idx} out of range (orig={len(orig_pieces)})")
        out.extend(_encode_proto_field(1, 2, orig_pieces[idx]))

    new_vocab_size = len(keep_spm_indices)
    for fnum, wtype, val in other_fields:
        if fnum == 2 and wtype == 2:
            val = _update_trainer_spec_vocab_size(val, new_vocab_size)
        out.extend(_encode_proto_field(fnum, wtype, val))
    return bytes(out)


def read_spm_pieces(spm_bytes: bytes) -> list[SpmPiece]:
    """Read all `SentencePiece` entries from a binary `.model` file."""
    return [
        parse_spm_piece(val)
        for fnum, wtype, val in _iter_proto_fields(spm_bytes)
        if fnum == 1 and wtype == 2
    ]


# ---------------------------------------------------------------------------
# Dual XLM-RoBERTa Unigram Pruner (`tokenizer.json` + `sentencepiece.bpe.model`)
# ---------------------------------------------------------------------------


def prune_xlmr_unigram_dual(
    e5_snap: Path,
    out_dir: Path,
    corpus_texts: Sequence[str],
    domain_boost_texts: Sequence[str],
    *,
    target_vocab_size: int = 16384,
    domain_boost_factor: int = 25,
) -> tuple[list[int], dict[str, Any]]:
    """Prune XLM-RoBERTa (`multilingual-e5-small`) to `target_vocab_size` tokens.

    Produces BOTH:
      1. `tokenizer.json` (`target_vocab_size` tokens, Fairseq XLM-R layout)
      2. `sentencepiece.bpe.model` (`target_vocab_size - 2` pieces, exact Fairseq sync)
    plus `tokenizer_config.json`, `special_tokens_map.json`, `config_sentence_transformers.json`,
    and `vocab_mapping.json`.
    """
    if target_vocab_size < 256:
        raise ValueError(f"target_vocab_size must be >= 256, got {target_vocab_size}")

    tok_json_path = e5_snap / "tokenizer.json"
    if not tok_json_path.is_file():
        raise FileNotFoundError(f"Missing tokenizer.json in {e5_snap}")

    e5_tok_raw: dict[str, Any] = json.loads(tok_json_path.read_text(encoding="utf-8"))
    src_tok = Tokenizer.from_file(str(tok_json_path))
    orig_pieces: list[list[Any]] = list(e5_tok_raw["model"]["vocab"])
    orig_vocab_size = len(orig_pieces)

    # Identify mandatory Fairseq XLM-RoBERTa special IDs:
    # 0=<s>, 1=<pad>, 2=</s>, 3=<unk>, last=<mask>
    mask_old_id = orig_vocab_size - 1
    for i in range(orig_vocab_size - 1, -1, -1):
        if str(orig_pieces[i][0]) == "<mask>":
            mask_old_id = i
            break

    freq: Counter[int] = Counter()
    for s in range(0, len(corpus_texts), 4096):
        for enc in src_tok.encode_batch(list(corpus_texts[s : s + 4096])):
            freq.update(enc.ids)

    dom_freq: Counter[int] = Counter()
    for s in range(0, len(domain_boost_texts), 1024):
        for enc in src_tok.encode_batch(list(domain_boost_texts[s : s + 1024])):
            dom_freq.update(enc.ids)
    for tid, cnt in dom_freq.items():
        freq[tid] += cnt * domain_boost_factor

    # Reserve 4 leading special tokens + 1 trailing <mask>; select `target_vocab_size - 5` middle
    # tokens strictly from the SPM-mapped range `[4, mask_old_id - 1]`.
    middle_budget = target_vocab_size - 5
    middle_ids: list[int] = []
    middle_set: set[int] = set()

    def _try_add(tid: int) -> None:
        if len(middle_ids) < middle_budget and 4 <= tid < mask_old_id and tid not in middle_set:
            middle_ids.append(tid)
            middle_set.add(tid)

    # 1. Keep early punctuation / common SPM symbols (4..9)
    for tid in range(4, min(10, mask_old_id)):
        _try_add(tid)

    # 2. All single-char and ▁-prefixed essential PT-BR / EN / ASCII / CLI characters
    for tid in range(4, mask_old_id):
        pstr = str(orig_pieces[tid][0])
        is_single = len(pstr) == 1 and pstr in ESSENTIAL_CHARS
        is_pref = len(pstr) == 2 and pstr.startswith("▁") and pstr[1] in ESSENTIAL_CHARS
        if is_single or is_pref:
            _try_add(tid)

    # 3. Top frequent domain-boosted tokens
    for tid, _ in freq.most_common():
        if len(middle_ids) >= middle_budget:
            break
        _try_add(tid)

    # 4. Deterministic fill if corpus was tiny (e.g., unit tests)
    for tid in range(4, mask_old_id):
        if len(middle_ids) >= middle_budget:
            break
        _try_add(tid)

    middle_sorted = sorted(middle_ids)
    new_to_old: list[int] = [0, 1, 2, 3, *middle_sorted, mask_old_id]
    old_to_new: dict[int, int] = {o: n for n, o in enumerate(new_to_old)}

    pruned: dict[str, Any] = json.loads(json.dumps(e5_tok_raw))
    pruned["model"]["vocab"] = [orig_pieces[o] for o in new_to_old]
    pruned["model"]["unk_id"] = old_to_new.get(int(e5_tok_raw["model"]["unk_id"]), 3)
    pruned["added_tokens"] = [
        {**a, "id": old_to_new[int(a["id"])]}
        for a in e5_tok_raw.get("added_tokens", [])
        if int(a["id"]) in old_to_new
    ]
    pp = pruned.get("post_processor")
    if isinstance(pp, dict) and isinstance(pp.get("special_tokens"), dict):
        for spec in pp["special_tokens"].values():
            if isinstance(spec, dict) and isinstance(spec.get("ids"), list):
                spec["ids"] = [old_to_new[int(i)] for i in spec["ids"] if int(i) in old_to_new]

    out_dir.mkdir(parents=True, exist_ok=True)
    tok_bytes = (json.dumps(pruned, ensure_ascii=False) + "\n").encode("utf-8")
    (out_dir / "tokenizer.json").write_bytes(tok_bytes)

    # Prune `sentencepiece.bpe.model` in exact Fairseq sync (`spm_id = orig_tok_id - 1` for >=4)
    spm_src = e5_snap / "sentencepiece.bpe.model"
    spm_pruned_path: Path | None = None
    spm_piece_count = 0
    if spm_src.is_file():
        orig_spm_bytes = spm_src.read_bytes()
        orig_spm_pieces = read_spm_pieces(orig_spm_bytes)
        keep_spm_indices = [0, 1, 2, *(orig_id - 1 for orig_id in middle_sorted)]

        # Strict sanity guard: verify piece strings match between tokenizer.json & SPM!
        for pos, orig_id in enumerate(middle_sorted):
            spm_idx = orig_id - 1
            tok_piece = str(orig_pieces[orig_id][0])
            spm_piece = orig_spm_pieces[spm_idx].piece
            if tok_piece != spm_piece:
                raise RuntimeError(
                    f"Fairseq SPM alignment mismatch at pos={pos}: "
                    f"tokenizer[{orig_id}]={tok_piece!r} != spm[{spm_idx}]={spm_piece!r}"
                )

        pruned_spm_bytes = prune_sentencepiece_model_bytes(orig_spm_bytes, keep_spm_indices)
        spm_pruned_path = out_dir / "sentencepiece.bpe.model"
        spm_pruned_path.write_bytes(pruned_spm_bytes)
        spm_piece_count = len(keep_spm_indices)

    # Full HF / SentenceTransformers / llama.cpp tokenizer metadata files
    e5_prompts = {"query": "query: ", "document": "passage: ", "STS": "query: "}
    (out_dir / "config_sentence_transformers.json").write_text(
        json.dumps({"prompts": e5_prompts}, indent=2) + "\n", encoding="utf-8"
    )
    tok_cfg = {
        "tokenizer_class": "XLMRobertaTokenizerFast",
        "model_max_length": 512,
        "bos_token": "<s>",
        "eos_token": "</s>",
        "sep_token": "</s>",
        "cls_token": "<s>",
        "unk_token": "<unk>",
        "pad_token": "<pad>",
        "mask_token": "<mask>",
    }
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps(tok_cfg, indent=2) + "\n", encoding="utf-8"
    )
    special_map = {
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
        "sep_token": "</s>",
        "pad_token": "<pad>",
        "cls_token": "<s>",
        "mask_token": "<mask>",
    }
    (out_dir / "special_tokens_map.json").write_text(
        json.dumps(special_map, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "vocab_mapping.json").write_text(
        json.dumps(
            {
                "pruned_vocab_size": len(new_to_old),
                "spm_piece_count": spm_piece_count,
                "mask_token_id": len(new_to_old) - 1,
                "new_to_old_ids": new_to_old,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Validate tokenizer.json loadability immediately
    _ = Tokenizer.from_file(str(out_dir / "tokenizer.json"))
    stats: dict[str, Any] = {
        "pruned_vocab_size": len(new_to_old),
        "spm_piece_count": spm_piece_count,
        "has_sentencepiece_model": spm_pruned_path is not None,
        "tokenizer_mb": round(len(tok_bytes) / (1024.0 * 1024.0), 3),
        "spm_mb": (
            round(spm_pruned_path.stat().st_size / (1024.0 * 1024.0), 3)
            if spm_pruned_path is not None
            else 0.0
        ),
    }
    return new_to_old, stats


def verify_dual_tokenizer_parity(
    tokenizer_dir: Path,
    probes: Sequence[str],
) -> dict[str, Any]:
    """Verify 100% token-ID parity between `tokenizer.json` and `sentencepiece.bpe.model`.

    Applies the exact Fairseq XLM-RoBERTa ID mapping (`0=<s>, 2=</s>, 3=<unk>, spm_id+1`)
    when `sentencepiece` is installed; verifies protobuf structure & piece table otherwise.
    """
    hf_tok = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
    hf_vocab = json.loads((tokenizer_dir / "tokenizer.json").read_text(encoding="utf-8"))["model"][
        "vocab"
    ]
    spm_path = tokenizer_dir / "sentencepiece.bpe.model"
    if not spm_path.is_file():
        return {"has_spm": False, "passed": False, "reason": "sentencepiece.bpe.model missing"}

    spm_pieces = read_spm_pieces(spm_path.read_bytes())
    expected_spm_len = len(hf_vocab) - 2
    if len(spm_pieces) != expected_spm_len:
        return {
            "has_spm": True,
            "passed": False,
            "reason": f"spm len {len(spm_pieces)} != expected {expected_spm_len}",
        }

    # Check exact table alignment
    table_mismatches = 0
    for spm_idx in range(3, len(spm_pieces)):
        if spm_pieces[spm_idx].piece != str(hf_vocab[spm_idx + 1][0]):
            table_mismatches += 1

    sp_runtime_checked = False
    probe_mismatches = 0
    sample_diff: dict[str, Any] | None = None
    try:
        import sentencepiece as spm

        sp = spm.SentencePieceProcessor()
        sp.Load(str(spm_path))
        sp_runtime_checked = True
        for text in probes:
            hf_ids = list(hf_tok.encode(text, add_special_tokens=True).ids)
            raw_sp = list(sp.EncodeAsIds(text))
            # Exact Fairseq XLM-R mapping used by HF & llama.cpp XLMRobertaModel
            sp_fairseq = [0, *(3 if sid == 0 else sid + 1 for sid in raw_sp), 2]
            if hf_ids != sp_fairseq:
                probe_mismatches += 1
                if sample_diff is None:
                    sample_diff = {"text": text, "hf": hf_ids[:16], "spm": sp_fairseq[:16]}
    except ImportError:
        pass

    passed = table_mismatches == 0 and (not sp_runtime_checked or probe_mismatches == 0)
    return {
        "has_spm": True,
        "hf_vocab_size": len(hf_vocab),
        "spm_vocab_size": len(spm_pieces),
        "table_mismatches": table_mismatches,
        "sp_runtime_checked": sp_runtime_checked,
        "probes_checked": len(probes) if sp_runtime_checked else 0,
        "probe_mismatches": probe_mismatches,
        "sample_diff": sample_diff,
        "passed": passed,
    }
