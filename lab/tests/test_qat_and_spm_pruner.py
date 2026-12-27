"""Unit tests for Block-32 INT4 QAT STE and Dual XLM-R Unigram/SentencePiece Pruner."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from torch import nn

from lite_lab.compression.qat_int4 import (
    QatInt4Embedding,
    QatInt4Linear,
    convert_model_to_qat_int4,
    fake_quant_int4_blockwise_ste,
    set_qat_int4_enabled,
)
from lite_lab.tokenizer.spm_pruner import (
    _encode_proto_field,
    _encode_varint,
    _iter_proto_fields,
    _read_varint,
    prune_sentencepiece_model_bytes,
    prune_xlmr_unigram_dual,
    read_spm_pieces,
    verify_dual_tokenizer_parity,
)


def _build_synthetic_spm_model(pieces: list[tuple[str, float, int]], norm_payload: bytes) -> bytes:
    """Build a valid wire-format `sentencepiece.ModelProto` for unit testing."""
    out = bytearray()
    for pstr, score, ptype in pieces:
        sub = bytearray()
        sub.extend(_encode_proto_field(1, 2, pstr.encode("utf-8")))
        sub.extend(_encode_proto_field(2, 5, struct.pack("<f", score)))
        sub.extend(_encode_proto_field(3, 0, _encode_varint(ptype)))
        out.extend(_encode_proto_field(1, 2, bytes(sub)))

    # TrainerSpec (field 2): model_type=1 (UNIGRAM, field 3), vocab_size (field 4)
    trainer = bytearray()
    trainer.extend(_encode_proto_field(3, 0, _encode_varint(1)))
    trainer.extend(_encode_proto_field(4, 0, _encode_varint(len(pieces))))
    out.extend(_encode_proto_field(2, 2, bytes(trainer)))

    # NormalizerSpec (field 3): arbitrary raw bytes preserved verbatim
    out.extend(_encode_proto_field(3, 2, norm_payload))
    return bytes(out)


def test_fake_quant_int4_blockwise_ste_values_and_gradients() -> None:
    torch.manual_seed(42)
    w = torch.randn(4, 64, requires_grad=True)
    wq_sym = fake_quant_int4_blockwise_ste(w, block_size=32, symmetric=True)
    assert wq_sym.shape == w.shape
    assert not torch.allclose(wq_sym, w)
    # Quantization error should be bounded and finite
    assert torch.isfinite(wq_sym).all()
    assert float((wq_sym - w).abs().max().item()) < 0.5

    # Verify STE backward passes gradient cleanly to original weight
    loss = (wq_sym * 2.0).sum()
    loss.backward()
    assert w.grad is not None
    assert torch.allclose(w.grad, torch.full_like(w, 2.0))

    # Asymmetric + non-multiple-of-32 + all-zero block safety (no NaN/Inf)
    w_odd = torch.zeros(2, 45)
    w_odd[0, :10] = torch.linspace(-1.0, 1.0, 10)
    wq_asym = fake_quant_int4_blockwise_ste(w_odd, block_size=32, symmetric=False)
    assert wq_asym.shape == (2, 45)
    assert torch.isfinite(wq_asym).all()
    assert float(wq_asym[1].abs().max().item()) == 0.0


def test_qat_int4_model_conversion_preserves_state_dict_keys() -> None:
    torch.manual_seed(7)

    class _MiniBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(64, 32, padding_idx=1)
            self.lin = nn.Linear(32, 32)
            self.ln = nn.LayerNorm(32)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return self.ln(self.lin(self.emb(ids)))

    model = _MiniBlock()
    orig_keys = set(model.state_dict().keys())
    x = torch.tensor([[0, 5, 12, 1]], dtype=torch.long)
    with torch.no_grad():
        ref_fp32 = model(x).clone()

    counts = convert_model_to_qat_int4(model, block_size=32, symmetric=True)
    assert counts == {"linear_converted": 1, "embedding_converted": 1}
    assert isinstance(model.lin, QatInt4Linear)
    assert isinstance(model.emb, QatInt4Embedding)
    assert isinstance(model.ln, nn.LayerNorm)
    assert set(model.state_dict().keys()) == orig_keys

    # With QAT disabled, forward must be bit-identical to FP32 reference
    assert set_qat_int4_enabled(model, False) == 2
    with torch.no_grad():
        out_disabled = model(x)
    assert torch.equal(out_disabled, ref_fp32)

    # With QAT enabled, forward is finite and differs slightly from FP32
    assert set_qat_int4_enabled(model, True) == 2
    out_enabled = model(x)
    assert torch.isfinite(out_enabled).all()
    assert not torch.equal(out_enabled, ref_fp32)


def test_dual_xlmr_unigram_and_sentencepiece_pruner(tmp_path: Path) -> None:
    # Synthetic Fairseq XLM-R tokenizer (300 tokens) + matching SPM (298 pieces)
    spm_pieces: list[tuple[str, float, int]] = [
        ("<unk>", 0.0, 2),
        ("<s>", 0.0, 3),
        ("</s>", 0.0, 3),
    ]
    base_chars = ["▁", "a", "b", "c", "d", "e", "o", "s", "r", "ç", "ã", "é", "▁a", "▁de", "▁luz"]
    for ch in base_chars:
        spm_pieces.append((ch, -3.5, 1))
    while len(spm_pieces) < 298:
        spm_pieces.append((f"▁tok{len(spm_pieces)}", -8.0 - 0.01 * len(spm_pieces), 1))

    norm_payload = b"\x0a\x04nfkc\x10\x01"
    raw_spm = _build_synthetic_spm_model(spm_pieces, norm_payload)

    # Low-level protobuf pruning test
    pruned_raw = prune_sentencepiece_model_bytes(raw_spm, [0, 1, 2, 3, 4, 10])
    parsed = read_spm_pieces(pruned_raw)
    assert [p.piece for p in parsed] == [spm_pieces[i][0] for i in (0, 1, 2, 3, 4, 10)]
    # Check NormalizerSpec preserved verbatim & TrainerSpec.vocab_size == 6
    top = _iter_proto_fields(pruned_raw)
    norm_fields = [val for fnum, wtype, val in top if fnum == 3 and wtype == 2]
    assert norm_fields == [norm_payload]
    trainer_fields = [val for fnum, wtype, val in top if fnum == 2 and wtype == 2]
    ts_sub = _iter_proto_fields(trainer_fields[0])
    vsize_vals = [
        _read_varint(val, 0)[0] for fnum, wtype, val in ts_sub if fnum == 4 and wtype == 0
    ]
    assert vsize_vals == [6]

    # Fairseq XLM-R layout (300 tokens: 0=<s>,1=<pad>,2=</s>,3=<unk>,4..298=spm[3..297],299=<mask>)
    hf_vocab: list[tuple[str, float]] = [
        ("<s>", 0.0),
        ("<pad>", 0.0),
        ("</s>", 0.0),
        ("<unk>", 0.0),
        *((p, sc) for p, sc, _ in spm_pieces[3:]),
        ("<mask>", 0.0),
    ]
    tok = Tokenizer(models.Unigram(hf_vocab, unk_id=3))
    tok.pre_tokenizer = pre_tokenizers.Metaspace()
    tok.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>",
        pair="<s> $A </s> </s> $B </s>",
        special_tokens=[("<s>", 0), ("</s>", 2)],
    )

    src_dir = tmp_path / "src_e5"
    src_dir.mkdir()
    tok.save(str(src_dir / "tokenizer.json"))
    (src_dir / "sentencepiece.bpe.model").write_bytes(raw_spm)

    out_dir = tmp_path / "pruned_e5"
    new_to_old, stats = prune_xlmr_unigram_dual(
        src_dir,
        out_dir,
        corpus_texts=["a luz de casa", "ação e coração", "tok20 tok30"],
        domain_boost_texts=["luz", "ação"],
        target_vocab_size=260,
        domain_boost_factor=10,
    )
    assert len(new_to_old) == 260
    assert stats["pruned_vocab_size"] == 260
    assert stats["spm_piece_count"] == 258
    assert stats["has_sentencepiece_model"] is True

    # Verify Fairseq special layout & <mask> at the final index
    pruned_json = json.loads((out_dir / "tokenizer.json").read_text(encoding="utf-8"))
    pvocab = pruned_json["model"]["vocab"]
    assert pvocab[0][0] == "<s>"
    assert pvocab[1][0] == "<pad>"
    assert pvocab[2][0] == "</s>"
    assert pvocab[3][0] == "<unk>"
    assert pvocab[259][0] == "<mask>"

    # Verify exact dual table parity
    parity = verify_dual_tokenizer_parity(out_dir, ["a luz de casa", "ação"])
    assert parity["passed"] is True
    assert parity["table_mismatches"] == 0
    assert parity["spm_vocab_size"] == 258
