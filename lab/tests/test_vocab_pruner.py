"""Unit & adversarial tests for Tier 2 BPE VocabularyPruner and zero-leakage corpus guards."""

from __future__ import annotations

import json
from pathlib import Path

from tokenizers import Tokenizer

from lite_lab.config import load_tier2_config
from lite_lab.distillation.corpus import collect_benchmark_texts
from lite_lab.tokenizer.vocab_pruner import prune_bpe_tokenizer, save_pruned_tokenizer_bundle


def test_tier2_config_loads_cleanly() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    cfg = load_tier2_config(repo_root / "configs" / "tier2_distill.yaml")
    assert cfg.tier == 2
    assert cfg.tokenizer_pruning.target_vocab_size == 16384
    assert cfg.student.embed_factor_dim == 256
    assert cfg.student.teacher_layer_indices == (0, 7, 15, 23)
    assert cfg.student.output_dim == 128


def test_bpe_vocab_pruner_merge_closure_and_zero_unk(tmp_path: Path) -> None:
    """Verify BPE merge-closure, special ID stability, and zero <unk> on synthetic mini-BPE."""
    # Construct a valid synthetic BPE tokenizer.json with byte fallback
    vocab: dict[str, int] = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3}
    next_id = 4
    for b in range(256):
        vocab[f"<0x{b:02X}>"] = next_id
        next_id += 1
    for ch in ("a", "b", "c", "l", "u", "z", "▁", "ç", "ã", "o"):
        vocab[ch] = next_id
        next_id += 1
    # Multi-step BPE merges: l+u -> lu, lu+z -> luz, c+a -> ca, x+y unused
    merges = [
        ["l", "u"],
        ["lu", "z"],
        ["ç", "ã"],
        ["çã", "o"],
        ["a", "b"],
        ["ab", "c"],
    ]
    for a, b in merges:
        vocab[a + b] = next_id
        next_id += 1

    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": 0,
                "content": "<pad>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": 1,
                "content": "<eos>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": 2,
                "content": "<bos>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": 3,
                "content": "<unk>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
        ],
        "normalizer": None,
        "pre_tokenizer": None,
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "<unk>",
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": True,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": merges,
        },
    }
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    src_file = src_dir / "tokenizer.json"
    src_file.write_text(json.dumps(tok_json), encoding="utf-8")

    # Prune down by 2 tokens while prioritizing "luz" and "ção"
    target = len(vocab) - 2
    pruned_dict, mapping, stats = prune_bpe_tokenizer(
        source_tokenizer_json=src_file,
        corpus_texts=["luz luz luz ção ção"] * 20,
        target_vocab_size=target,
        preserve_byte_fallback=True,
    )
    assert stats["pruned_vocab_size"] == target
    assert len(mapping) == target
    assert mapping[:4] == [0, 1, 2, 3]

    # Verify merge-closure invariant on every remaining merge
    new_vocab = pruned_dict["model"]["vocab"]
    for a, b in pruned_dict["model"]["merges"]:
        assert a in new_vocab
        assert b in new_vocab
        assert (a + b) in new_vocab

    out_dir = tmp_path / "out"
    save_pruned_tokenizer_bundle(
        source_dir=src_dir,
        output_dir=out_dir,
        pruned_dict=pruned_dict,
        new_to_old_ids=mapping,
        stats=stats,
    )

    # Zero <unk> on Portuguese accents + emojis thanks to preserved byte_fallback
    loaded = Tokenizer.from_file(str(out_dir / "tokenizer.json"))
    enc = loaded.encode("ação, coração, exceção 🚀 luz")
    assert len(enc.ids) > 0
    assert 3 not in enc.ids  # 3 == <unk>


def test_benchmark_texts_collector_covers_all_domains() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    forbidden = collect_benchmark_texts(repo_root)
    assert len(forbidden) > 700
    assert "apagar as luzes do escritório" in forbidden
