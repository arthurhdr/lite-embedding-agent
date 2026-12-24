"""BPE Vocabulary Pruner with merge-closure and byte-fallback safety (Tier 2 — lite-edge)."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from lite_lab.config import load_tier2_config

# Essential PT-BR diacritics and common ASCII/CLI characters always preserved if in base vocab
ESSENTIAL_CHARS: str = (
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    "áàâãéêíóôõúüçÁÀÂÃÉÊÍÓÔÕÚÜÇ"
    " \t\n.,;:!?-_/+*=@#$%&()[]{}<>|\"'\\~^`"
    "▁"
)


def _normalize_merge(merge: Any) -> tuple[str, str]:
    if isinstance(merge, list) and len(merge) == 2:
        return str(merge[0]), str(merge[1])
    if isinstance(merge, str):
        parts = merge.split(" ")
        if len(parts) == 2:
            return parts[0], parts[1]
    raise ValueError(f"Unsupported BPE merge entry format: {merge!r}")


def _build_parent_map(merges: list[tuple[str, str]]) -> dict[str, tuple[str, str]]:
    """Map each merged token string `a + b` to its earliest defining parent pair `(a, b)`."""
    parents: dict[str, tuple[str, str]] = {}
    for a, b in merges:
        merged = a + b
        if merged not in parents:
            parents[merged] = (a, b)
    return parents


def _collect_closure(
    token: str,
    parents: dict[str, tuple[str, str]],
    already_kept: set[str],
    valid_vocab: dict[str, int],
) -> list[str]:
    """Return all missing ancestor tokens required for valid BPE merge-closure of `token`."""
    needed: list[str] = []
    stack = [token]
    visited: set[str] = set()
    while stack:
        cur = stack.pop()
        if cur in already_kept or cur in visited or cur not in valid_vocab:
            continue
        visited.add(cur)
        needed.append(cur)
        if cur in parents:
            left, right = parents[cur]
            stack.append(left)
            stack.append(right)
    return needed


def prune_bpe_tokenizer(
    *,
    source_tokenizer_json: Path,
    corpus_texts: Iterable[str],
    target_vocab_size: int,
    preserve_byte_fallback: bool = True,
) -> tuple[dict[str, Any], list[int], dict[str, Any]]:
    """Prune a Hugging Face BPE `tokenizer.json` to `target_vocab_size` preserving merge closure.

    Args:
        source_tokenizer_json: Path to the full teacher `tokenizer.json`.
        corpus_texts: Representative domain texts (disjoint from test benchmarks!) for frequency.
        target_vocab_size: Target pruned vocabulary size (e.g., 16384).
        preserve_byte_fallback: Keep all 256 `<0x00>..<0xFF>` tokens to guarantee zero `<unk>`.

    Returns:
        (pruned_tokenizer_dict, new_to_old_ids, stats_dict)
    """
    raw: dict[str, Any] = json.loads(source_tokenizer_json.read_text(encoding="utf-8"))
    model = raw["model"]
    if model.get("type") != "BPE":
        raise ValueError(f"VocabularyPruner expects BPE tokenizer, got {model.get('type')!r}")

    orig_vocab: dict[str, int] = dict(model["vocab"])
    inv_vocab: dict[int, str] = {idx: tok for tok, idx in orig_vocab.items()}
    orig_merges_raw: list[Any] = list(model["merges"])
    orig_merges: list[tuple[str, str]] = [_normalize_merge(m) for m in orig_merges_raw]
    parents = _build_parent_map(orig_merges)

    if target_vocab_size >= len(orig_vocab):
        raise ValueError(
            f"target_vocab_size ({target_vocab_size}) must be < original ({len(orig_vocab)})"
        )

    # 1. Mandatory tokens (exact original IDs 0..3 preserved first for <pad>, <eos>, <bos>, <unk>)
    kept_ordered: list[str] = []
    kept_set: set[str] = set()

    def _add_token_direct(tok: str) -> None:
        if tok in orig_vocab and tok not in kept_set:
            kept_set.add(tok)
            kept_ordered.append(tok)

    for core_id in (0, 1, 2, 3):
        if core_id in inv_vocab:
            _add_token_direct(inv_vocab[core_id])

    # Keep all special=True added tokens
    orig_added: list[dict[str, Any]] = list(raw.get("added_tokens", []))
    for entry in orig_added:
        if entry.get("special", False):
            _add_token_direct(str(entry["content"]))

    # Keep all 256 byte-fallback tokens (<0x00> .. <0xFF>) -> zero <unk> guarantee
    if preserve_byte_fallback:
        for b in range(256):
            _add_token_direct(f"<0x{b:02X}>")

    # Keep essential ASCII + PT-BR Latin-1 single chars and SentencePiece prefix variants
    for ch in ESSENTIAL_CHARS:
        _add_token_direct(ch)
        _add_token_direct(f"▁{ch}")

    # 2. Count token frequencies across the representative corpus using the original tokenizer
    src_tok = Tokenizer.from_file(str(source_tokenizer_json))
    freq: Counter[int] = Counter()
    total_tokens_seen = 0
    num_texts = 0
    for text in corpus_texts:
        if not text:
            continue
        enc = src_tok.encode(text, add_special_tokens=False)
        freq.update(enc.ids)
        total_tokens_seen += len(enc.ids)
        num_texts += 1

    # 3. Greedily add most frequent tokens WITH BPE merge-closure until target_vocab_size
    for tok_id, _count in freq.most_common():
        if len(kept_ordered) >= target_vocab_size:
            break
        tok = inv_vocab.get(tok_id)
        if tok is None or tok in kept_set:
            continue
        closure = _collect_closure(tok, parents, kept_set, orig_vocab)
        if len(kept_ordered) + len(closure) <= target_vocab_size:
            for item in closure:
                kept_set.add(item)
                kept_ordered.append(item)

    # 4. If corpus had fewer unique tokens than target_vocab_size, backfill by original low IDs
    #    (excluding <unused...> tokens) with merge-closure so vocab hits exact target_vocab_size
    if len(kept_ordered) < target_vocab_size:
        for old_id in range(len(orig_vocab)):
            if len(kept_ordered) >= target_vocab_size:
                break
            tok = inv_vocab[old_id]
            if tok in kept_set or tok.startswith("<unused"):
                continue
            closure = _collect_closure(tok, parents, kept_set, orig_vocab)
            if len(kept_ordered) + len(closure) <= target_vocab_size:
                for item in closure:
                    kept_set.add(item)
                    kept_ordered.append(item)

    # 5. Build deterministic contiguous mapping new_id -> old_id (preserving 0..3 at 0..3!)
    #    Sort everything after the first 4 core special tokens by original ID for determinism
    head = kept_ordered[:4]
    tail = sorted(kept_ordered[4:], key=lambda t: orig_vocab[t])
    final_tokens = head + tail

    new_vocab: dict[str, int] = {tok: new_id for new_id, tok in enumerate(final_tokens)}
    new_to_old_ids: list[int] = [orig_vocab[tok] for tok in final_tokens]
    old_to_new_ids: dict[int, int] = {
        old_id: new_id for new_id, old_id in enumerate(new_to_old_ids)
    }

    # 6. Filter merges preserving exact original priority order
    use_list_format = bool(orig_merges_raw and isinstance(orig_merges_raw[0], list))
    new_merges: list[Any] = []
    for left, right in orig_merges:
        if left in new_vocab and right in new_vocab and (left + right) in new_vocab:
            new_merges.append([left, right] if use_list_format else f"{left} {right}")

    # 7. Remap added_tokens (keep only kept tokens, updating their IDs)
    new_added: list[dict[str, Any]] = []
    for entry in orig_added:
        old_id = int(entry["id"])
        if old_id in old_to_new_ids:
            updated = dict(entry)
            updated["id"] = old_to_new_ids[old_id]
            new_added.append(updated)

    # 8. Remap post_processor special_tokens IDs if present
    pruned = json.loads(json.dumps(raw))
    pruned["model"]["vocab"] = new_vocab
    pruned["model"]["merges"] = new_merges
    pruned["added_tokens"] = new_added

    post_proc = pruned.get("post_processor")
    if isinstance(post_proc, dict) and isinstance(post_proc.get("special_tokens"), dict):
        for _key, st_spec in post_proc["special_tokens"].items():
            if isinstance(st_spec, dict) and isinstance(st_spec.get("ids"), list):
                st_spec["ids"] = [old_to_new_ids[int(i)] for i in st_spec["ids"]]

    stats = {
        "original_vocab_size": len(orig_vocab),
        "pruned_vocab_size": len(new_vocab),
        "original_merges": len(orig_merges),
        "pruned_merges": len(new_merges),
        "original_added_tokens": len(orig_added),
        "pruned_added_tokens": len(new_added),
        "corpus_texts_counted": num_texts,
        "corpus_tokens_seen": total_tokens_seen,
    }
    return pruned, new_to_old_ids, stats


def save_pruned_tokenizer_bundle(
    *,
    source_dir: Path,
    output_dir: Path,
    pruned_dict: dict[str, Any],
    new_to_old_ids: list[int],
    stats: dict[str, Any],
) -> dict[str, Any]:
    """Write pruned `tokenizer.json`, `vocab_mapping.json`, and prompt/config sidecars."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tok_out = output_dir / "tokenizer.json"
    tok_bytes = (json.dumps(pruned_dict, ensure_ascii=False) + "\n").encode("utf-8")
    tok_out.write_bytes(tok_bytes)

    # Validate immediately that Rust `tokenizers` parses and executes the pruned file cleanly!
    loaded = Tokenizer.from_file(str(tok_out))
    probe = loaded.encode("task: search result | query: ação, coração, exceção 🚀")
    if not probe.ids:
        raise RuntimeError("Pruned tokenizer produced empty IDs on PT-BR probe!")

    mapping_out = output_dir / "vocab_mapping.json"
    mapping_payload = {
        "pruned_vocab_size": len(new_to_old_ids),
        "new_to_old_ids": new_to_old_ids,
    }
    mapping_out.write_text(json.dumps(mapping_payload, indent=2) + "\n", encoding="utf-8")

    for sidecar in (
        "tokenizer_config.json",
        "special_tokens_map.json",
        "config_sentence_transformers.json",
    ):
        src = source_dir / sidecar
        dst = output_dir / sidecar
        if src.is_file():
            if dst.exists():
                dst.unlink()
            shutil.copyfile(src, dst)

    orig_size_mb = (source_dir / "tokenizer.json").stat().st_size / (1024.0 * 1024.0)
    pruned_size_mb = len(tok_bytes) / (1024.0 * 1024.0)
    summary = {
        **stats,
        "original_tokenizer_json_mb": round(orig_size_mb, 2),
        "pruned_tokenizer_json_mb": round(pruned_size_mb, 2),
        "size_reduction_ratio": round(orig_size_mb / max(pruned_size_mb, 1e-6), 2),
        "output_dir": str(output_dir),
    }
    (output_dir / "pruning_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Prune EmbeddingGemma BPE vocabulary for Tier 2.")
    parser.add_argument("--config", required=True, help="Path to configs/tier2_distill.yaml.")
    args = parser.parse_args()

    cfg = load_tier2_config(Path(args.config).resolve())
    src_dir = cfg.repo_root / cfg.tokenizer_pruning.source_tokenizer_dir
    out_dir = cfg.repo_root / cfg.tokenizer_pruning.output_dir
    corpus_file = cfg.repo_root / cfg.distillation_corpus.corpus_file

    if not corpus_file.is_file():
        raise FileNotFoundError(
            f"Distillation corpus missing at {corpus_file}. Run lite_lab.distillation.corpus first."
        )

    texts: list[str] = []
    # Include official prompt prefixes so prompt tokens are guaranteed high priority
    prompts_file = src_dir / "config_sentence_transformers.json"
    if prompts_file.is_file():
        st_cfg = json.loads(prompts_file.read_text(encoding="utf-8"))
        for pfx in (st_cfg.get("prompts") or {}).values():
            texts.extend([str(pfx)] * 50)

    for line in corpus_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        texts.append(str(row["text"]))

    print(
        f"[lite-lab/vocab-pruner] Pruning {src_dir / 'tokenizer.json'} -> "
        f"{cfg.tokenizer_pruning.target_vocab_size} tokens using {len(texts)} texts...",
        file=sys.stderr,
        flush=True,
    )
    pruned_dict, new_to_old_ids, stats = prune_bpe_tokenizer(
        source_tokenizer_json=src_dir / "tokenizer.json",
        corpus_texts=texts,
        target_vocab_size=cfg.tokenizer_pruning.target_vocab_size,
        preserve_byte_fallback=cfg.tokenizer_pruning.preserve_byte_fallback,
    )
    summary = save_pruned_tokenizer_bundle(
        source_dir=src_dir,
        output_dir=out_dir,
        pruned_dict=pruned_dict,
        new_to_old_ids=new_to_old_ids,
        stats=stats,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), file=sys.stdout, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
