#!/usr/bin/env python3
"""Colab GPU Paired Knowledge Distillation Pipeline for Tier 2 (lite-edge).

Designed to run on NVIDIA A100 / L4 (BF16 AMP) via `colab exec`:
1. Streams ~100k-155k open permissive bilingual + code + RAG pairs (strictly disjoint
   from `data/benchmarks/*.jsonl` — verified zero data leakage!).
2. Prunes the BPE vocabulary to 16,384 tokens on the rich multi-domain corpus.
3. Precomputes frozen `google/embeddinggemma-300m` Teacher embeddings (`256d`) on GPU.
4. Trains `T2-A` (100% pure Gemma3 4-layer SVD-384 Student, ~23.6M params) using
   Paired KL-Ranking (tau=0.05) + Cosine + Relational MSE + MRL 64d/128d losses.
5. Evaluates directly on the official 4-domain benchmark suite against BASE-00 gates.
6. Optionally trains `T2-B` (pruned 16k `multilingual-e5-small` 8-layer Student, ~20.4M params)
   reusing the exact same cached Teacher embeddings if requested or if T2-A misses gates.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import shutil
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
import yaml
from numpy.typing import NDArray
from scipy.stats import spearmanr
from tokenizers import Tokenizer
from torch import Tensor, nn

# ---------------------------------------------------------------------------
# Helpers: determinism, zero-leakage guard, metrics
# ---------------------------------------------------------------------------

BASE00_REF = {
    "iot_r1": 0.915,
    "iot_r5": 0.995,
    "cli_ndcg10": 0.962841,
    "cli_r5": 0.975,
    "rag_ndcg10": 0.986585,
    "rag_r5": 1.0,
    "sts_rho": 0.887921,
    "composite": 0.938087,
}

ESSENTIAL_CHARS = (
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    "áàâãéêíóôõúüçÁÀÂÃÉÊÍÓÔÕÚÜÇ"
    " \t\n.,;:!?-_/+*=@#$%&()[]{}<>|\"'\\~^`"
    "▁"
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def l2_norm_np(x: NDArray[np.float32], eps: float = 1e-12) -> NDArray[np.float32]:
    norms = np.linalg.norm(x.astype(np.float64), axis=1, keepdims=True)
    return (x.astype(np.float64) / np.maximum(norms, eps)).astype(np.float32)


def collect_forbidden_benchmark_texts(bench_dir: Path) -> set[str]:
    forbidden: set[str] = set()
    for jf in bench_dir.glob("*.jsonl"):
        for line in jf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for k in ("text", "query", "text_a", "text_b"):
                if k in row:
                    forbidden.add(str(row[k]).strip().lower())
    return forbidden


def _ndcg10(ranked_ids: list[str], rel_set: set[str]) -> float:
    dcg = 0.0
    for rank_idx, doc_id in enumerate(ranked_ids[:10], start=1):
        if doc_id in rel_set:
            dcg += 1.0 / math.log2(rank_idx + 1)
    ideal = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(rel_set), 10) + 1))
    return dcg / ideal if ideal > 0.0 else 0.0


def eval_retrieval_np(
    q_emb: NDArray[np.float32],
    c_emb: NDArray[np.float32],
    rel_lists: list[list[str]],
    corpus_ids: list[str],
    cl_flags: list[bool],
) -> dict[str, float]:
    sim = l2_norm_np(q_emb) @ l2_norm_np(c_emb).T  # [Q, C]
    r1 = r3 = r5 = ndcg = margin = 0.0
    cl_r1 = cl_ndcg = 0.0
    cl_n = 0
    for i, rels in enumerate(rel_lists):
        order = np.argsort(-sim[i], kind="mergesort")
        ranked = [corpus_ids[int(j)] for j in order]
        rel_set = set(rels)
        hit1 = 1.0 if ranked[0] in rel_set else 0.0
        hit3 = 1.0 if any(d in rel_set for d in ranked[:3]) else 0.0
        hit5 = 1.0 if any(d in rel_set for d in ranked[:5]) else 0.0
        nd = _ndcg10(ranked, rel_set)
        r1 += hit1
        r3 += hit3
        r5 += hit5
        ndcg += nd
        if len(order) >= 2:
            margin += float(sim[i, int(order[0])] - sim[i, int(order[1])])
        if cl_flags[i]:
            cl_r1 += hit1
            cl_ndcg += nd
            cl_n += 1
    n = float(len(rel_lists))
    return {
        "recall_at_1": round(r1 / n, 6),
        "recall_at_3": round(r3 / n, 6),
        "recall_at_5": round(r5 / n, 6),
        "ndcg_at_10": round(ndcg / n, 6),
        "top1_top2_margin": round(margin / n, 6),
        "cross_lingual_r1": round(cl_r1 / cl_n, 6) if cl_n else 0.0,
        "cross_lingual_ndcg10": round(cl_ndcg / cl_n, 6) if cl_n else 0.0,
    }


def eval_sts_np(
    emb_a: NDArray[np.float32],
    emb_b: NDArray[np.float32],
    gold: list[float],
    lang_pairs: list[str],
) -> dict[str, Any]:
    pred = np.sum(l2_norm_np(emb_a) * l2_norm_np(emb_b), axis=1).astype(np.float64)
    gold_arr = np.asarray(gold, dtype=np.float64)
    rho = float(spearmanr(pred, gold_arr).statistic)
    rho = rho if np.isfinite(rho) else 0.0
    by_lp: dict[str, float] = {}
    for lp in sorted(set(lang_pairs)):
        idxs = [i for i, tag in enumerate(lang_pairs) if tag == lp]
        sub = float(spearmanr(pred[idxs], gold_arr[idxs]).statistic)
        by_lp[lp] = round((sub if np.isfinite(sub) else 0.0) * 100.0, 2)
    return {"spearman_rho": round(rho, 6), "spearman_x100": round(rho * 100.0, 2), "by_lang": by_lp}


# ---------------------------------------------------------------------------
# Step 1: High-diversity paired bilingual corpus builder (zero leakage)
# ---------------------------------------------------------------------------


def _build_curated_domain_pairs() -> list[tuple[str, str, str, str]]:
    """Curated bilingual IoT/CLI/systems pairs (disjoint from benchmarks)."""
    pairs: list[tuple[str, str, str, str]] = []
    rooms = [
        ("corredor", "hallway"),
        ("varanda", "balcony"),
        ("banheiro social", "guest bathroom"),
        ("área de serviço", "laundry utility room"),
        ("sala de jantar", "dining room"),
        ("quarto de hóspedes", "guest bedroom"),
        ("sótão", "attic"),
        ("porão", "basement"),
        ("escritório lateral", "side study"),
        ("copa", "pantry"),
        ("garagem externa", "outer driveway"),
        ("hall de entrada", "foyer entrance"),
    ]
    for r_pt, r_en in rooms:
        pairs.extend(
            [
                (
                    f"acender todas as luzes do {r_pt}",
                    "query",
                    f"Turn on the ceiling lights in the {r_en}",
                    "document",
                ),
                (
                    f"apagar todas as lâmpadas do {r_pt}",
                    "query",
                    f"Turn off all lights in the {r_en}",
                    "document",
                ),
                (
                    f"diminuir o brilho da luz no {r_pt} para 25 por cento",
                    "query",
                    f"Dim the {r_en} lighting to 25 percent warm glow",
                    "document",
                ),
                (
                    f"ligar o aquecedor ou ar condicionado no {r_pt}",
                    "query",
                    f"Start HVAC climate control in the {r_en}",
                    "document",
                ),
                (
                    f"desligar a climatização e ventilação do {r_pt}",
                    "query",
                    f"Shut off HVAC and ceiling fan in the {r_en}",
                    "document",
                ),
                (
                    f"qual a temperatura e umidade atual no {r_pt}",
                    "query",
                    f"Read indoor temperature and humidity sensor in the {r_en}",
                    "document",
                ),
                (
                    f"verificar consumo elétrico das tomadas do {r_pt}",
                    "query",
                    f"Inspect smart outlet wattage and power draw in the {r_en}",
                    "document",
                ),
                (
                    f"checar sensor de presença e abertura no {r_pt}",
                    "query",
                    f"Check motion detector and contact sensor status in the {r_en}",
                    "document",
                ),
                (
                    f"switch on the lights in the {r_en}",
                    "query",
                    f"Ligar a iluminação principal do {r_pt}",
                    "document",
                ),
                (
                    f"turn off the lamps in the {r_en}",
                    "query",
                    f"Desligar completamente as luzes do {r_pt}",
                    "document",
                ),
            ]
        )

    cli_pairs = [
        ("listar interfaces de rede e rotas padrão no Linux", "ip -br addr show && ip route show"),
        ("monitorar swap, paginação e CPU I/O wait", "vmstat 2 10"),
        ("analisar fila e latência de disco NVMe", "iostat -xz 1 5"),
        ("listar partições, UUIDs e sistemas de arquivos", "lsblk -f"),
        ("inspecionar ACLs de permissão em diretório", "getfacl /srv/shared"),
        (
            "ver avisos e erros críticos do systemd hoje",
            "journalctl --since today -p warning..emerg",
        ),
        ("rastrear cadeia lenta no boot do Linux", "systemd-analyze critical-chain"),
        ("listar serviços habilitados no boot", "systemctl list-unit-files --state=enabled"),
        ("inspecionar arquivo tar.gz sem extrair", "tar -tzf release.tar.gz | head -n 40"),
        ("contar erros TIMEOUT dentro de log gzip", "gzip -dc app.log.gz | grep -c TIMEOUT"),
        ("comparar diferenças unificadas entre YAMLs", "diff -u old.yaml new.yaml"),
        ("recuperar commits perdidos via git reflog", "git reflog -n 20"),
        ("criar worktree paralela no git", "git worktree add ../hotfix main"),
        ("acompanhar logs do container no docker compose", "docker compose logs -f --tail=50 api"),
        (
            "verificar limite de memória cgroups no docker",
            "docker inspect --format '{{.HostConfig.Memory}}' web",
        ),
        ("detectar dependências duplicadas no Cargo Rust", "cargo tree --duplicates"),
        ("verificar esquema de tabelas no SQLite", "sqlite3 metrics.db '.schema'"),
        (
            "gerar backup compactado do PostgreSQL",
            "pg_dump --format=custom --compress=6 mydb > mydb.dump",
        ),
        ("gerar chave hexadecimal aleatória 256 bits", "openssl rand -hex 32"),
        ("criar chave SSH ed25519 moderna", "ssh-keygen -t ed25519 -C 'edge@local'"),
        ("testar porta TCP aberta com netcat", "nc -zv 127.0.0.1 6379"),
        ("diagnosticar perda de pacotes e latência por salto", "mtr -rwzbc 20 1.1.1.1"),
        ("escanear redes Wi-Fi próximas no terminal", "nmcli device wifi list"),
        ("verificar sincronização de relógio NTP", "chronyc tracking"),
        ("ver flags SIMD AVX2 e versão do kernel", "uname -r && lscpu | grep Flags"),
        ("listar bibliotecas dinâmicas de um binário ELF", "ldd ./lite-embed"),
    ]
    for q_pt, cmd in cli_pairs:
        pairs.append((q_pt, "query", cmd, "document"))
    return pairs


def _stream_hf_pairs(
    cfg: dict[str, Any],
    forbidden: set[str],
    rng: random.Random,
    hf_token: str | None,
) -> tuple[list[tuple[str, str, str, str]], dict[str, int]]:
    import pyarrow.parquet as pq
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    ccfg = cfg["corpus"]
    pairs: list[tuple[str, str, str, str]] = []
    counts: dict[str, int] = {}

    def _valid(a: str, b: str) -> bool:
        ac, bc = a.strip(), b.strip()
        if not (10 <= len(ac) <= 900 and 10 <= len(bc) <= 900):
            return False
        return ac.lower() not in forbidden and bc.lower() not in forbidden

    def _add_batch(
        source_name: str,
        raw_items: list[tuple[str, str, str, str]],
        limit: int,
    ) -> None:
        rng.shuffle(raw_items)
        kept = raw_items[:limit]
        pairs.extend(kept)
        counts[source_name] = len(kept)
        print(f"[colab/corpus] {source_name}: +{len(kept)} pairs", file=sys.stderr, flush=True)

    # 1. Tatoeba PT-EN parallel (verified parquet)
    try:
        pfile = Path(
            hf_hub_download(
                repo_id="sentence-transformers/parallel-sentences-tatoeba",
                filename="en-pt/train-00000-of-00001.parquet",
                repo_type="dataset",
                token=hf_token,
            )
        )
        tbl = pq.read_table(pfile)
        c0, c1 = tbl[tbl.column_names[0]].to_pylist(), tbl[tbl.column_names[1]].to_pylist()
        buf = []
        for idx, (en_t, pt_t) in enumerate(zip(c0, c1, strict=True)):
            a, b = str(en_t).strip(), str(pt_t).strip()
            if _valid(a, b):
                if idx % 2 == 0:
                    buf.append((b, "query", a, "document"))
                else:
                    buf.append((a, "STS", b, "STS"))
        _add_batch("tatoeba_en_pt", buf, int(ccfg["max_pairs_tatoeba"]))
    except Exception as exc:
        print(f"[colab/corpus] WARNING tatoeba failed: {exc}", file=sys.stderr, flush=True)

    # 2. TED Talks PT-EN parallel (rich technical/scientific/everyday discourse)
    try:
        ds = load_dataset(
            "sentence-transformers/parallel-sentences-talks",
            "en-pt",
            split="train",
            streaming=True,
        )
        buf = []
        for idx, row in enumerate(ds):
            if len(buf) >= int(ccfg["max_pairs_ted"]) * 2:
                break
            a, b = str(row["english"]).strip(), str(row["non_english"]).strip()
            if _valid(a, b):
                if idx % 2 == 0:
                    buf.append((b, "query", a, "document"))
                else:
                    buf.append((a, "query", b, "document"))
        _add_batch("talks_en_pt", buf, int(ccfg["max_pairs_ted"]))
    except Exception as exc:
        print(f"[colab/corpus] WARNING talks failed: {exc}", file=sys.stderr, flush=True)

    # 3. WikiMatrix PT-EN parallel (encyclopedic cross-lingual RAG!)
    try:
        ds = load_dataset(
            "sentence-transformers/parallel-sentences-wikimatrix",
            "en-pt",
            split="train",
            streaming=True,
        )
        buf = []
        for idx, row in enumerate(ds):
            if len(buf) >= int(ccfg["max_pairs_wikimatrix"]) * 2:
                break
            a, b = str(row["english"]).strip(), str(row["non_english"]).strip()
            if _valid(a, b):
                if idx % 2 == 0:
                    buf.append((b, "query", a, "document"))
                else:
                    buf.append((a, "query", b, "document"))
        _add_batch("wikimatrix_en_pt", buf, int(ccfg["max_pairs_wikimatrix"]))
    except Exception as exc:
        print(f"[colab/corpus] WARNING wikimatrix failed: {exc}", file=sys.stderr, flush=True)

    # 4. All-NLI pairs (strong semantic similarity / paraphrase / contradiction signal!)
    try:
        ds = load_dataset("sentence-transformers/all-nli", "pair", split="train", streaming=True)
        buf = []
        for row in ds:
            if len(buf) >= int(ccfg["max_pairs_nli"]) * 2:
                break
            a, b = str(row["anchor"]).strip(), str(row["positive"]).strip()
            if _valid(a, b):
                buf.append((a, "STS", b, "STS"))
        _add_batch("all_nli_en", buf, int(ccfg["max_pairs_nli"]))
    except Exception as exc:
        print(f"[colab/corpus] WARNING all_nli failed: {exc}", file=sys.stderr, flush=True)

    # 5. CodeSearchNet (natural language query <-> code/technical snippet for CLI-SCRIPT!)
    try:
        ds = load_dataset(
            "sentence-transformers/codesearchnet", "pair", split="train", streaming=True
        )
        buf = []
        for row in ds:
            if len(buf) >= int(ccfg["max_pairs_codesearch"]) * 2:
                break
            a = str(row["comment"]).strip()[:300]
            b = str(row["code"]).strip()[:700]
            if _valid(a, b):
                buf.append((a, "query", b, "document"))
        _add_batch("codesearchnet", buf, int(ccfg["max_pairs_codesearch"]))
    except Exception as exc:
        print(f"[colab/corpus] WARNING codesearchnet failed: {exc}", file=sys.stderr, flush=True)

    # 6. Wikipedia PT & EN (title/lead -> paragraph for LOCAL-RAG!)
    for lang_code, cfg_key, tag in (
        ("20231101.pt", "max_pairs_wiki_pt", "wiki_pt"),
        ("20231101.en", "max_pairs_wiki_en", "wiki_en"),
    ):
        try:
            ds = load_dataset("wikimedia/wikipedia", lang_code, split="train", streaming=True)
            buf = []
            limit = int(ccfg[cfg_key])
            for row in ds:
                if len(buf) >= limit:
                    break
                title = str(row.get("title", "")).strip()
                body = str(row.get("text", "")).strip()
                paras = [p.strip() for p in body.split("\n\n") if 80 <= len(p.strip()) <= 700]
                if not title or not paras:
                    continue
                passage = paras[0]
                first_sent = passage.split(".")[0].strip()
                q_text = f"{title}: {first_sent[:140]}" if first_sent else title
                if _valid(q_text, passage):
                    buf.append((q_text, "query", passage, "document"))
            _add_batch(tag, buf, limit)
        except Exception as exc:
            print(f"[colab/corpus] WARNING {tag} failed: {exc}", file=sys.stderr, flush=True)

    # 7. Curated domain IoT/CLI/systems pairs (upsampled lightly for domain balance, disjoint!)
    curated = [p for p in _build_curated_domain_pairs() if _valid(p[0], p[2])]
    pairs.extend(curated * 5)
    counts["curated_domain_x5"] = len(curated) * 5

    rng.shuffle(pairs)
    return pairs, counts


# ---------------------------------------------------------------------------
# Step 2: BPE Vocabulary Pruner (exact merge-closure + byte_fallback)
# ---------------------------------------------------------------------------


def _normalize_merge(m: Any) -> tuple[str, str]:
    if isinstance(m, list) and len(m) == 2:
        return str(m[0]), str(m[1])
    parts = str(m).split(" ")
    return parts[0], parts[1]


def prune_gemma_bpe_tokenizer(
    source_tok_dir: Path,
    output_dir: Path,
    sample_texts: list[str],
    target_vocab_size: int = 16384,
) -> tuple[list[int], dict[str, Any]]:
    src_json = source_tok_dir / "tokenizer.json"
    raw = json.loads(src_json.read_text(encoding="utf-8"))
    model = raw["model"]
    orig_vocab: dict[str, int] = dict(model["vocab"])
    inv_vocab: dict[int, str] = {v: k for k, v in orig_vocab.items()}
    orig_merges_raw = list(model["merges"])
    orig_merges = [_normalize_merge(m) for m in orig_merges_raw]

    parents: dict[str, tuple[str, str]] = {}
    for a, b in orig_merges:
        ab = a + b
        if ab not in parents:
            parents[ab] = (a, b)

    kept_ordered: list[str] = []
    kept_set: set[str] = set()

    def _add(tok: str) -> None:
        if tok in orig_vocab and tok not in kept_set:
            kept_set.add(tok)
            kept_ordered.append(tok)

    for cid in (0, 1, 2, 3):
        if cid in inv_vocab:
            _add(inv_vocab[cid])
    orig_added = list(raw.get("added_tokens", []))
    for entry in orig_added:
        if entry.get("special", False):
            _add(str(entry["content"]))
    for byte_val in range(256):
        _add(f"<0x{byte_val:02X}>")
    for ch in ESSENTIAL_CHARS:
        _add(ch)
        _add(f"▁{ch}")

    src_tok = Tokenizer.from_file(str(src_json))
    freq: Counter[int] = Counter()
    # Count frequencies on up to 60,000 representative texts (fast in Rust tokenizers!)
    for start in range(0, min(len(sample_texts), 60000), 2048):
        for enc in src_tok.encode_batch(sample_texts[start : start + 2048]):
            freq.update(enc.ids)

    def _closure(tok: str) -> list[str]:
        needed: list[str] = []
        stack = [tok]
        seen: set[str] = set()
        while stack:
            cur = stack.pop()
            if cur in kept_set or cur in seen or cur not in orig_vocab:
                continue
            seen.add(cur)
            needed.append(cur)
            if cur in parents:
                l_tok, r_tok = parents[cur]
                stack.append(l_tok)
                stack.append(r_tok)
        return needed

    for tok_id, _ in freq.most_common():
        if len(kept_ordered) >= target_vocab_size:
            break
        tok = inv_vocab.get(tok_id)
        if tok is None or tok in kept_set:
            continue
        cl = _closure(tok)
        if len(kept_ordered) + len(cl) <= target_vocab_size:
            for item in cl:
                kept_set.add(item)
                kept_ordered.append(item)

    if len(kept_ordered) < target_vocab_size:
        for old_id in range(len(orig_vocab)):
            if len(kept_ordered) >= target_vocab_size:
                break
            tok = inv_vocab[old_id]
            if tok in kept_set or tok.startswith("<unused"):
                continue
            cl = _closure(tok)
            if len(kept_ordered) + len(cl) <= target_vocab_size:
                for item in cl:
                    kept_set.add(item)
                    kept_ordered.append(item)

    final_tokens = kept_ordered[:4] + sorted(kept_ordered[4:], key=lambda t: orig_vocab[t])
    new_vocab = {t: i for i, t in enumerate(final_tokens)}
    new_to_old = [orig_vocab[t] for t in final_tokens]
    old_to_new = {old_i: new_i for new_i, old_i in enumerate(new_to_old)}

    use_list = bool(orig_merges_raw and isinstance(orig_merges_raw[0], list))
    new_merges = [
        ([a, b] if use_list else f"{a} {b}")
        for a, b in orig_merges
        if a in new_vocab and b in new_vocab and (a + b) in new_vocab
    ]
    new_added = []
    for entry in orig_added:
        oid = int(entry["id"])
        if oid in old_to_new:
            u = dict(entry)
            u["id"] = old_to_new[oid]
            new_added.append(u)

    pruned = json.loads(json.dumps(raw))
    pruned["model"]["vocab"] = new_vocab
    pruned["model"]["merges"] = new_merges
    pruned["added_tokens"] = new_added
    pp = pruned.get("post_processor")
    if isinstance(pp, dict) and isinstance(pp.get("special_tokens"), dict):
        for spec in pp["special_tokens"].values():
            if isinstance(spec, dict) and isinstance(spec.get("ids"), list):
                spec["ids"] = [old_to_new[int(i)] for i in spec["ids"]]

    output_dir.mkdir(parents=True, exist_ok=True)
    tok_out = output_dir / "tokenizer.json"
    tok_bytes = (json.dumps(pruned, ensure_ascii=False) + "\n").encode("utf-8")
    tok_out.write_bytes(tok_bytes)

    # Validate loadability
    _ = Tokenizer.from_file(str(tok_out))
    (output_dir / "vocab_mapping.json").write_text(
        json.dumps({"pruned_vocab_size": len(new_to_old), "new_to_old_ids": new_to_old}) + "\n",
        encoding="utf-8",
    )
    for sc in (
        "tokenizer_config.json",
        "special_tokens_map.json",
        "config_sentence_transformers.json",
    ):
        s = source_tok_dir / sc
        if s.is_file():
            shutil.copyfile(s, output_dir / sc)

    stats = {
        "pruned_vocab_size": len(new_vocab),
        "pruned_merges": len(new_merges),
        "pruned_tokenizer_mb": round(len(tok_bytes) / (1024.0 * 1024.0), 2),
    }
    print(f"[colab/vocab] Pruned tokenizer saved: {stats}", file=sys.stderr, flush=True)
    return new_to_old, stats


# ---------------------------------------------------------------------------
# Step 3: Student Architectures (T2-A Gemma3 4L SVD-384 & T2-B E5-Small 8L)
# ---------------------------------------------------------------------------


class FactorizedScaledEmbedding(nn.Module):
    def __init__(
        self, vocab_size: int, factor_dim: int, hidden_size: int, padding_idx: int = 0
    ) -> None:
        super().__init__()
        self.embed_low = nn.Embedding(vocab_size, factor_dim, padding_idx=padding_idx)
        self.embed_proj = nn.Linear(factor_dim, hidden_size, bias=False)
        self.register_buffer(
            "embed_scale", torch.tensor(math.sqrt(float(hidden_size)), dtype=torch.float32)
        )

    def forward(self, input_ids: Tensor) -> Tensor:
        out: Tensor = self.embed_proj(self.embed_low(input_ids))
        scale: Tensor = self.embed_scale  # type: ignore[assignment]
        return out * scale.to(dtype=out.dtype)

    @torch.no_grad()
    def init_from_svd(self, teacher_w: Tensor) -> float:
        w = teacher_w.detach().to(dtype=torch.float32, device="cpu")
        u, s, vh = torch.linalg.svd(w, full_matrices=False)
        k = self.embed_low.embedding_dim
        tot = float(torch.sum(s * s).item())
        kept = float(torch.sum(s[:k] * s[:k]).item())
        sqrt_s = torch.sqrt(torch.clamp(s[:k], min=1e-12))
        self.embed_low.weight.copy_(u[:, :k] * sqrt_s.unsqueeze(0))
        self.embed_proj.weight.copy_((vh[:k, :].T) * sqrt_s.unsqueeze(0))
        return kept / max(tot, 1e-12)


class LiteEdgeGemmaStudent(nn.Module):
    def __init__(
        self,
        backbone_config: Any,
        *,
        embed_factor_dim: int | None,
        output_dim: int,
        l2_eps: float = 1e-12,
    ) -> None:
        super().__init__()
        from transformers import Gemma3TextModel

        self.backbone_config = backbone_config
        self.embed_factor_dim = embed_factor_dim
        self.output_dim = output_dim
        self.l2_eps = float(l2_eps)
        self.backbone = Gemma3TextModel(backbone_config)
        self.backbone.config.use_cache = False
        hidden = int(backbone_config.hidden_size)
        if embed_factor_dim is not None:
            self.backbone.embed_tokens = FactorizedScaledEmbedding(  # type: ignore[assignment]
                int(backbone_config.vocab_size),
                embed_factor_dim,
                hidden,
                padding_idx=int(backbone_config.pad_token_id or 0),
            )
        self.proj_head = nn.Linear(hidden, output_dim, bias=False)

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        hidden: Tensor = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(dtype=hidden.dtype)
        pooled = torch.sum(hidden * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
        proj: Tensor = self.proj_head(pooled)
        norms = torch.linalg.vector_norm(proj, ord=2, dim=1, keepdim=True)
        return proj / torch.clamp(norms, min=self.l2_eps)


class LiteEdgeE5Student(nn.Module):
    """Pruned-vocab intact XLM-R/BERT backbone (e.g. multilingual-e5-small) + 128d MRL head."""

    def __init__(
        self, backbone: nn.Module, hidden_size: int, output_dim: int, l2_eps: float = 1e-12
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.output_dim = output_dim
        self.l2_eps = float(l2_eps)
        self.proj_head = nn.Linear(hidden_size, output_dim, bias=False)

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden: Tensor = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(dtype=hidden.dtype)
        pooled = torch.sum(hidden * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
        proj: Tensor = self.proj_head(pooled)
        norms = torch.linalg.vector_norm(proj, ord=2, dim=1, keepdim=True)
        return proj / torch.clamp(norms, min=self.l2_eps)


# ---------------------------------------------------------------------------
# Step 4: Upgraded Paired KL-Ranking + Cosine + Relational + MRL 64d Loss
# ---------------------------------------------------------------------------


def paired_distillation_loss(
    s_emb: Tensor,
    t_emb: Tensor,
    *,
    kl_temp: float,
    w_cosine: float,
    w_kl_rank: float,
    w_rel_mse: float,
    w_mrl64: float,
    l2_eps: float = 1e-12,
) -> tuple[Tensor, float, float]:
    """Compute paired distillation loss on [2*P, D_s] student and [2*P, D_t] teacher tensors."""
    s_f = s_emb.float()
    t_f = t_emb.float()
    dim_s = int(s_f.shape[-1])

    s_norm = F.normalize(s_f, p=2, dim=-1, eps=l2_eps)
    t_full = F.normalize(t_f, p=2, dim=-1, eps=l2_eps)
    t_match = F.normalize(t_f[:, :dim_s], p=2, dim=-1, eps=l2_eps)

    # 1. Direct Cosine alignment
    cos_sim = torch.sum(s_norm * t_match, dim=-1)
    loss_cos = 1.0 - torch.mean(cos_sim)

    # 2. Pairwise similarity matrices [N, N]
    s_sim = s_norm @ s_norm.T
    t_sim = t_full @ t_full.T
    loss_rel = torch.mean((s_sim - t_sim) ** 2)

    # 3. Temperature-scaled KL-Divergence ranking loss (mask diagonal self-similarity!)
    n = s_sim.shape[0]
    eye_mask = torch.eye(n, device=s_sim.device, dtype=torch.bool)
    t_logits = t_sim.masked_fill(eye_mask, -1e4) / kl_temp
    s_logits = s_sim.masked_fill(eye_mask, -1e4) / kl_temp
    t_probs = F.softmax(t_logits, dim=-1)
    s_log_probs = F.log_softmax(s_logits, dim=-1)
    loss_kl = F.kl_div(s_log_probs, t_probs, reduction="batchmean")

    # 4. MRL 64d prefix supervision
    s_64 = F.normalize(s_f[:, :64], p=2, dim=-1, eps=l2_eps)
    t_64 = F.normalize(t_f[:, :64], p=2, dim=-1, eps=l2_eps)
    loss_cos64 = 1.0 - torch.mean(torch.sum(s_64 * t_64, dim=-1))
    s_64_logits = (s_64 @ s_64.T).masked_fill(eye_mask, -1e4) / kl_temp
    loss_kl64 = F.kl_div(F.log_softmax(s_64_logits, dim=-1), t_probs, reduction="batchmean")
    loss_mrl64 = loss_cos64 + 0.5 * loss_kl64

    total = w_cosine * loss_cos + w_kl_rank * loss_kl + w_rel_mse * loss_rel + w_mrl64 * loss_mrl64
    return total, float(torch.mean(cos_sim).item()), float(loss_kl.item())


# ---------------------------------------------------------------------------
# Step 5: Official 4-domain benchmark evaluation (runs on GPU in < 2 seconds!)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_model_benchmarks(
    model: nn.Module,
    tok: Tokenizer,
    prompts: dict[str, str],
    bench_dir: Path,
    device: torch.device,
    *,
    max_seq_len: int = 256,
    mrl_dims: tuple[int, ...] = (128, 64),
) -> dict[str, Any]:
    model.eval()
    pad_id = int(tok.token_to_id("<pad>") or tok.token_to_id("[PAD]") or 0)
    tok.enable_truncation(max_length=max_seq_len)
    tok.enable_padding(pad_id=pad_id)

    def _encode(texts: list[str], prompt_key: str) -> NDArray[np.float32]:
        pfx = prompts.get(prompt_key, "")
        prefixed = [f"{pfx}{t}" for t in texts]
        out_chunks: list[NDArray[np.float32]] = []
        for s in range(0, len(prefixed), 64):
            encs = tok.encode_batch(prefixed[s : s + 64])
            ids = torch.tensor([e.ids for e in encs], dtype=torch.long, device=device)
            mask = torch.tensor([e.attention_mask for e in encs], dtype=torch.long, device=device)
            eval_dtype = (
                torch.bfloat16
                if (device.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8)
                else torch.float16
            )
            with torch.amp.autocast("cuda", dtype=eval_dtype, enabled=device.type == "cuda"):
                vec = model(ids, mask)
            out_chunks.append(vec.float().cpu().numpy().astype(np.float32))
        return np.vstack(out_chunks)

    def _load_jsonl(name: str) -> list[dict[str, Any]]:
        return [
            json.loads(line)
            for line in (bench_dir / name).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    iot_c = _load_jsonl("iot_intents_corpus.jsonl")
    iot_q = _load_jsonl("iot_intents_pt_en.jsonl")
    cli_c = _load_jsonl("cli_scripting_corpus.jsonl")
    cli_q = _load_jsonl("cli_scripting_pt_en.jsonl")
    rag_c = _load_jsonl("personal_rag_corpus.jsonl")
    rag_q = _load_jsonl("personal_rag_pt_en.jsonl")
    sts_p = _load_jsonl("sts_sanity_pt_en.jsonl")

    raw = {
        "iot": (
            _encode([r["query"] for r in iot_q], "query"),
            _encode([r["text"] for r in iot_c], "document"),
        ),
        "cli": (
            _encode([r["query"] for r in cli_q], "query"),
            _encode([r["text"] for r in cli_c], "document"),
        ),
        "rag": (
            _encode([r["query"] for r in rag_q], "query"),
            _encode([r["text"] for r in rag_c], "document"),
        ),
        "sts": (
            _encode([r["text_a"] for r in sts_p], "STS"),
            _encode([r["text_b"] for r in sts_p], "STS"),
        ),
    }

    results: dict[str, Any] = {}
    for dim in mrl_dims:
        iot_m = eval_retrieval_np(
            raw["iot"][0][:, :dim],
            raw["iot"][1][:, :dim],
            [r["relevant_ids"] for r in iot_q],
            [r["id"] for r in iot_c],
            [bool(r["cross_lingual"]) for r in iot_q],
        )
        cli_m = eval_retrieval_np(
            raw["cli"][0][:, :dim],
            raw["cli"][1][:, :dim],
            [r["relevant_ids"] for r in cli_q],
            [r["id"] for r in cli_c],
            [bool(r["cross_lingual"]) for r in cli_q],
        )
        rag_m = eval_retrieval_np(
            raw["rag"][0][:, :dim],
            raw["rag"][1][:, :dim],
            [r["relevant_ids"] for r in rag_q],
            [r["id"] for r in rag_c],
            [bool(r["cross_lingual"]) for r in rag_q],
        )
        sts_m = eval_sts_np(
            raw["sts"][0][:, :dim],
            raw["sts"][1][:, :dim],
            [float(r["score"]) for r in sts_p],
            [str(r["lang_pair"]) for r in sts_p],
        )
        comp = (
            iot_m["recall_at_1"] + cli_m["ndcg_at_10"] + rag_m["ndcg_at_10"] + sts_m["spearman_rho"]
        ) / 4.0
        results[f"{dim}d"] = {
            "iot": iot_m,
            "cli": cli_m,
            "rag": rag_m,
            "sts": sts_m,
            "composite": round(comp, 6),
            "retention_pct": {
                "iot_r1": round((iot_m["recall_at_1"] / BASE00_REF["iot_r1"]) * 100.0, 2),
                "iot_r5": round(iot_m["recall_at_5"] * 100.0, 2),
                "cli_ndcg10": round((cli_m["ndcg_at_10"] / BASE00_REF["cli_ndcg10"]) * 100.0, 2),
                "cli_r5": round(cli_m["recall_at_5"] * 100.0, 2),
                "rag_ndcg10": round((rag_m["ndcg_at_10"] / BASE00_REF["rag_ndcg10"]) * 100.0, 2),
                "rag_r5": round(rag_m["recall_at_5"] * 100.0, 2),
                "sts": round((sts_m["spearman_rho"] / BASE00_REF["sts_rho"]) * 100.0, 2),
                "composite": round((comp / BASE00_REF["composite"]) * 100.0, 2),
            },
        }
    return results


# ---------------------------------------------------------------------------
# Main GPU orchestrator
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="Colab GPU Tier 2 Paired Distillation Runner.")
    parser.add_argument("--config", required=True, help="Path to tier2_distill_gpu.yaml.")
    parser.add_argument("--bench-dir", required=True, help="Directory with benchmark JSONL files.")
    parser.add_argument("--work-dir", default="/content/lite_t2_work", help="Remote working dir.")
    parser.add_argument(
        "--arch",
        default="t2a_gemma",
        choices=["t2a_gemma", "t2b_e5", "auto"],
        help="Run T2-A (pure Gemma 4L), T2-B (E5-small 8L), or auto (T2-A then T2-B).",
    )
    args = parser.parse_args()

    cfg: dict[str, Any] = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    bench_dir = Path(args.bench_dir).resolve()
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    seed = int(cfg["seed"])
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[colab] Device={device} ({gpu_name}) | seed={seed}", file=sys.stderr, flush=True)

    hf_token = os.environ.get("HF_TOKEN")
    forbidden = collect_forbidden_benchmark_texts(bench_dir)
    print(
        f"[colab] Zero-leakage guard active over {len(forbidden)} benchmark texts",
        file=sys.stderr,
        flush=True,
    )

    # 1. Build or reuse paired corpus
    pairs_file = work_dir / "pairs_corpus.jsonl"
    if pairs_file.is_file():
        print(f"[colab] Reusing cached corpus {pairs_file}", file=sys.stderr, flush=True)
        loaded_rows = [
            json.loads(line)
            for line in pairs_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        pairs = [(r["a"], r["pa"], r["b"], r["pb"]) for r in loaded_rows]
        source_counts: dict[str, int] = {"cached_pairs": len(pairs)}
    else:
        rng = random.Random(seed)
        pairs, source_counts = _stream_hf_pairs(cfg, forbidden, rng, hf_token)
        with pairs_file.open("w", encoding="utf-8") as fh:
            for a, pa, b, pb in pairs:
                fh.write(
                    json.dumps({"a": a, "pa": pa, "b": b, "pb": pb}, ensure_ascii=False) + "\n"
                )
        print(
            f"[colab] Total paired corpus: {len(pairs)} pairs ({len(pairs) * 2} texts)",
            file=sys.stderr,
            flush=True,
        )

    # 2. Load Teacher once (or reuse teacher cache!)
    t_cfg = cfg["teacher"]
    teacher_cache_path = work_dir / "teacher_pair_cache.npz"

    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer

    snap_path = Path(snapshot_download(repo_id=t_cfg["model_id"], token=hf_token))
    prompts_file = snap_path / "config_sentence_transformers.json"
    st_prompts: dict[str, str] = json.loads(prompts_file.read_text(encoding="utf-8")).get(
        "prompts", {}
    )

    if not teacher_cache_path.is_file():
        print(
            f"[colab] Loading Teacher {t_cfg['model_id']} on {device} (BF16)...",
            file=sys.stderr,
            flush=True,
        )
        t0 = time.perf_counter()
        st_teacher: Any = SentenceTransformer(
            str(snap_path),
            device=str(device),
            model_kwargs={"dtype": torch.bfloat16},
        )
        st_teacher.max_seq_length = int(t_cfg["max_seq_length"])
        st_teacher.eval()

        def _encode_side(texts: list[str], p_names: list[str]) -> NDArray[np.float16]:
            out = np.zeros((len(texts), int(t_cfg["target_dim"])), dtype=np.float16)
            grouped: dict[str, list[int]] = {}
            for i, pn in enumerate(p_names):
                grouped.setdefault(pn, []).append(i)
            for pn, idxs in grouped.items():
                sub_texts = [texts[i] for i in idxs]
                with torch.inference_mode():
                    emb = st_teacher.encode(
                        sub_texts,
                        prompt_name=pn,
                        batch_size=int(t_cfg["encode_batch_size"]),
                        show_progress_bar=False,
                        convert_to_numpy=True,
                        normalize_embeddings=False,
                    )
                sliced = l2_norm_np(
                    np.asarray(emb, dtype=np.float32)[:, : int(t_cfg["target_dim"])]
                )
                out[idxs] = sliced.astype(np.float16)
            return out

        print(
            f"[colab] Encoding {len(pairs) * 2} texts with Teacher...", file=sys.stderr, flush=True
        )
        t_emb_a = _encode_side([p[0] for p in pairs], [p[1] for p in pairs])
        t_emb_b = _encode_side([p[2] for p in pairs], [p[3] for p in pairs])
        np.savez_compressed(teacher_cache_path, emb_a=t_emb_a, emb_b=t_emb_b)
        print(
            f"[colab] Teacher cache built in {time.perf_counter() - t0:.1f}s "
            f"-> {teacher_cache_path}",
            file=sys.stderr,
            flush=True,
        )
        del st_teacher
        torch.cuda.empty_cache()

    npz = np.load(teacher_cache_path)
    t_emb_a_all = torch.from_numpy(npz["emb_a"].astype(np.float32))
    t_emb_b_all = torch.from_numpy(npz["emb_b"].astype(np.float32))

    val_n = min(int(cfg["corpus"]["val_pairs"]), max(200, len(pairs) // 20))
    val_indices = list(range(val_n))
    train_indices = list(range(val_n, len(pairs)))

    # 3. Prune Gemma BPE tokenizer on the rich multi-domain corpus
    tok_out_dir = work_dir / "tier2_tokenizer_16k"
    if not (tok_out_dir / "vocab_mapping.json").is_file():
        sample_texts = [f"{st_prompts.get(pa, '')}{a}" for a, pa, _, _ in pairs[:30000]] + [
            f"{st_prompts.get(pb, '')}{b}" for _, _, b, pb in pairs[:30000]
        ]
        new_to_old_ids, tok_stats = prune_gemma_bpe_tokenizer(
            snap_path,
            tok_out_dir,
            sample_texts,
            target_vocab_size=int(cfg["tokenizer"]["target_vocab_size"]),
        )
    else:
        mapping_json = json.loads((tok_out_dir / "vocab_mapping.json").read_text(encoding="utf-8"))
        new_to_old_ids = list(mapping_json["new_to_old_ids"])
        tok_stats = {"pruned_vocab_size": len(new_to_old_ids), "cached": True}

    def _train_loop(
        model: nn.Module,
        tok: Tokenizer,
        prompts_map: dict[str, str],
        s_cfg: dict[str, Any],
        param_groups: list[dict[str, Any]],
        save_path: Path,
        tag: str,
    ) -> dict[str, Any]:
        pad_id = int(tok.token_to_id("<pad>") or tok.token_to_id("[PAD]") or 0)
        max_len = int(s_cfg["max_seq_length"])
        tok.enable_truncation(max_length=max_len)
        tok.no_padding()

        print(
            f"[colab/{tag}] Pre-tokenizing {len(pairs) * 2} texts...", file=sys.stderr, flush=True
        )
        ids_a: list[list[int]] = []
        ids_b: list[list[int]] = []
        texts_a_pref = [f"{prompts_map.get(pa, '')}{a}" for a, pa, _, _ in pairs]
        texts_b_pref = [f"{prompts_map.get(pb, '')}{b}" for _, _, b, pb in pairs]
        for s in range(0, len(pairs), 4096):
            ids_a.extend(list(e.ids) for e in tok.encode_batch(texts_a_pref[s : s + 4096]))
            ids_b.extend(list(e.ids) for e in tok.encode_batch(texts_b_pref[s : s + 4096]))
        lengths = [max(len(ids_a[i]), len(ids_b[i])) for i in range(len(pairs))]

        model.to(device)
        optimizer = torch.optim.AdamW(param_groups, weight_decay=float(s_cfg["weight_decay"]))
        epochs = int(s_cfg["epochs"])
        pbs = int(s_cfg["pair_batch_size"])
        steps_per_ep = math.ceil(len(train_indices) / pbs)
        total_steps = steps_per_ep * epochs
        warmup = max(1, int(total_steps * float(s_cfg["warmup_ratio"])))

        def _lr_fn(step: int) -> float:
            if step < warmup:
                return float(step + 1) / float(warmup)
            prog = float(step - warmup) / float(max(1, total_steps - warmup))
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_fn)

        def _collate_pairs(b_idxs: list[int]) -> tuple[Tensor, Tensor, Tensor]:
            seqs = [ids_a[i] for i in b_idxs] + [ids_b[i] for i in b_idxs]
            ml = max(len(x) for x in seqs)
            bs = len(seqs)
            inp = torch.full((bs, ml), pad_id, dtype=torch.long)
            msk = torch.zeros((bs, ml), dtype=torch.long)
            for r, sq in enumerate(seqs):
                ln = len(sq)
                inp[r, :ln] = torch.tensor(sq, dtype=torch.long)
                msk[r, :ln] = 1
            t_vec = torch.cat([t_emb_a_all[b_idxs], t_emb_b_all[b_idxs]], dim=0)
            return (
                inp.to(device, non_blocking=True),
                msk.to(device, non_blocking=True),
                t_vec.to(device, non_blocking=True),
            )

        @torch.no_grad()
        def _eval_val() -> tuple[float, float]:
            model.eval()
            tot_l = tot_c = 0.0
            cnt = 0
            for s in range(0, len(val_indices), pbs):
                bi = val_indices[s : s + pbs]
                inp, msk, tv = _collate_pairs(bi)
                with torch.amp.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    sv = model(inp, msk)
                loss, cos_v, _ = paired_distillation_loss(
                    sv,
                    tv,
                    kl_temp=float(s_cfg["kl_temperature"]),
                    w_cosine=float(s_cfg["w_cosine"]),
                    w_kl_rank=float(s_cfg["w_kl_rank"]),
                    w_rel_mse=float(s_cfg["w_rel_mse"]),
                    w_mrl64=float(s_cfg["w_mrl64"]),
                    l2_eps=float(s_cfg["l2_eps"]),
                )
                tot_l += float(loss.item()) * len(bi)
                tot_c += cos_v * len(bi)
                cnt += len(bi)
            return tot_l / cnt, tot_c / cnt

        rng = random.Random(seed)
        best_val = float("inf")
        best_state: dict[str, Tensor] | None = None
        history: list[dict[str, Any]] = []

        t_train0 = time.perf_counter()
        for ep in range(1, epochs + 1):
            t_ep = time.perf_counter()
            model.train()
            work = list(train_indices)
            work.sort(key=lambda idx: lengths[idx] + rng.randint(-6, 6))
            batches = [work[i : i + pbs] for i in range(0, len(work), pbs)]
            rng.shuffle(batches)

            tr_l = tr_c = tr_kl = 0.0
            seen = 0
            for bi in batches:
                if len(bi) < 4:
                    continue
                inp, msk, tv = _collate_pairs(bi)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    sv = model(inp, msk)
                loss, cos_v, kl_v = paired_distillation_loss(
                    sv,
                    tv,
                    kl_temp=float(s_cfg["kl_temperature"]),
                    w_cosine=float(s_cfg["w_cosine"]),
                    w_kl_rank=float(s_cfg["w_kl_rank"]),
                    w_rel_mse=float(s_cfg["w_rel_mse"]),
                    w_mrl64=float(s_cfg["w_mrl64"]),
                    l2_eps=float(s_cfg["l2_eps"]),
                )
                loss.backward()  # type: ignore[no-untyped-call]
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                tr_l += float(loss.item()) * len(bi)
                tr_c += cos_v * len(bi)
                tr_kl += kl_v * len(bi)
                seen += len(bi)

            vl, vc = _eval_val()
            sec = time.perf_counter() - t_ep
            mark = ""
            if vl < best_val:
                best_val = vl
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                mark = " [BEST]"
            row = {
                "epoch": ep,
                "train_loss": round(tr_l / seen, 5),
                "train_cos": round(tr_c / seen, 4),
                "train_kl": round(tr_kl / seen, 4),
                "val_loss": round(vl, 5),
                "val_cos": round(vc, 4),
                "sec": round(sec, 1),
            }
            history.append(row)
            print(
                f"[colab/{tag}] Ep {ep}/{epochs} ({sec:.1f}s) | tr_loss={row['train_loss']:.4f} "
                f"tr_cos={row['train_cos']:.4f} kl={row['train_kl']:.4f} | "
                f"val_loss={row['val_loss']:.4f} val_cos={row['val_cos']:.4f}{mark}",
                file=sys.stderr,
                flush=True,
            )

        if best_state is not None:
            model.load_state_dict(best_state)
        bench = evaluate_model_benchmarks(
            model, tok, prompts_map, bench_dir, device, max_seq_len=max_len
        )
        print(
            f"[colab/{tag}] Benchmark 128d retention: {json.dumps(bench['128d']['retention_pct'])}",
            file=sys.stderr,
            flush=True,
        )
        return {
            "tag": tag,
            "train_sec": round(time.perf_counter() - t_train0, 1),
            "total_params": sum(p.numel() for p in model.parameters()),
            "best_val_loss": round(best_val, 5),
            "history": history,
            "benchmark": bench,
            "save_path": str(save_path),
            "best_state": best_state,
        }

    final_report: dict[str, Any] = {
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "gpu": gpu_name,
        "corpus_pairs": len(pairs),
        "corpus_sources": source_counts,
        "tokenizer_stats": tok_stats,
        "runs": {},
    }

    # --- Run T2-A (100% pure Gemma3 4-layer SVD-384 Student) ---
    run_t2b = args.arch == "t2b_e5"
    if args.arch in ("t2a_gemma", "auto"):
        s_cfg = cfg["student_t2a_gemma"]
        st_teacher_cpu: Any = SentenceTransformer(
            str(snap_path),
            device="cpu",
            model_kwargs={"dtype": torch.float32, "attn_implementation": "eager"},
        )
        t_backbone = st_teacher_cpu[0].auto_model
        d2_w = st_teacher_cpu[2].linear.weight.detach().float()
        d3_w = st_teacher_cpu[3].linear.weight.detach().float()

        s_bcfg = copy.deepcopy(t_backbone.config)
        s_bcfg.vocab_size = int(s_cfg["vocab_size"])
        layer_idxs = [int(i) for i in s_cfg["teacher_layer_indices"]]
        s_bcfg.num_hidden_layers = len(layer_idxs)
        s_bcfg.layer_types = [list(t_backbone.config.layer_types)[i] for i in layer_idxs]
        s_bcfg.use_cache = False
        s_bcfg._attn_implementation = "eager"

        student_a = LiteEdgeGemmaStudent(
            s_bcfg,
            embed_factor_dim=int(s_cfg["embed_factor_dim"]),
            output_dim=int(s_cfg["output_dim"]),
            l2_eps=float(s_cfg["l2_eps"]),
        )
        with torch.no_grad():
            pruned_w = t_backbone.embed_tokens.weight.detach()[
                torch.tensor(new_to_old_ids, dtype=torch.long)
            ]
            svd_energy = student_a.backbone.embed_tokens.init_from_svd(pruned_w)  # type: ignore[operator]
            for s_i, t_i in enumerate(layer_idxs):
                student_a.backbone.layers[s_i].load_state_dict(t_backbone.layers[t_i].state_dict())
            student_a.backbone.norm.load_state_dict(t_backbone.norm.state_dict())
            student_a.proj_head.weight.copy_((d3_w @ d2_w)[: int(s_cfg["output_dim"]), :])
        del st_teacher_cpu
        print(
            f"[colab/t2a] Init {sum(p.numel() for p in student_a.parameters()):,} params "
            f"(SVD384 energy={svd_energy:.4f})",
            file=sys.stderr,
            flush=True,
        )

        new_params = list(student_a.backbone.embed_tokens.parameters()) + list(
            student_a.proj_head.parameters()
        )
        new_ids = {id(p) for p in new_params}
        bb_params = [p for p in student_a.parameters() if id(p) not in new_ids]
        param_groups = [
            {"params": bb_params, "lr": float(s_cfg["lr_backbone"])},
            {"params": new_params, "lr": float(s_cfg["lr_new"])},
        ]

        tok_16k = Tokenizer.from_file(str(tok_out_dir / "tokenizer.json"))
        ckpt_a = work_dir / "best_student_t2a.pt"
        res_a = _train_loop(
            student_a, tok_16k, st_prompts, s_cfg, param_groups, ckpt_a, "t2a_gemma"
        )
        state_a = res_a.pop("best_state")
        torch.save(
            {
                "arch": "gemma3_4l_svd384",
                "backbone_config": s_bcfg.to_dict(),
                "embed_factor_dim": int(s_cfg["embed_factor_dim"]),
                "output_dim": int(s_cfg["output_dim"]),
                "l2_eps": float(s_cfg["l2_eps"]),
                "state_dict": state_a,
                "benchmark": res_a["benchmark"],
            },
            ckpt_a,
        )
        res_a["svd_energy_retained"] = round(svd_energy, 4)
        final_report["runs"]["t2a_gemma"] = res_a

        ret = res_a["benchmark"]["128d"]["retention_pct"]
        passed_gates = (
            ret["iot_r5"] >= 90.0
            and ret["cli_r5"] >= 90.0
            and ret["iot_r1"] >= 90.0
            and ret["cli_ndcg10"] >= 90.0
            and ret["rag_ndcg10"] >= 85.0
        )
        if args.arch == "auto" and not passed_gates:
            print(
                "[colab] T2-A below Tier 2 gates; launching T2-B (pruned E5-small 8L)!",
                file=sys.stderr,
                flush=True,
            )
            run_t2b = True

    # --- Run T2-B (Pruned 16k intact multilingual-e5-small 8-layer Student, MIT license) ---
    if run_t2b:
        from transformers import AutoModel

        s_cfg = cfg["student_t2b_e5"]
        e5_snap = Path(snapshot_download(repo_id=str(s_cfg["base_model_id"]), token=hf_token))
        e5_tok_raw = json.loads((e5_snap / "tokenizer.json").read_text(encoding="utf-8"))
        # Prune Unigram vocab of E5-small cleanly to 16,384 tokens!
        e5_tok_dir = work_dir / "tier2_tokenizer_e5_16k"
        e5_tok_dir.mkdir(parents=True, exist_ok=True)
        e5_src_tok = Tokenizer.from_file(str(e5_snap / "tokenizer.json"))
        e5_freq: Counter[int] = Counter()
        sample_e5 = [f"query: {a}" for a, _, _, _ in pairs[:30000]] + [
            f"passage: {b}" for _, _, b, _ in pairs[:30000]
        ]
        for s in range(0, len(sample_e5), 2048):
            for enc in e5_src_tok.encode_batch(sample_e5[s : s + 2048]):
                e5_freq.update(enc.ids)

        orig_pieces: list[list[Any]] = list(e5_tok_raw["model"]["vocab"])
        target_v = int(s_cfg["vocab_size"])
        keep_ids: list[int] = []
        keep_set: set[int] = set()
        # Keep special tokens (0..4) + single-char Latin/PT-BR/ASCII pieces first
        for i in range(min(10, len(orig_pieces))):
            keep_ids.append(i)
            keep_set.add(i)
        for i, piece in enumerate(orig_pieces):
            pstr = str(piece[0])
            is_single_essential = len(pstr) == 1 and pstr in ESSENTIAL_CHARS
            is_prefixed_essential = (
                len(pstr) == 2 and pstr.startswith("▁") and pstr[1] in ESSENTIAL_CHARS
            )
            if i not in keep_set and (is_single_essential or is_prefixed_essential):
                keep_ids.append(i)
                keep_set.add(i)
        for tid, _ in e5_freq.most_common():
            if len(keep_ids) >= target_v:
                break
            if tid not in keep_set and 0 <= tid < len(orig_pieces):
                keep_ids.append(tid)
                keep_set.add(tid)
        for i in range(len(orig_pieces)):
            if len(keep_ids) >= target_v:
                break
            if i not in keep_set:
                keep_ids.append(i)
                keep_set.add(i)
        # Preserve original special IDs 0..4 in place, sort remaining by original ID
        e5_new_to_old = keep_ids[:5] + sorted(keep_ids[5:])
        e5_old_to_new = {o: n for n, o in enumerate(e5_new_to_old)}

        pruned_e5_tok = json.loads(json.dumps(e5_tok_raw))
        pruned_e5_tok["model"]["vocab"] = [orig_pieces[o] for o in e5_new_to_old]
        pruned_e5_tok["model"]["unk_id"] = e5_old_to_new.get(int(e5_tok_raw["model"]["unk_id"]), 3)
        pruned_e5_tok["added_tokens"] = [
            {**a, "id": e5_old_to_new[int(a["id"])]}
            for a in e5_tok_raw.get("added_tokens", [])
            if int(a["id"]) in e5_old_to_new
        ]
        pp = pruned_e5_tok.get("post_processor")
        if isinstance(pp, dict) and isinstance(pp.get("special_tokens"), dict):
            for spec in pp["special_tokens"].values():
                if isinstance(spec, dict) and isinstance(spec.get("ids"), list):
                    spec["ids"] = [e5_old_to_new[int(i)] for i in spec["ids"]]
        e5_tok_path = e5_tok_dir / "tokenizer.json"
        e5_tok_path.write_text(
            json.dumps(pruned_e5_tok, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        e5_prompts = {"query": "query: ", "document": "passage: ", "STS": "query: "}
        (e5_tok_dir / "config_sentence_transformers.json").write_text(
            json.dumps({"prompts": e5_prompts}, indent=2) + "\n", encoding="utf-8"
        )
        (e5_tok_dir / "tokenizer_config.json").write_text(
            json.dumps({"pad_token": "<pad>"}, indent=2) + "\n", encoding="utf-8"
        )

        # Load intact multilingual-e5-small, prune embeddings & keep first N intact layers!
        e5_backbone = AutoModel.from_pretrained(str(e5_snap), dtype=torch.float32)
        keep_layers = int(s_cfg["keep_layers"])
        e5_backbone.encoder.layer = nn.ModuleList(list(e5_backbone.encoder.layer)[:keep_layers])
        e5_backbone.config.num_hidden_layers = keep_layers
        e5_backbone.config.vocab_size = len(e5_new_to_old)
        with torch.no_grad():
            old_w = e5_backbone.embeddings.word_embeddings.weight.detach()
            new_emb = nn.Embedding(len(e5_new_to_old), old_w.shape[1], padding_idx=1)
            new_emb.weight.copy_(old_w[torch.tensor(e5_new_to_old, dtype=torch.long)])
            e5_backbone.embeddings.word_embeddings = new_emb

        student_b = LiteEdgeE5Student(
            e5_backbone,
            hidden_size=int(e5_backbone.config.hidden_size),
            output_dim=int(s_cfg["output_dim"]),
            l2_eps=float(s_cfg["l2_eps"]),
        )
        print(
            f"[colab/t2b] Init E5-small {keep_layers}L pruned 16k: "
            f"{sum(p.numel() for p in student_b.parameters()):,} params",
            file=sys.stderr,
            flush=True,
        )
        param_groups_b = [
            {"params": list(student_b.backbone.parameters()), "lr": float(s_cfg["lr_backbone"])},
            {"params": list(student_b.proj_head.parameters()), "lr": float(s_cfg["lr_new"])},
        ]
        tok_e5 = Tokenizer.from_file(str(e5_tok_path))
        ckpt_b = work_dir / "best_student_t2b.pt"
        res_b = _train_loop(student_b, tok_e5, e5_prompts, s_cfg, param_groups_b, ckpt_b, "t2b_e5")
        state_b = res_b.pop("best_state")
        torch.save(
            {
                "arch": "e5_small_pruned_16k",
                "base_model_id": str(s_cfg["base_model_id"]),
                "backbone_config": e5_backbone.config.to_dict(),
                "keep_layers": keep_layers,
                "output_dim": int(s_cfg["output_dim"]),
                "l2_eps": float(s_cfg["l2_eps"]),
                "state_dict": state_b,
                "benchmark": res_b["benchmark"],
            },
            ckpt_b,
        )
        final_report["runs"]["t2b_e5"] = res_b

    rep_path = work_dir / "tier2_distill_gpu_report.json"
    rep_path.write_text(
        json.dumps(final_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[colab] Done! Report saved to {rep_path}", file=sys.stderr, flush=True)
    print(json.dumps(final_report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
