"""Dataset loading and SHA256 integrity verification for data/benchmarks/."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lite_lab.config import DatasetsConfig


@dataclass(frozen=True)
class CorpusDocument:
    doc_id: str
    lang: str
    category: str
    text: str


@dataclass(frozen=True)
class RetrievalQuery:
    query_id: str
    lang: str
    query: str
    relevant_ids: tuple[str, ...]
    cross_lingual: bool


@dataclass(frozen=True)
class RetrievalDataset:
    name: str
    corpus: tuple[CorpusDocument, ...]
    queries: tuple[RetrievalQuery, ...]


@dataclass(frozen=True)
class StsPair:
    pair_id: str
    lang_pair: str
    text_a: str
    text_b: str
    score: float


@dataclass(frozen=True)
class StsDataset:
    name: str
    pairs: tuple[StsPair, ...]


@dataclass(frozen=True)
class BenchmarkSuite:
    manifest_version: str
    file_hashes: dict[str, str]
    iot_intents: RetrievalDataset
    cli_scripting: RetrievalDataset
    personal_rag: RetrievalDataset
    sts_sanity: StsDataset


def sha256_file(path: Path) -> str:
    """Compute SHA256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_manifest_integrity(root_dir: Path, manifest_path: Path) -> tuple[str, dict[str, str]]:
    """Verify every dataset file listed in manifest.json matches its recorded SHA256."""
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    version = str(manifest["version"])
    files_section: dict[str, dict[str, Any]] = manifest["files"]

    verified_hashes: dict[str, str] = {}
    for key, meta in files_section.items():
        file_path = root_dir / str(meta["file"])
        if not file_path.is_file():
            raise FileNotFoundError(f"Benchmark dataset file missing: {file_path}")
        actual_hash = sha256_file(file_path)
        expected_hash = str(meta["sha256"])
        if actual_hash != expected_hash:
            raise ValueError(
                f"SHA256 mismatch for {file_path.name}: expected {expected_hash}, got {actual_hash}"
            )
        verified_hashes[key] = actual_hash
    return version, verified_hashes


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            obj: Any = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"Invalid JSON object in {path}:{line_no}")
            rows.append(obj)
    return rows


def load_retrieval_dataset(name: str, corpus_path: Path, queries_path: Path) -> RetrievalDataset:
    """Load and cross-validate a retrieval dataset (corpus + queries)."""
    corpus_rows = _read_jsonl(corpus_path)
    query_rows = _read_jsonl(queries_path)

    corpus = tuple(
        CorpusDocument(
            doc_id=str(row["id"]),
            lang=str(row["lang"]),
            category=str(row.get("category", "")),
            text=str(row["text"]),
        )
        for row in corpus_rows
    )
    valid_doc_ids = {doc.doc_id for doc in corpus}
    if len(valid_doc_ids) != len(corpus):
        raise ValueError(f"Duplicate document IDs detected in {corpus_path}")

    queries_list: list[RetrievalQuery] = []
    for row in query_rows:
        rel_ids = tuple(str(doc_id) for doc_id in row["relevant_ids"])
        missing = [doc_id for doc_id in rel_ids if doc_id not in valid_doc_ids]
        if missing:
            raise ValueError(
                f"Query {row['id']} in {queries_path} references unknown corpus IDs: {missing}"
            )
        queries_list.append(
            RetrievalQuery(
                query_id=str(row["id"]),
                lang=str(row["lang"]),
                query=str(row["query"]),
                relevant_ids=rel_ids,
                cross_lingual=bool(row.get("cross_lingual", False)),
            )
        )

    return RetrievalDataset(name=name, corpus=corpus, queries=tuple(queries_list))


def load_sts_dataset(name: str, pairs_path: Path) -> StsDataset:
    """Load graded Semantic Textual Similarity pairs (0.0 to 5.0)."""
    rows = _read_jsonl(pairs_path)
    pairs = tuple(
        StsPair(
            pair_id=str(row["id"]),
            lang_pair=str(row["lang_pair"]),
            text_a=str(row["text_a"]),
            text_b=str(row["text_b"]),
            score=float(row["score"]),
        )
        for row in rows
    )
    return StsDataset(name=name, pairs=pairs)


def load_benchmark_suite(repo_root: Path, cfg: DatasetsConfig) -> BenchmarkSuite:
    """Verify integrity manifest and load all 4 benchmark domains."""
    root_dir = repo_root / cfg.root_dir
    manifest_path = repo_root / cfg.manifest_file
    version, file_hashes = verify_manifest_integrity(root_dir, manifest_path)

    return BenchmarkSuite(
        manifest_version=version,
        file_hashes=file_hashes,
        iot_intents=load_retrieval_dataset(
            "iot_intents",
            root_dir / cfg.iot_intents.corpus,
            root_dir / cfg.iot_intents.queries,
        ),
        cli_scripting=load_retrieval_dataset(
            "cli_scripting",
            root_dir / cfg.cli_scripting.corpus,
            root_dir / cfg.cli_scripting.queries,
        ),
        personal_rag=load_retrieval_dataset(
            "personal_rag",
            root_dir / cfg.personal_rag.corpus,
            root_dir / cfg.personal_rag.queries,
        ),
        sts_sanity=load_sts_dataset("sts_sanity", root_dir / cfg.sts_sanity.pairs),
    )
