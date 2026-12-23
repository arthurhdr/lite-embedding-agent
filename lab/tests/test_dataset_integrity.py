"""Dataset schema, bilingual coverage, and SHA256 manifest integrity tests."""

from __future__ import annotations

from pathlib import Path

from lite_lab.config import load_baseline_config
from lite_lab.eval.datasets import load_benchmark_suite


def test_benchmark_suite_sha256_and_coverage() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    cfg = load_baseline_config(repo_root / "configs" / "baseline_gemma.yaml")
    suite = load_benchmark_suite(repo_root, cfg.datasets)

    assert suite.manifest_version == "1.0.0"
    assert len(suite.file_hashes) == 7

    # Exact v1 sample counts (~720 total eval samples across 4 domains)
    assert len(suite.iot_intents.queries) == 200
    assert len(suite.iot_intents.corpus) == 40
    assert len(suite.cli_scripting.queries) == 160
    assert len(suite.cli_scripting.corpus) == 40
    assert len(suite.personal_rag.queries) == 180
    assert len(suite.personal_rag.corpus) == 45
    assert len(suite.sts_sanity.pairs) == 180

    # Ensure bilingual PT-BR + EN + cross-lingual coverage in every retrieval domain
    for ds in (suite.iot_intents, suite.cli_scripting, suite.personal_rag):
        langs = {q.lang for q in ds.queries}
        assert "pt-BR" in langs
        assert "en" in langs
        assert any(q.cross_lingual for q in ds.queries)
        assert all(q.query.strip() for q in ds.queries)
        assert all(doc.text.strip() for doc in ds.corpus)

    # Ensure STS covers all 3 language pairs and full 0..5 score range
    sts_pairs_langs = {p.lang_pair for p in suite.sts_sanity.pairs}
    assert sts_pairs_langs == {"pt-pt", "en-en", "pt-en"}
    scores = [p.score for p in suite.sts_sanity.pairs]
    assert min(scores) <= 0.2
    assert max(scores) >= 4.8
