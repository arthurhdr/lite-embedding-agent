"""Typed configuration loader for reproducible lite-lab experiments."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


@dataclass(frozen=True)
class ModelPromptsConfig:
    query: str
    document: str
    sts: str


@dataclass(frozen=True)
class ModelConfig:
    model_id: str
    dtype: str
    device: str
    max_seq_length: int
    normalize_embeddings: bool
    l2_eps: float
    prompts: ModelPromptsConfig


@dataclass(frozen=True)
class RuntimeConfig:
    profile_id: str
    threads_single: int
    threads_multi: int
    warmup_runs: int
    latency_sample_count: int
    batch_size_interactive: int
    batch_size_index: int
    cold_start_runs: int


@dataclass(frozen=True)
class RetrievalDatasetConfig:
    queries: str
    corpus: str


@dataclass(frozen=True)
class StsDatasetConfig:
    pairs: str


@dataclass(frozen=True)
class DatasetsConfig:
    root_dir: str
    manifest_file: str
    iot_intents: RetrievalDatasetConfig
    cli_scripting: RetrievalDatasetConfig
    personal_rag: RetrievalDatasetConfig
    sts_sanity: StsDatasetConfig


@dataclass(frozen=True)
class OutputConfig:
    artifacts_dir: str
    report_prefix: str


@dataclass(frozen=True)
class BaselineConfig:
    experiment_id: str
    tier: str
    description: str
    seed: int
    model: ModelConfig
    runtime: RuntimeConfig
    datasets: DatasetsConfig
    output: OutputConfig
    repo_root: Path


def resolve_repo_root(config_path: Path) -> Path:
    """Walk up from a config file to locate the repository root."""
    candidate = config_path.resolve().parent
    for parent in (candidate, *candidate.parents):
        if (parent / "ARCHITECTURE.md").is_file() and (parent / "ROADMAP.md").is_file():
            return parent
    return Path.cwd().resolve()


def load_hf_token(repo_root: Path) -> str | None:
    """Load HF_TOKEN from environment or repository .env file without logging secrets."""
    env_file = repo_root / ".env"
    if env_file.is_file():
        load_dotenv(dotenv_path=env_file, override=False)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return token.strip() if token else None


def _require_dict(mapping: dict[str, Any], key: str) -> dict[str, Any]:
    value = mapping.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"Expected mapping for config section '{key}'")
    return value


def load_baseline_config(config_path: str | Path) -> BaselineConfig:
    """Parse and validate a baseline YAML configuration file."""
    path = Path(config_path).resolve()
    raw_obj: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw_obj, dict):
        raise ValueError(f"Config file must be a YAML mapping: {path}")

    model_raw = _require_dict(raw_obj, "model")
    prompts_raw = _require_dict(model_raw, "prompts")
    runtime_raw = _require_dict(raw_obj, "runtime")
    datasets_raw = _require_dict(raw_obj, "datasets")
    iot_raw = _require_dict(datasets_raw, "iot_intents")
    cli_raw = _require_dict(datasets_raw, "cli_scripting")
    rag_raw = _require_dict(datasets_raw, "personal_rag")
    sts_raw = _require_dict(datasets_raw, "sts_sanity")
    output_raw = _require_dict(raw_obj, "output")

    repo_root = resolve_repo_root(path)

    return BaselineConfig(
        experiment_id=str(raw_obj["experiment_id"]),
        tier=str(raw_obj["tier"]),
        description=str(raw_obj["description"]),
        seed=int(raw_obj["seed"]),
        model=ModelConfig(
            model_id=str(model_raw["model_id"]),
            dtype=str(model_raw["dtype"]),
            device=str(model_raw["device"]),
            max_seq_length=int(model_raw["max_seq_length"]),
            normalize_embeddings=bool(model_raw["normalize_embeddings"]),
            l2_eps=float(model_raw["l2_eps"]),
            prompts=ModelPromptsConfig(
                query=str(prompts_raw["query"]),
                document=str(prompts_raw["document"]),
                sts=str(prompts_raw["sts"]),
            ),
        ),
        runtime=RuntimeConfig(
            profile_id=str(runtime_raw["profile_id"]),
            threads_single=int(runtime_raw["threads_single"]),
            threads_multi=int(runtime_raw["threads_multi"]),
            warmup_runs=int(runtime_raw["warmup_runs"]),
            latency_sample_count=int(runtime_raw["latency_sample_count"]),
            batch_size_interactive=int(runtime_raw["batch_size_interactive"]),
            batch_size_index=int(runtime_raw["batch_size_index"]),
            cold_start_runs=int(runtime_raw["cold_start_runs"]),
        ),
        datasets=DatasetsConfig(
            root_dir=str(datasets_raw["root_dir"]),
            manifest_file=str(datasets_raw["manifest_file"]),
            iot_intents=RetrievalDatasetConfig(
                queries=str(iot_raw["queries"]),
                corpus=str(iot_raw["corpus"]),
            ),
            cli_scripting=RetrievalDatasetConfig(
                queries=str(cli_raw["queries"]),
                corpus=str(cli_raw["corpus"]),
            ),
            personal_rag=RetrievalDatasetConfig(
                queries=str(rag_raw["queries"]),
                corpus=str(rag_raw["corpus"]),
            ),
            sts_sanity=StsDatasetConfig(pairs=str(sts_raw["pairs"])),
        ),
        output=OutputConfig(
            artifacts_dir=str(output_raw["artifacts_dir"]),
            report_prefix=str(output_raw["report_prefix"]),
        ),
        repo_root=repo_root,
    )
