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


@dataclass(frozen=True)
class MrlConfig:
    dims: tuple[int, ...]
    default_dim: int


@dataclass(frozen=True)
class OnnxExportConfig:
    opset_version: int
    output_dir: str
    model_filename: str
    manifest_filename: str
    attn_implementation: str
    license: str


@dataclass(frozen=True)
class ParityConfig:
    num_probes: int
    fp32_min_mean_cosine: float
    fp32_min_worst_cosine: float
    batch_test_size: int


@dataclass(frozen=True)
class Int8DynamicQuantConfig:
    output_dir: str
    op_types: tuple[str, ...]


@dataclass(frozen=True)
class Int8StaticQuantConfig:
    output_dir: str
    op_types: tuple[str, ...]
    calibration_limit: int


@dataclass(frozen=True)
class Int4NbitsQuantConfig:
    output_dir: str
    bits: int
    block_size: int
    is_symmetric: bool
    op_types: tuple[str, ...]


@dataclass(frozen=True)
class QuantizationConfig:
    calibration_file: str
    calibration_manifest: str
    rerank_top_k: int
    vector_eval_dims: tuple[int, ...]
    int8_dynamic: Int8DynamicQuantConfig
    int8_static: Int8StaticQuantConfig
    int4_nbits: Int4NbitsQuantConfig


@dataclass(frozen=True)
class Tier1OutputConfig:
    artifacts_dir: str
    mrl_report_prefix: str
    onnx_fp32_report_prefix: str
    parity_report_prefix: str
    binary_report_prefix: str


@dataclass(frozen=True)
class Tier1Config:
    experiment_group: str
    tier: int
    baseline: BaselineConfig
    mrl: MrlConfig
    onnx_export: OnnxExportConfig
    parity: ParityConfig
    quantization: QuantizationConfig
    output: Tier1OutputConfig
    repo_root: Path


@dataclass(frozen=True)
class TokenizerPruningConfig:
    source_tokenizer_dir: str
    output_dir: str
    target_vocab_size: int
    preserve_byte_fallback: bool


@dataclass(frozen=True)
class DistillationCorpusConfig:
    output_dir: str
    corpus_file: str
    manifest_file: str
    teacher_cache_file: str
    tatoeba_repo: str
    tatoeba_filename: str
    max_tatoeba_pairs: int
    val_fraction: float
    teacher_dim: int
    teacher_batch_size: int
    teacher_model_dir: str


@dataclass(frozen=True)
class StudentArchConfig:
    vocab_size: int
    embed_factor_dim: int | None
    teacher_layer_indices: tuple[int, ...]
    output_dim: int
    mrl_dims: tuple[int, ...]
    max_seq_length: int
    l2_eps: float


@dataclass(frozen=True)
class DistillationTrainingConfig:
    seed: int
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    warmup_ratio: float
    cosine_loss_weight: float
    relational_loss_weight: float
    mrl_64_loss_weight: float
    num_threads: int
    checkpoint_dir: str


@dataclass(frozen=True)
class Tier2ExportConfig:
    fp32_dir: str
    int8_dir: str
    opset_version: int
    license: str


@dataclass(frozen=True)
class Tier2Config:
    experiment_id: str
    tier: int
    description: str
    baseline: BaselineConfig
    tier1: Tier1Config
    tokenizer_pruning: TokenizerPruningConfig
    distillation_corpus: DistillationCorpusConfig
    student: StudentArchConfig
    training: DistillationTrainingConfig
    export: Tier2ExportConfig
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


def load_tier1_config(config_path: str | Path) -> Tier1Config:
    """Parse and validate a Tier 1 compression YAML configuration file."""
    path = Path(config_path).resolve()
    raw_obj: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw_obj, dict):
        raise ValueError(f"Tier 1 config file must be a YAML mapping: {path}")

    repo_root = resolve_repo_root(path)
    baseline_cfg_path = repo_root / str(raw_obj["baseline_config"])
    baseline = load_baseline_config(baseline_cfg_path)

    mrl_raw = _require_dict(raw_obj, "mrl")
    onnx_raw = _require_dict(raw_obj, "onnx_export")
    parity_raw = _require_dict(raw_obj, "parity")
    quant_raw = _require_dict(raw_obj, "quantization")
    output_raw = _require_dict(raw_obj, "output")

    dims_raw = mrl_raw.get("dims")
    if not isinstance(dims_raw, list) or not dims_raw:
        raise ValueError("mrl.dims must be a non-empty list of integers.")

    return Tier1Config(
        experiment_group=str(raw_obj["experiment_group"]),
        tier=int(raw_obj["tier"]),
        baseline=baseline,
        mrl=MrlConfig(
            dims=tuple(int(d) for d in dims_raw),
            default_dim=int(mrl_raw["default_dim"]),
        ),
        onnx_export=OnnxExportConfig(
            opset_version=int(onnx_raw["opset_version"]),
            output_dir=str(onnx_raw["output_dir"]),
            model_filename=str(onnx_raw["model_filename"]),
            manifest_filename=str(onnx_raw["manifest_filename"]),
            attn_implementation=str(onnx_raw["attn_implementation"]),
            license=str(onnx_raw["license"]),
        ),
        parity=ParityConfig(
            num_probes=int(parity_raw["num_probes"]),
            fp32_min_mean_cosine=float(parity_raw["fp32_min_mean_cosine"]),
            fp32_min_worst_cosine=float(parity_raw["fp32_min_worst_cosine"]),
            batch_test_size=int(parity_raw["batch_test_size"]),
        ),
        quantization=QuantizationConfig(
            calibration_file=str(quant_raw["calibration_file"]),
            calibration_manifest=str(quant_raw["calibration_manifest"]),
            rerank_top_k=int(quant_raw["rerank_top_k"]),
            vector_eval_dims=tuple(int(d) for d in quant_raw["vector_eval_dims"]),
            int8_dynamic=Int8DynamicQuantConfig(
                output_dir=str(_require_dict(quant_raw, "int8_dynamic")["output_dir"]),
                op_types=tuple(
                    str(x) for x in _require_dict(quant_raw, "int8_dynamic")["op_types"]
                ),
            ),
            int8_static=Int8StaticQuantConfig(
                output_dir=str(_require_dict(quant_raw, "int8_static")["output_dir"]),
                op_types=tuple(str(x) for x in _require_dict(quant_raw, "int8_static")["op_types"]),
                calibration_limit=int(_require_dict(quant_raw, "int8_static")["calibration_limit"]),
            ),
            int4_nbits=Int4NbitsQuantConfig(
                output_dir=str(_require_dict(quant_raw, "int4_nbits")["output_dir"]),
                bits=int(_require_dict(quant_raw, "int4_nbits")["bits"]),
                block_size=int(_require_dict(quant_raw, "int4_nbits")["block_size"]),
                is_symmetric=bool(_require_dict(quant_raw, "int4_nbits")["is_symmetric"]),
                op_types=tuple(str(x) for x in _require_dict(quant_raw, "int4_nbits")["op_types"]),
            ),
        ),
        output=Tier1OutputConfig(
            artifacts_dir=str(output_raw["artifacts_dir"]),
            mrl_report_prefix=str(output_raw["mrl_report_prefix"]),
            onnx_fp32_report_prefix=str(output_raw["onnx_fp32_report_prefix"]),
            parity_report_prefix=str(output_raw["parity_report_prefix"]),
            binary_report_prefix=str(output_raw["binary_report_prefix"]),
        ),
        repo_root=repo_root,
    )


def load_tier2_config(config_path: str | Path) -> Tier2Config:
    """Parse and validate a Tier 2 pruning + distillation YAML configuration file."""
    path = Path(config_path).resolve()
    raw_obj: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw_obj, dict):
        raise ValueError(f"Tier 2 config file must be a YAML mapping: {path}")

    repo_root = resolve_repo_root(path)
    baseline = load_baseline_config(repo_root / str(raw_obj["baseline_config"]))
    tier1 = load_tier1_config(repo_root / str(raw_obj["tier1_config"]))

    tp_raw = _require_dict(raw_obj, "tokenizer_pruning")
    dc_raw = _require_dict(raw_obj, "distillation_corpus")
    st_raw = _require_dict(raw_obj, "student")
    tr_raw = _require_dict(raw_obj, "training")
    ex_raw = _require_dict(raw_obj, "export")

    factor_dim_val = st_raw.get("embed_factor_dim")
    embed_factor_dim = int(factor_dim_val) if factor_dim_val is not None else None

    return Tier2Config(
        experiment_id=str(raw_obj["experiment_id"]),
        tier=int(raw_obj["tier"]),
        description=str(raw_obj["description"]),
        baseline=baseline,
        tier1=tier1,
        tokenizer_pruning=TokenizerPruningConfig(
            source_tokenizer_dir=str(tp_raw["source_tokenizer_dir"]),
            output_dir=str(tp_raw["output_dir"]),
            target_vocab_size=int(tp_raw["target_vocab_size"]),
            preserve_byte_fallback=bool(tp_raw["preserve_byte_fallback"]),
        ),
        distillation_corpus=DistillationCorpusConfig(
            output_dir=str(dc_raw["output_dir"]),
            corpus_file=str(dc_raw["corpus_file"]),
            manifest_file=str(dc_raw["manifest_file"]),
            teacher_cache_file=str(dc_raw["teacher_cache_file"]),
            tatoeba_repo=str(dc_raw["tatoeba_repo"]),
            tatoeba_filename=str(dc_raw["tatoeba_filename"]),
            max_tatoeba_pairs=int(dc_raw["max_tatoeba_pairs"]),
            val_fraction=float(dc_raw["val_fraction"]),
            teacher_dim=int(dc_raw["teacher_dim"]),
            teacher_batch_size=int(dc_raw["teacher_batch_size"]),
            teacher_model_dir=str(dc_raw["teacher_model_dir"]),
        ),
        student=StudentArchConfig(
            vocab_size=int(st_raw["vocab_size"]),
            embed_factor_dim=embed_factor_dim,
            teacher_layer_indices=tuple(int(i) for i in st_raw["teacher_layer_indices"]),
            output_dim=int(st_raw["output_dim"]),
            mrl_dims=tuple(int(d) for d in st_raw["mrl_dims"]),
            max_seq_length=int(st_raw["max_seq_length"]),
            l2_eps=float(st_raw["l2_eps"]),
        ),
        training=DistillationTrainingConfig(
            seed=int(tr_raw["seed"]),
            epochs=int(tr_raw["epochs"]),
            batch_size=int(tr_raw["batch_size"]),
            learning_rate=float(tr_raw["learning_rate"]),
            weight_decay=float(tr_raw["weight_decay"]),
            warmup_ratio=float(tr_raw["warmup_ratio"]),
            cosine_loss_weight=float(tr_raw["cosine_loss_weight"]),
            relational_loss_weight=float(tr_raw["relational_loss_weight"]),
            mrl_64_loss_weight=float(tr_raw["mrl_64_loss_weight"]),
            num_threads=int(tr_raw["num_threads"]),
            checkpoint_dir=str(tr_raw["checkpoint_dir"]),
        ),
        export=Tier2ExportConfig(
            fp32_dir=str(ex_raw["fp32_dir"]),
            int8_dir=str(ex_raw["int8_dir"]),
            opset_version=int(ex_raw["opset_version"]),
            license=str(ex_raw["license"]),
        ),
        repo_root=repo_root,
    )
