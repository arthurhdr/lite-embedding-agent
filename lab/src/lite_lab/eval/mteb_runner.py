#!/usr/bin/env python3
"""Official MTEB v2 public benchmark runner for `lite-embedding-agent` and market baselines.

Supports:
  - `onnx`: Production `OnnxEmbeddingBackend` (Tiers 1 & 2, exact INT4 / INT8 artifacts)
  - `gguf_llama_cpp`: Production `GgufEmbeddingBackend` via `llama-server --embedding`
  - `mcu`: Exact integer-only `IntegerMcuSimulator` (Tier 3 ESP32 C11 bit-exact model)
  - `sentence_transformers`: Standard HF SentenceTransformers baselines with official prompts
  - `model2vec`: Static Model2Vec baselines (`minishlab/potion-multilingual-128M`)

When multiple requested models share the same `(backend, model_path)` across Matryoshka
dimensions (`onnx` or `gguf_llama_cpp`), `run_benchmark` automatically evaluates them in a
single encoding pass per task (exact `target_dim` slicing + L2 re-normalization).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

warnings.filterwarnings("ignore", category=UserWarning, module="mteb")


def _extract_texts_from_dataloader(inputs: Any) -> list[str]:
    """Extract raw text strings from an MTEB v2 DataLoader of BatchedInput dicts."""
    texts: list[str] = []
    for batch in inputs:
        if isinstance(batch, dict):
            if "text" in batch:
                raw = batch["text"]
                if isinstance(raw, list):
                    texts.extend(str(t) for t in raw)
                else:
                    texts.append(str(raw))
            elif "title" in batch and "body" in batch:
                titles = batch["title"]
                bodies = batch["body"]
                texts.extend(f"{ti} {bo}".strip() for ti, bo in zip(titles, bodies, strict=True))
        elif isinstance(batch, (list, tuple)):
            texts.extend(str(t) for t in batch)
        else:
            texts.append(str(batch))
    return texts


def _make_model_meta(name: str, embed_dim: int, max_tokens: int = 256) -> Any:
    from mteb.models.model_meta import ModelMeta, ScoringFunction

    return ModelMeta(
        loader=None,
        name=name,
        revision="v0.2.0",
        release_date="2026-12-25",
        languages=["por-Latn", "eng-Latn"],
        n_parameters=None,
        memory_usage_mb=None,
        max_tokens=max_tokens,
        embed_dim=embed_dim,
        license="apache-2.0",
        open_weights=True,
        public_training_code=None,
        public_training_data=None,
        framework=["ONNX"],
        similarity_fn_name=ScoringFunction.COSINE,
        use_instructions=True,
        training_datasets=None,
        modalities=["text"],
    )


def _prompt_key_from_type(prompt_type: Any) -> str:
    if prompt_type is None:
        return "default"
    val = str(getattr(prompt_type, "value", prompt_type)).lower()
    if "query" in val:
        return "query"
    if "document" in val or "passage" in val:
        return "document"
    return "default"


def _build_mteb_encoder(
    model_cfg: dict[str, Any],
    repo_root: Path,
    *,
    device: str,
    hf_token: str | None,
) -> Any:
    from mteb.models.abs_encoder import AbsEncoder

    backend_type = str(model_cfg["backend"])
    slug = str(model_cfg["slug"])
    batch_size = int(model_cfg.get("batch_size", 64))

    if backend_type == "onnx":
        from lite_lab.eval.onnx_backend import OnnxEmbeddingBackend

        model_dir = (repo_root / str(model_cfg["model_path"])).resolve()
        target_dim = int(model_cfg.get("target_dim", 0)) or None
        ort_be = OnnxEmbeddingBackend(model_dir, num_threads=0)
        eff_dim = target_dim if target_dim is not None else ort_be.embedding_dim

        class _OnnxMtebEncoder(AbsEncoder):
            def __init__(self) -> None:
                self.mteb_model_meta = _make_model_meta(f"arthurhdr/{slug}", eff_dim, 256)

            def encode(
                self,
                inputs: Any,
                *,
                task_metadata: Any,
                hf_split: str,
                hf_subset: str,
                prompt_type: Any = None,
                **kwargs: Any,
            ) -> NDArray[np.float32]:
                texts = _extract_texts_from_dataloader(inputs)
                if not texts:
                    return np.empty((0, eff_dim), dtype=np.float32)
                pk = _prompt_key_from_type(prompt_type)
                prompt_name = (
                    "query" if pk == "query" else ("document" if pk == "document" else "STS")
                )
                order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
                sorted_texts = [texts[i] for i in order]
                encoded = ort_be.encode(
                    sorted_texts,
                    prompt_name=prompt_name,
                    batch_size=batch_size,
                    target_dim=target_dim,
                )
                restored = np.empty_like(encoded)
                for pos, orig_idx in enumerate(order):
                    restored[orig_idx] = encoded[pos]
                return restored

        return _OnnxMtebEncoder()

    if backend_type == "gguf_llama_cpp":
        from lite_lab.eval.gguf_backend import GgufEmbeddingBackend

        gguf_path = (repo_root / str(model_cfg["model_path"])).resolve()
        tok_rel = model_cfg.get("tokenizer_path")
        tok_path = (repo_root / str(tok_rel)).resolve() if tok_rel else None
        target_dim = int(model_cfg.get("target_dim", 0)) or None
        gguf_be = GgufEmbeddingBackend(
            gguf_path,
            tokenizer_path=tok_path,
            max_seq_length=int(model_cfg.get("max_seq_length", 256)),
        )
        eff_dim = target_dim if target_dim is not None else gguf_be.embedding_dim

        class _GgufMtebEncoder(AbsEncoder):
            def __init__(self) -> None:
                self.mteb_model_meta = _make_model_meta(f"arthurhdr/{slug}", eff_dim, 256)

            def encode(
                self,
                inputs: Any,
                *,
                task_metadata: Any,
                hf_split: str,
                hf_subset: str,
                prompt_type: Any = None,
                **kwargs: Any,
            ) -> NDArray[np.float32]:
                texts = _extract_texts_from_dataloader(inputs)
                if not texts:
                    return np.empty((0, eff_dim), dtype=np.float32)
                pk = _prompt_key_from_type(prompt_type)
                prompt_name = (
                    "query" if pk == "query" else ("document" if pk == "document" else "STS")
                )
                return gguf_be.encode(
                    texts,
                    prompt_name=prompt_name,
                    batch_size=batch_size,
                    target_dim=target_dim,
                )

            def close(self) -> None:
                gguf_be.close()

        return _GgufMtebEncoder()

    if backend_type == "mcu":
        from lite_lab.mcu.model import IntegerMcuSimulator, unpack_weights_from_binary

        bin_path = (repo_root / str(model_cfg["model_path"])).resolve()
        weights = unpack_weights_from_binary(bin_path.read_bytes())
        sim = IntegerMcuSimulator(weights)

        class _McuMtebEncoder(AbsEncoder):
            def __init__(self) -> None:
                self.mteb_model_meta = _make_model_meta(
                    f"arthurhdr/{slug}", weights.embedding_dim, 512
                )

            def encode(
                self,
                inputs: Any,
                *,
                task_metadata: Any,
                hf_split: str,
                hf_subset: str,
                prompt_type: Any = None,
                **kwargs: Any,
            ) -> NDArray[np.float32]:
                texts = _extract_texts_from_dataloader(inputs)
                return sim.encode_batch_f32_from_i8(texts)

        return _McuMtebEncoder()

    if backend_type == "model2vec":
        from model2vec import StaticModel

        model_id = str(model_cfg["model_id"])
        static_m: Any = StaticModel.from_pretrained(model_id, token=hf_token)
        dim = int(static_m.dim)

        class _Model2VecMtebEncoder(AbsEncoder):
            def __init__(self) -> None:
                self.mteb_model_meta = _make_model_meta(model_id, dim, 512)

            def encode(
                self,
                inputs: Any,
                *,
                task_metadata: Any,
                hf_split: str,
                hf_subset: str,
                prompt_type: Any = None,
                **kwargs: Any,
            ) -> NDArray[np.float32]:
                texts = _extract_texts_from_dataloader(inputs)
                vecs = np.asarray(static_m.encode(texts), dtype=np.float32)
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                normed: NDArray[np.float32] = (vecs / np.maximum(norms, 1e-12)).astype(np.float32)
                return normed

        return _Model2VecMtebEncoder()

    if backend_type == "sentence_transformers":
        import torch
        from sentence_transformers import SentenceTransformer

        model_id = str(model_cfg["model_id"])
        prompts_map: dict[str, str] = dict(model_cfg.get("prompts", {}) or {})
        max_seq_len = int(model_cfg.get("max_seq_length", 256))

        # Safety: Gemma 3 overflows in FP16 on Turing (T4, cap < 8.0); use BF16 on cap>=8 else FP32!
        model_kwargs: dict[str, Any] = {}
        if device.startswith("cuda") and torch.cuda.is_available():
            major = torch.cuda.get_device_capability(0)[0]
            if major >= 8:
                model_kwargs["dtype"] = torch.bfloat16
            elif "gemma" in model_id.lower():
                model_kwargs["dtype"] = torch.float32
            else:
                model_kwargs["dtype"] = torch.float16

        st_model: Any = SentenceTransformer(
            model_id,
            device=device,
            token=hf_token,
            model_kwargs=model_kwargs if model_kwargs else None,
        )
        with contextlib.suppress(AttributeError):
            st_model.max_seq_length = max_seq_len
        st_model.eval()
        dim = int(st_model.get_sentence_embedding_dimension() or 384)

        class _StMtebEncoder(AbsEncoder):
            def __init__(self) -> None:
                self.mteb_model_meta = _make_model_meta(model_id, dim, max_seq_len)

            def encode(
                self,
                inputs: Any,
                *,
                task_metadata: Any,
                hf_split: str,
                hf_subset: str,
                prompt_type: Any = None,
                **kwargs: Any,
            ) -> NDArray[np.float32]:
                texts = _extract_texts_from_dataloader(inputs)
                pk = _prompt_key_from_type(prompt_type)
                prefix = prompts_map.get(pk, prompts_map.get("default", ""))
                prefixed = [f"{prefix}{t}" for t in texts] if prefix else texts
                with torch.inference_mode():
                    emb = st_model.encode(
                        prefixed,
                        batch_size=batch_size,
                        show_progress_bar=False,
                        convert_to_numpy=True,
                        normalize_embeddings=True,
                    )
                return np.asarray(emb, dtype=np.float32)

        return _StMtebEncoder()

    raise ValueError(f"Unsupported backend type: {backend_type!r}")


def _resolve_tasks(
    cfg: dict[str, Any],
    *,
    task_filter: list[str] | None = None,
    only_tasks: list[str] | None = None,
) -> list[tuple[dict[str, Any], Any]]:
    import mteb

    resolved: list[tuple[dict[str, Any], Any]] = []
    for t_spec in cfg["tasks"]:
        name = str(t_spec["name"])
        if task_filter is not None and name not in task_filter:
            continue
        if only_tasks is not None and name not in only_tasks:
            continue
        langs = t_spec.get("languages")
        tasks = mteb.get_tasks(tasks=[name], languages=langs)
        if not tasks:
            print(
                f"[mteb_runner] WARNING: task {name} (langs={langs}) returned empty!",
                file=sys.stderr,
                flush=True,
            )
            continue
        resolved.append((t_spec, tasks[0]))
    return resolved


def _extract_scores_from_result(task_res: Any) -> dict[str, Any]:
    """Extract clean main_score per split & subset from MTEB v2 TaskResult."""
    out: dict[str, Any] = {
        "task_name": str(task_res.task_name),
        "main_score_metric": str(getattr(task_res, "main_score", "main_score")),
        "subsets": {},
    }
    scores_dict: dict[str, list[dict[str, Any]]] = dict(task_res.scores)
    # Prefer 'test' split, fallback to 'validation'/'dev'
    split_name = (
        "test"
        if "test" in scores_dict
        else ("validation" if "validation" in scores_dict else next(iter(scores_dict.keys())))
    )
    out["split"] = split_name
    subset_scores: list[float] = []
    for entry in scores_dict[split_name]:
        sub = str(entry.get("hf_subset", "default"))
        val = float(entry["main_score"])
        out["subsets"][sub] = round(val * 100.0, 2)
        subset_scores.append(val * 100.0)
    out["mean_score_x100"] = round(float(np.mean(subset_scores)), 2) if subset_scores else 0.0
    return out


def run_benchmark(
    config_path: Path,
    *,
    location_filter: str | None = None,
    only_models: list[str] | None = None,
    only_tasks: list[str] | None = None,
    out_dir_override: Path | None = None,
    device: str = "cpu",
    skip_existing: bool = False,
) -> list[Path]:
    import mteb

    cfg: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    repo_root = config_path.resolve().parents[1]
    out_dir = (
        out_dir_override.resolve()
        if out_dir_override is not None
        else (repo_root / str(cfg["output_dir"]))
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token and (repo_root / ".env").is_file():
        for line in (repo_root / ".env").read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("HF_TOKEN="):
                hf_token = line.split("=", 1)[1].strip().strip('"').strip("'")
                break
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    selected: list[dict[str, Any]] = []
    written: list[Path] = []
    for m_cfg in cfg["models"]:
        slug = str(m_cfg["slug"])
        loc = str(m_cfg.get("exec_location", "local_cpu"))
        if location_filter is not None and loc != location_filter:
            continue
        if only_models is not None and slug not in only_models:
            continue
        result_file = out_dir / f"{slug}.json"
        if skip_existing and result_file.is_file():
            print(f"[mteb_runner] Skipping existing {result_file}", file=sys.stderr, flush=True)
            written.append(result_file)
            continue
        selected.append(m_cfg)

    # Group multi-dim MRL runs sharing the same `(backend, model_path)` for single-pass encoding
    groups: list[list[dict[str, Any]]] = []
    group_map: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for m_cfg in selected:
        btype = str(m_cfg["backend"])
        mpath = str(m_cfg.get("model_path", ""))
        tf_key = json.dumps(m_cfg.get("task_filter"))
        if btype in ("onnx", "gguf_llama_cpp") and mpath:
            gkey = (btype, mpath, tf_key)
            if gkey not in group_map:
                group_map[gkey] = []
                groups.append(group_map[gkey])
            group_map[gkey].append(m_cfg)
        else:
            groups.append([m_cfg])

    for group in groups:
        if len(group) > 1 and str(group[0]["backend"]) in ("onnx", "gguf_llama_cpp"):
            written.extend(
                _run_single_pass_mrl_group(
                    group,
                    cfg=cfg,
                    repo_root=repo_root,
                    out_dir=out_dir,
                    device=device,
                    only_tasks=only_tasks,
                )
            )
            continue

        m_cfg = group[0]
        slug = str(m_cfg["slug"])
        result_file = out_dir / f"{slug}.json"

        t0 = time.perf_counter()
        print(
            f"[mteb_runner] === Evaluating {slug} ({m_cfg['display_name']}) on {device} ===",
            file=sys.stderr,
            flush=True,
        )
        encoder = _build_mteb_encoder(m_cfg, repo_root, device=device, hf_token=hf_token)
        try:
            task_filter = m_cfg.get("task_filter")
            resolved_tasks = _resolve_tasks(cfg, task_filter=task_filter, only_tasks=only_tasks)

            model_results: dict[str, Any] = {
                "slug": slug,
                "display_name": str(m_cfg["display_name"]),
                "backend": str(m_cfg["backend"]),
                "license": str(m_cfg.get("license", "")),
                "device": device,
                "timestamp_utc": datetime.now(tz=UTC).isoformat(),
                "tasks": {},
            }

            for t_spec, task_obj in resolved_tasks:
                langs = t_spec.get("languages")
                t_key = f"{t_spec['name']}_{'_'.join(langs)}" if langs else str(t_spec["name"])
                ts0 = time.perf_counter()
                print(f"[mteb_runner]   Running {t_key}...", file=sys.stderr, flush=True)
                res: Any = None
                for attempt in range(1, 4):
                    try:
                        res = mteb.evaluate(
                            encoder,
                            task_obj,
                            cache=None,
                            show_progress_bar=False,
                            raise_error=True,
                        )
                        break
                    except Exception as exc:
                        if attempt == 3:
                            raise
                        wait_s = attempt * 3
                        print(
                            f"[mteb_runner]   Transient error on {t_key} (attempt {attempt}/3): "
                            f"{type(exc).__name__}: {exc}. Retrying in {wait_s}s...",
                            file=sys.stderr,
                            flush=True,
                        )
                        time.sleep(wait_s)
                parsed = _extract_scores_from_result(res.task_results[0])
                parsed["group"] = str(t_spec["group"])
                parsed["eval_sec"] = round(time.perf_counter() - ts0, 2)
                model_results["tasks"][t_key] = parsed
                print(
                    f"[mteb_runner]   -> {t_key}: {parsed['mean_score_x100']:.2f} "
                    f"({parsed['subsets']}) [{parsed['eval_sec']:.1f}s]",
                    file=sys.stderr,
                    flush=True,
                )

            model_results["total_eval_sec"] = round(time.perf_counter() - t0, 1)
            result_file.write_text(
                json.dumps(model_results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            print(
                f"[mteb_runner] Saved {result_file} (total {model_results['total_eval_sec']}s)",
                file=sys.stderr,
                flush=True,
            )
            written.append(result_file)
        finally:
            close_fn = getattr(encoder, "close", None)
            if callable(close_fn):
                close_fn()
            del encoder
            try:
                import gc

                import torch

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    return written


def _run_single_pass_mrl_group(
    group: list[dict[str, Any]],
    *,
    cfg: dict[str, Any],
    repo_root: Path,
    out_dir: Path,
    device: str,
    only_tasks: list[str] | None,
) -> list[Path]:
    """Encode each task once at native dim and evaluate all requested MRL slices bit-exactly."""
    import mteb
    from mteb.models.abs_encoder import AbsEncoder

    first = group[0]
    btype = str(first["backend"])
    batch_size = int(first.get("batch_size", 64 if btype == "onnx" else 12))
    task_filter = first.get("task_filter")
    resolved_tasks = _resolve_tasks(cfg, task_filter=task_filter, only_tasks=only_tasks)

    backend: Any
    if btype == "onnx":
        from lite_lab.eval.onnx_backend import OnnxEmbeddingBackend

        backend = OnnxEmbeddingBackend(
            (repo_root / str(first["model_path"])).resolve(), num_threads=0
        )
    else:
        from lite_lab.eval.gguf_backend import GgufEmbeddingBackend

        tok_rel = first.get("tokenizer_path")
        tok_path = (repo_root / str(tok_rel)).resolve() if tok_rel else None
        backend = GgufEmbeddingBackend(
            (repo_root / str(first["model_path"])).resolve(),
            tokenizer_path=tok_path,
            max_seq_length=int(first.get("max_seq_length", 256)),
        )

    native_dim = int(backend.embedding_dim)
    slugs = [str(m["slug"]) for m in group]
    print(
        f"[mteb_runner] === Single-pass MRL group ({btype}): {slugs} ===",
        file=sys.stderr,
        flush=True,
    )

    payloads: dict[str, dict[str, Any]] = {
        str(m["slug"]): {
            "slug": str(m["slug"]),
            "display_name": str(m["display_name"]),
            "backend": btype,
            "license": str(m.get("license", "")),
            "device": device,
            "timestamp_utc": datetime.now(tz=UTC).isoformat(),
            "tasks": {},
        }
        for m in group
    }
    t_all = time.perf_counter()

    try:
        for t_spec, task_obj in resolved_tasks:
            langs = t_spec.get("languages")
            t_key = f"{t_spec['name']}_{'_'.join(langs)}" if langs else str(t_spec["name"])
            cache: dict[tuple[str, str], NDArray[np.float32]] = {}

            for m_cfg in group:
                slug = str(m_cfg["slug"])
                target_dim = int(m_cfg.get("target_dim", native_dim))

                class _CachedSliceEncoder(AbsEncoder):
                    def __init__(
                        self,
                        _slug: str = slug,
                        _dim: int = target_dim,
                        _cache: dict[tuple[str, str], NDArray[np.float32]] = cache,
                    ) -> None:
                        self._dim = _dim
                        self._cache = _cache
                        self.mteb_model_meta = _make_model_meta(f"arthurhdr/{_slug}", _dim, 256)

                    def encode(
                        self,
                        inputs: Any,
                        *,
                        task_metadata: Any,
                        hf_split: str,
                        hf_subset: str,
                        prompt_type: Any = None,
                        **kwargs: Any,
                    ) -> NDArray[np.float32]:
                        texts = _extract_texts_from_dataloader(inputs)
                        if not texts:
                            return np.empty((0, self._dim), dtype=np.float32)
                        pk = _prompt_key_from_type(prompt_type)
                        prompt_name = (
                            "query"
                            if pk == "query"
                            else ("document" if pk == "document" else "STS")
                        )
                        missing: list[str] = []
                        seen_missing: set[str] = set()
                        for txt in texts:
                            if (prompt_name, txt) not in self._cache and txt not in seen_missing:
                                seen_missing.add(txt)
                                missing.append(txt)
                        if missing:
                            if btype == "onnx":
                                order = sorted(range(len(missing)), key=lambda i: len(missing[i]))
                                sorted_txts = [missing[i] for i in order]
                                raw = backend.encode(
                                    sorted_txts,
                                    prompt_name=prompt_name,
                                    batch_size=batch_size,
                                    target_dim=native_dim,
                                )
                                for pos, orig_idx in enumerate(order):
                                    self._cache[(prompt_name, missing[orig_idx])] = raw[pos]
                            else:
                                raw = backend.encode(
                                    missing,
                                    prompt_name=prompt_name,
                                    batch_size=batch_size,
                                    target_dim=native_dim,
                                )
                                for orig_idx, txt in enumerate(missing):
                                    self._cache[(prompt_name, txt)] = raw[orig_idx]
                        full = np.vstack([self._cache[(prompt_name, txt)] for txt in texts])
                        sliced = full[:, : self._dim]
                        norms = np.linalg.norm(sliced, axis=1, keepdims=True)
                        normed: NDArray[np.float32] = (sliced / np.maximum(norms, 1e-12)).astype(
                            np.float32
                        )
                        return normed

                ts0 = time.perf_counter()
                slice_enc: Any = _CachedSliceEncoder()
                res: Any = None
                for attempt in range(1, 4):
                    try:
                        res = mteb.evaluate(
                            slice_enc,
                            task_obj,
                            cache=None,
                            show_progress_bar=False,
                            raise_error=True,
                        )
                        break
                    except Exception:
                        if attempt == 3:
                            raise
                        time.sleep(attempt * 3)
                parsed = _extract_scores_from_result(res.task_results[0])
                parsed["group"] = str(t_spec["group"])
                parsed["eval_sec"] = round(time.perf_counter() - ts0, 2)
                payloads[slug]["tasks"][t_key] = parsed
                print(
                    f"[mteb_runner/{slug}] {t_key}: {parsed['mean_score_x100']:.2f} "
                    f"({parsed['subsets']}) [{parsed['eval_sec']:.1f}s]",
                    file=sys.stderr,
                    flush=True,
                )
            cache.clear()
    finally:
        close_fn = getattr(backend, "close", None)
        if callable(close_fn):
            close_fn()

    total_sec = round(time.perf_counter() - t_all, 1)
    written_paths: list[Path] = []
    for m_cfg in group:
        slug = str(m_cfg["slug"])
        payloads[slug]["total_eval_sec"] = total_sec
        out_file = out_dir / f"{slug}.json"
        out_file.write_text(
            json.dumps(payloads[slug], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(
            f"[mteb_runner] Saved {out_file} (group total {total_sec}s)",
            file=sys.stderr,
            flush=True,
        )
        written_paths.append(out_file)
    return written_paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Run official MTEB v2 public benchmark suite.")
    parser.add_argument(
        "--config", required=True, help="Path to configs/public_mteb_benchmark.yaml"
    )
    parser.add_argument(
        "--location",
        default=None,
        choices=["local_cpu", "colab_gpu"],
        help="Filter models by exec_location.",
    )
    parser.add_argument("--models", nargs="*", default=None, help="Optional subset of model slugs.")
    parser.add_argument("--tasks", nargs="*", default=None, help="Optional subset of task names.")
    parser.add_argument("--out-dir", default=None, help="Override output directory.")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    paths = run_benchmark(
        Path(args.config).resolve(),
        location_filter=args.location,
        only_models=args.models,
        only_tasks=args.tasks,
        out_dir_override=Path(args.out_dir) if args.out_dir else None,
        device=args.device,
        skip_existing=args.skip_existing,
    )
    print(json.dumps({"written": [str(p) for p in paths]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
