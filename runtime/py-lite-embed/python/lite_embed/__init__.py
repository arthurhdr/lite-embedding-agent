"""Zero-PyTorch offline semantic embeddings powered by Rust (`lite-core-rs`) + ONNX Runtime.

Quickstart:
    from lite_embed import LiteEmbedder

    emb = LiteEmbedder.from_pretrained("edge-int4")
    vecs = emb.encode(["apagar as luzes do escritório", "Turn off the lights"], dim=128)
    print(emb.similarity("apagar as luzes do escritório", "Turn off the office lights"))
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, overload

from ._lite_embed import (
    __version__,
    _NativeEmbedder,
    cosine_similarity,
    list_models_json,
    pull_model_json,
    pull_ort_json,
    resolve_model_path,
)

__all__ = [
    "LiteEmbedder",
    "RouteHit",
    "__version__",
    "cosine_similarity",
    "list_models",
    "pull_model",
    "pull_ort_runtime",
]


@dataclass(frozen=True)
class RouteHit:
    """Single ranked intent match returned by :meth:`LiteEmbedder.route`."""

    id: str
    text: str
    score: float


def pull_model(
    target: str = "edge-int4",
    *,
    revision: str = "main",
    force: bool = False,
    with_ort: bool = False,
    cache_root: str | Path | None = None,
) -> dict[str, Any]:
    """Download a model alias (`edge-int4`, `core-int4`, ...) with SHA-256 verification."""
    raw = pull_model_json(
        target,
        revision=revision,
        force=force,
        with_ort=with_ort,
        cache_root=str(cache_root) if cache_root is not None else None,
    )
    return dict(json.loads(raw))


def pull_ort_runtime(
    *,
    force: bool = False,
    cache_root: str | Path | None = None,
) -> dict[str, Any]:
    """Download and verify official Microsoft ONNX Runtime shared library into local cache."""
    raw = pull_ort_json(
        force=force,
        cache_root=str(cache_root) if cache_root is not None else None,
    )
    return dict(json.loads(raw))


def list_models(*, cache_root: str | Path | None = None) -> dict[str, Any]:
    """List built-in aliases, locally cached models, and detected ONNX Runtime library path."""
    raw = list_models_json(cache_root=str(cache_root) if cache_root is not None else None)
    return dict(json.loads(raw))


class LiteEmbedder:
    """High-efficiency offline semantic embedder backed by Rust `lite-core-rs` (zero PyTorch)."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        threads: int = 1,
        default_dim: int | None = None,
        default_prompt: str | None = "query",
        batch_size: int = 16,
        ort_lib: str | Path | None = None,
        opt_level: Literal["disable", "basic", "all"] = "basic",
    ) -> None:
        self._inner = _NativeEmbedder(
            str(model_dir),
            threads=threads,
            default_dim=default_dim,
            default_prompt=default_prompt,
            batch_size=batch_size,
            ort_lib=str(ort_lib) if ort_lib is not None else None,
            opt_level=opt_level,
        )

    @classmethod
    def from_dir(
        cls,
        model_dir: str | Path,
        *,
        threads: int = 1,
        default_dim: int | None = None,
        default_prompt: str | None = "query",
        batch_size: int = 16,
        ort_lib: str | Path | None = None,
        opt_level: Literal["disable", "basic", "all"] = "basic",
    ) -> LiteEmbedder:
        """Load an exported model bundle directory containing `model_manifest.json`."""
        return cls(
            model_dir,
            threads=threads,
            default_dim=default_dim,
            default_prompt=default_prompt,
            batch_size=batch_size,
            ort_lib=ort_lib,
            opt_level=opt_level,
        )

    @classmethod
    def from_pretrained(
        cls,
        model: str = "edge-int4",
        *,
        auto_pull: bool = True,
        with_ort: bool = True,
        revision: str = "main",
        threads: int = 1,
        default_dim: int | None = None,
        default_prompt: str | None = "query",
        batch_size: int = 16,
        ort_lib: str | Path | None = None,
        opt_level: Literal["disable", "basic", "all"] = "basic",
        cache_root: str | Path | None = None,
    ) -> LiteEmbedder:
        """Load a model alias (`edge-int4`, `edge-int8`, `core-int4`, ...) or local path.

        When `auto_pull=True`, downloads missing models (and optionally `libonnxruntime`) from
        Hugging Face Hub with mandatory SHA-256 verification.
        """
        cache_str = str(cache_root) if cache_root is not None else None
        try:
            resolved = resolve_model_path(model, cache_root=cache_str)
        except FileNotFoundError:
            if not auto_pull:
                raise
            info = pull_model(
                model,
                revision=revision,
                with_ort=with_ort,
                cache_root=cache_root,
            )
            resolved = str(info["model"]["model_dir"])
        return cls(
            resolved,
            threads=threads,
            default_dim=default_dim,
            default_prompt=default_prompt,
            batch_size=batch_size,
            ort_lib=ort_lib,
            opt_level=opt_level,
        )

    @property
    def model_id(self) -> str:
        return str(self._inner.model_id)

    @property
    def tier(self) -> int:
        return int(self._inner.tier)

    @property
    def embedding_dim(self) -> int:
        return int(self._inner.embedding_dim)

    @property
    def default_dim(self) -> int:
        return int(self._inner.default_dim)

    @property
    def quantization(self) -> str:
        return str(self._inner.quantization)

    @property
    def supports_mrl_dims(self) -> list[int]:
        return list(self._inner.supports_mrl_dims)

    @property
    def tokenizer_load_ms(self) -> float:
        return float(self._inner.tokenizer_load_ms)

    @property
    def ort_session_load_ms(self) -> float:
        return float(self._inner.ort_session_load_ms)

    @overload
    def encode(
        self,
        texts: str,
        *,
        dim: int | None = None,
        prompt: str | None = None,
        dtype: Literal["f32"] = "f32",
        batch_size: int | None = None,
    ) -> list[float]: ...

    @overload
    def encode(
        self,
        texts: Sequence[str],
        *,
        dim: int | None = None,
        prompt: str | None = None,
        dtype: Literal["f32"] = "f32",
        batch_size: int | None = None,
    ) -> list[list[float]]: ...

    @overload
    def encode(
        self,
        texts: str,
        *,
        dim: int | None = None,
        prompt: str | None = None,
        dtype: Literal["i8", "bits"],
        batch_size: int | None = None,
    ) -> list[int]: ...

    @overload
    def encode(
        self,
        texts: Sequence[str],
        *,
        dim: int | None = None,
        prompt: str | None = None,
        dtype: Literal["i8", "bits"],
        batch_size: int | None = None,
    ) -> list[list[int]]: ...

    def encode(
        self,
        texts: str | Sequence[str],
        *,
        dim: int | None = None,
        prompt: str | None = None,
        dtype: Literal["f32", "i8", "bits"] = "f32",
        batch_size: int | None = None,
    ) -> Any:
        """Encode one string or a sequence of strings into L2-normalized embeddings."""
        single = isinstance(texts, str)
        batch = [texts] if single else list(texts)

        if dtype == "f32":
            out = self._inner.encode_f32(batch, dim=dim, prompt=prompt, batch_size=batch_size)
        elif dtype == "i8":
            out = self._inner.encode_i8(batch, dim=dim, prompt=prompt, batch_size=batch_size)
        elif dtype == "bits":
            out = self._inner.encode_bits(batch, dim=dim, prompt=prompt, batch_size=batch_size)
        else:
            raise ValueError(f"Unsupported dtype {dtype!r}; expected 'f32', 'i8', or 'bits'")

        return out[0] if single else out

    def similarity(
        self,
        text_a: str,
        text_b: str,
        *,
        dim: int | None = None,
        prompt_a: str | None = "query",
        prompt_b: str | None = "document",
    ) -> float:
        """Compute cosine similarity between two texts (supports cross-lingual PT-BR <-> EN)."""
        return float(
            self._inner.similarity(
                text_a,
                text_b,
                dim=dim,
                prompt_a=prompt_a,
                prompt_b=prompt_b,
            )
        )

    def route(
        self,
        query: str,
        intents: Mapping[str, str],
        *,
        top_k: int = 3,
        dim: int | None = None,
    ) -> list[RouteHit]:
        """Rank a `{intent_id: canonical_description}` mapping against `query`."""
        ids = list(intents.keys())
        texts = [intents[k] for k in ids]
        raw = self._inner.route_raw(query, ids, texts, top_k=top_k, dim=dim)
        return [RouteHit(id=i, text=t, score=float(s)) for i, t, s in raw]
