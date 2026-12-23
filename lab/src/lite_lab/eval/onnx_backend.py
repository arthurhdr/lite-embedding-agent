"""Pure ONNX Runtime + Rust tokenizers CPU backend (zero PyTorch/Transformers imports)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray
from tokenizers import Tokenizer

from lite_lab.baseline.gemma_loader import l2_normalize_vectors


def _compute_dir_disk_bytes(model_dir: Path) -> int:
    return sum(p.stat().st_size for p in model_dir.rglob("*") if p.is_file())


def _truncate_and_l2(
    vectors: NDArray[np.float32],
    target_dim: int,
    eps: float,
) -> NDArray[np.float32]:
    if target_dim <= 0 or target_dim > int(vectors.shape[-1]):
        raise ValueError(f"Invalid target_dim={target_dim} for shape {vectors.shape}")
    return l2_normalize_vectors(vectors[..., :target_dim], eps=eps)


class OnnxEmbeddingBackend:
    """Deterministic ONNX Runtime CPU embedding engine with zero PyTorch overhead."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        num_threads: int = 1,
        manifest_filename: str = "model_manifest.json",
    ) -> None:
        self._model_dir = Path(model_dir).resolve()
        manifest_path = self._model_dir / manifest_filename
        if not manifest_path.is_file():
            raise FileNotFoundError(f"ONNX model manifest not found: {manifest_path}")

        self._manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        self._onnx_path = self._model_dir / str(self._manifest["model_file"])
        if not self._onnx_path.is_file():
            raise FileNotFoundError(f"ONNX model file not found: {self._onnx_path}")

        self._max_seq_length = int(self._manifest["max_seq_length"])
        self._embedding_dim = int(self._manifest["embedding_dim"])
        self._l2_eps = float(self._manifest.get("l2_eps", 1e-12))

        prompts_file = self._model_dir / "config_sentence_transformers.json"
        if prompts_file.is_file():
            st_cfg = json.loads(prompts_file.read_text(encoding="utf-8"))
            self._prompts: dict[str, str] = dict(st_cfg.get("prompts", {}) or {})
        else:
            self._prompts = {}

        tokenizer_file = self._model_dir / "tokenizer.json"
        if not tokenizer_file.is_file():
            raise FileNotFoundError(f"tokenizer.json not found in {self._model_dir}")

        pad_token = "<pad>"
        tok_cfg_file = self._model_dir / "tokenizer_config.json"
        if tok_cfg_file.is_file():
            tok_cfg = json.loads(tok_cfg_file.read_text(encoding="utf-8"))
            if isinstance(tok_cfg.get("pad_token"), str):
                pad_token = str(tok_cfg["pad_token"])

        self._tokenizer: Any = Tokenizer.from_file(str(tokenizer_file))
        pad_id_raw = self._tokenizer.token_to_id(pad_token)
        pad_id = int(pad_id_raw) if pad_id_raw is not None else 0
        self._tokenizer.enable_truncation(max_length=self._max_seq_length)
        self._tokenizer.enable_padding(pad_id=pad_id, pad_token=pad_token)

        self._session: ort.InferenceSession = self._create_session(num_threads)
        self._num_threads = self._resolve_threads(num_threads)

    @staticmethod
    def _resolve_threads(num_threads: int) -> int:
        return num_threads if num_threads > 0 else (os.cpu_count() or 1)

    def _create_session(self, num_threads: int) -> ort.InferenceSession:
        effective = self._resolve_threads(num_threads)
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = effective
        sess_opts.inter_op_num_threads = 1
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(
            str(self._onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

    def set_num_threads(self, num_threads: int) -> int:
        """Recreate ORT session with requested intra-op thread count."""
        effective = self._resolve_threads(num_threads)
        if effective != self._num_threads:
            self._session = self._create_session(effective)
            self._num_threads = effective
        return self._num_threads

    @property
    def manifest(self) -> dict[str, Any]:
        return dict(self._manifest)

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    @property
    def disk_bytes(self) -> int:
        return _compute_dir_disk_bytes(self._model_dir)

    def _apply_prompt(self, texts: list[str], prompt_name: str | None) -> list[str]:
        if prompt_name is None:
            return texts
        prefix = self._prompts.get(prompt_name)
        if prefix is None:
            lower_map = {k.lower(): v for k, v in self._prompts.items()}
            prefix = lower_map.get(prompt_name.lower())
        if not prefix:
            return texts
        return [f"{prefix}{text}" for text in texts]

    def encode(
        self,
        texts: list[str],
        *,
        prompt_name: str | None = None,
        batch_size: int = 1,
        target_dim: int | None = None,
    ) -> NDArray[np.float32]:
        """Encode texts into L2-normalized float32 embeddings [len(texts), out_dim]."""
        out_dim = target_dim if target_dim is not None else self._embedding_dim
        if not texts:
            return np.empty((0, out_dim), dtype=np.float32)

        prefixed = self._apply_prompt(texts, prompt_name)
        chunks: list[NDArray[np.float32]] = []

        for start in range(0, len(prefixed), batch_size):
            batch_texts = prefixed[start : start + batch_size]
            encodings = self._tokenizer.encode_batch(batch_texts)
            input_ids = np.array([enc.ids for enc in encodings], dtype=np.int64)  # [B, L]
            attention_mask = np.array(
                [enc.attention_mask for enc in encodings], dtype=np.int64
            )  # [B, L]

            outputs = self._session.run(
                ["sentence_embedding"],
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                },
            )
            emb = np.asarray(outputs[0], dtype=np.float32)  # [B, full_dim]
            if emb.ndim == 1:
                emb = emb[np.newaxis, :]
            if target_dim is not None and target_dim < emb.shape[1]:
                emb = _truncate_and_l2(emb, target_dim, eps=self._l2_eps)
            else:
                emb = l2_normalize_vectors(emb, eps=self._l2_eps)
            chunks.append(emb)

        return np.vstack(chunks).astype(np.float32)
