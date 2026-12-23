"""Clean, deterministic loader for the unmodified EmbeddingGemma baseline model."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from lite_lab.config import ModelConfig

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


def set_global_determinism(seed: int) -> None:
    """Fix RNG seeds across Python, NumPy, and PyTorch for reproducible runs."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.use_deterministic_algorithms(False)


def l2_normalize_vectors(
    vectors: NDArray[np.float32],
    eps: float = 1e-12,
) -> NDArray[np.float32]:
    """L2-normalize rows safely using max(||v||_2, eps) to prevent NaN on zero vectors.

    Args:
        vectors: Array of shape [batch_size, embedding_dim] (or [embedding_dim]).
        eps: Numerical stability floor from DEFINITIONS.md (default 1e-12).

    Returns:
        L2-normalized float32 array with identical shape and strictly finite entries.
    """
    arr = np.asarray(vectors, dtype=np.float32)
    squeeze = False
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]  # [1, embedding_dim]
        squeeze = True
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D array for L2 normalization, got shape {arr.shape}")

    # Compute norms in float64 to avoid underflow/overflow on extreme values.
    norms = np.linalg.norm(arr.astype(np.float64), axis=1, keepdims=True)  # [batch_size, 1]
    denom = np.maximum(norms, float(eps))  # [batch_size, 1]
    normalized = (arr.astype(np.float64) / denom).astype(np.float32)  # [batch_size, embedding_dim]
    if not np.all(np.isfinite(normalized)):
        raise ValueError("Non-finite values detected after L2 normalization.")
    return normalized[0] if squeeze else normalized


def resolve_hf_snapshot_disk_bytes(model_id: str) -> tuple[int, str | None]:
    """Compute exact on-disk size (bytes) of the local Hugging Face snapshot for model_id."""
    from huggingface_hub import snapshot_download

    local_dir = Path(snapshot_download(repo_id=model_id, local_files_only=True))
    seen_inodes: set[tuple[int, int]] = set()
    total_bytes = 0
    for path in local_dir.rglob("*"):
        if not path.is_file():
            continue
        resolved = path.resolve()
        stat = resolved.stat()
        inode_key = (stat.st_dev, stat.st_ino)
        if inode_key in seen_inodes:
            continue
        seen_inodes.add(inode_key)
        total_bytes += stat.st_size
    return total_bytes, str(local_dir)


def _resolve_torch_dtype(dtype_name: str) -> object:
    import torch

    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
    }
    key = dtype_name.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype '{dtype_name}'. Supported: {sorted(mapping)}")
    return mapping[key]


class EmbeddingGemmaBaseline:
    """Wrapper around official EmbeddingGemma ensuring explicit pooling, prompts, and L2 norm."""

    def __init__(
        self,
        model_config: ModelConfig,
        *,
        hf_token: str | None = None,
        num_threads: int = 1,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self._config = model_config
        self.set_num_threads(num_threads)

        torch_dtype = _resolve_torch_dtype(model_config.dtype)
        local_only = False
        try:
            resolve_hf_snapshot_disk_bytes(model_config.model_id)
            local_only = True
        except Exception:
            local_only = False

        self._model: SentenceTransformer = SentenceTransformer(
            model_config.model_id,
            device=model_config.device,
            token=hf_token,
            local_files_only=local_only,
            model_kwargs={"dtype": torch_dtype},
        )
        self._model.max_seq_length = model_config.max_seq_length
        self._model.eval()

        get_dim = getattr(self._model, "get_embedding_dimension", None)
        dim = get_dim() if callable(get_dim) else self._model.get_sentence_embedding_dimension()
        if dim is None or dim <= 0:
            raise RuntimeError(
                f"Could not determine embedding dimension for {model_config.model_id}"
            )
        self._embedding_dim = int(dim)
        self._available_prompts: dict[str, str] = dict(getattr(self._model, "prompts", {}) or {})

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    @property
    def available_prompts(self) -> dict[str, str]:
        return dict(self._available_prompts)

    @property
    def dtype_bytes(self) -> int:
        key = self._config.dtype.lower()
        return 4 if key in {"float32", "fp32"} else 2

    def set_num_threads(self, num_threads: int) -> int:
        """Set PyTorch intra-op CPU threads explicitly (0 = all available logical CPUs)."""
        import torch

        effective = num_threads if num_threads > 0 else (os.cpu_count() or 1)
        torch.set_num_threads(effective)
        return effective

    def _resolve_prompt_name(self, prompt_name: str | None) -> str | None:
        if prompt_name is None:
            return None
        if prompt_name in self._available_prompts:
            return prompt_name
        # Graceful case-insensitive match if model prompt keys differ in casing
        lower_map = {k.lower(): k for k in self._available_prompts}
        return lower_map.get(prompt_name.lower())

    def encode(
        self,
        texts: list[str],
        *,
        prompt_name: str | None = None,
        batch_size: int = 1,
    ) -> NDArray[np.float32]:
        """Encode texts into float32 embeddings of shape [len(texts), embedding_dim]."""
        import torch

        if not texts:
            return np.empty((0, self._embedding_dim), dtype=np.float32)

        resolved_prompt = self._resolve_prompt_name(prompt_name)
        with torch.inference_mode():
            raw = self._model.encode(
                texts,
                prompt_name=resolved_prompt,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=False,
            )  # [batch_size, embedding_dim]

        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]  # [1, embedding_dim]

        if self._config.normalize_embeddings:
            arr = l2_normalize_vectors(arr, eps=self._config.l2_eps)
        return arr

    def disk_footprint(self) -> tuple[int, str | None]:
        """Return (size_in_bytes, local_cache_path) for the loaded model snapshot."""
        return resolve_hf_snapshot_disk_bytes(self._config.model_id)
