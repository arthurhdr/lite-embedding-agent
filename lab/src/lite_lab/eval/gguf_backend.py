"""Reusable `llama.cpp` (`llama-server --embedding`) backend for MTEB, internal eval & profiling.

Mirrors the `OnnxEmbeddingBackend.encode(...)` interface (including E5-style prompt routing
and client-side Matryoshka dimension slicing with L2 re-normalization).
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from tokenizers import Tokenizer

DEFAULT_PROMPTS: dict[str, str] = {
    "query": "query: ",
    "document": "passage: ",
    "STS": "query: ",
    "default": "query: ",
}


def resolve_llama_server_bin(llama_bin_dir: Path | None = None) -> Path:
    """Resolve `llama-server` executable from explicit dir, env vars, or PATH."""
    if llama_bin_dir is not None:
        cand = llama_bin_dir / "llama-server"
        if cand.is_file():
            return cand
        raise FileNotFoundError(f"llama-server not found inside {llama_bin_dir}")

    env_bin = os.environ.get("LLAMA_SERVER_BIN")
    if env_bin:
        cand = Path(env_bin).expanduser().resolve()
        if cand.is_file():
            return cand
        raise FileNotFoundError(f"LLAMA_SERVER_BIN does not exist: {cand}")

    env_dir = os.environ.get("LLAMA_BIN_DIR")
    if env_dir:
        cand = Path(env_dir).expanduser().resolve() / "llama-server"
        if cand.is_file():
            return cand
        raise FileNotFoundError(f"llama-server not found inside LLAMA_BIN_DIR={env_dir}")

    found = shutil.which("llama-server")
    if found:
        return Path(found).resolve()

    raise FileNotFoundError(
        "Could not locate `llama-server`. Set LLAMA_BIN_DIR / LLAMA_SERVER_BIN or add it to PATH."
    )


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class GgufEmbeddingBackend:
    """Managed local `llama-server --embedding` backend with MRL slicing and L2 norm."""

    def __init__(
        self,
        gguf_path: Path,
        *,
        tokenizer_path: Path | None = None,
        llama_bin_dir: Path | None = None,
        num_threads: int = 0,
        max_seq_length: int = 256,
        context_size: int = 4096,
        embedding_dim: int = 384,
        prompts: dict[str, str] | None = None,
    ) -> None:
        self.gguf_path = gguf_path.resolve()
        if not self.gguf_path.is_file():
            raise FileNotFoundError(f"GGUF model file not found: {self.gguf_path}")

        self.server_bin = resolve_llama_server_bin(llama_bin_dir)
        self.max_seq_length = max_seq_length
        self.embedding_dim = embedding_dim
        self.prompts = dict(DEFAULT_PROMPTS)
        if prompts:
            self.prompts.update(prompts)

        self._tokenizer: Tokenizer | None = None
        if tokenizer_path is not None and tokenizer_path.is_file():
            tok = Tokenizer.from_file(str(tokenizer_path))
            tok.enable_truncation(max_length=max(max_seq_length - 2, 16))
            self._tokenizer = tok

        self.port = _pick_free_port()
        threads = num_threads if num_threads > 0 else max(os.cpu_count() or 4, 4)
        env = dict(os.environ)
        bin_dir = str(self.server_bin.parent)
        ld_prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{bin_dir}:{ld_prev}" if ld_prev else bin_dir

        self._proc: subprocess.Popen[str] = subprocess.Popen(
            [
                str(self.server_bin),
                "-m",
                str(self.gguf_path),
                "--embedding",
                "--pooling",
                "mean",
                "--embd-normalize",
                "2",
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "-t",
                str(threads),
                "-c",
                str(context_size),
                "-b",
                str(context_size),
                "-ub",
                str(context_size),
                "--log-disable",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        self._wait_healthy()

    def _wait_healthy(self, timeout_sec: float = 30.0) -> None:
        health_url = f"http://127.0.0.1:{self.port}/health"
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                err = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(
                    f"llama-server exited prematurely (code={self._proc.returncode}): {err}"
                )
            try:
                with urllib.request.urlopen(health_url, timeout=1.0) as resp:
                    if resp.status == 200:
                        return
            except (urllib.error.URLError, TimeoutError, OSError):
                time.sleep(0.02)
        self.close()
        raise TimeoutError(f"Timed out waiting for llama-server on port {self.port}")

    def read_server_vmhwm_mb(self) -> float:
        """Read Peak RSS (`VmHWM`) of the managed `llama-server` process on Linux."""
        status_path = Path(f"/proc/{self._proc.pid}/status")
        if status_path.is_file():
            for line in status_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmHWM:"):
                    return round(int(line.split()[1]) / 1024.0, 2)
        return 0.0

    def _clip_text(self, prefixed: str, fallback_prefix: str) -> str:
        if self._tokenizer is None:
            return prefixed if prefixed.strip() else fallback_prefix
        enc = self._tokenizer.encode(prefixed)
        limit = max(self.max_seq_length - 2, 16)
        if len(enc.ids) >= limit:
            decoded = self._tokenizer.decode(
                enc.ids[: max(limit - 2, 14)], skip_special_tokens=True
            )
            return decoded if decoded.strip() else fallback_prefix
        return prefixed if prefixed.strip() else fallback_prefix

    def encode(
        self,
        texts: list[str],
        *,
        prompt_name: str = "query",
        batch_size: int = 12,
        target_dim: int | None = None,
    ) -> NDArray[np.float32]:
        """Encode texts via `/v1/embeddings` with optional client-side MRL slice + L2 norm."""
        eff_dim = target_dim if target_dim is not None else self.embedding_dim
        if not texts:
            return np.empty((0, eff_dim), dtype=np.float32)

        prefix = self.prompts.get(prompt_name, self.prompts.get("default", ""))
        fallback_pfx = prefix.strip() or "query:"
        prepared = [self._clip_text(f"{prefix}{t}", fallback_pfx) for t in texts]

        emb_url = f"http://127.0.0.1:{self.port}/v1/embeddings"
        all_vecs: list[list[float]] = []
        step = max(batch_size, 1)

        for start in range(0, len(prepared), step):
            chunk = prepared[start : start + step]
            body = json.dumps({"input": chunk}).encode("utf-8")
            req = urllib.request.Request(
                emb_url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=120.0) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                rows = sorted(payload["data"], key=lambda item: int(item["index"]))
                all_vecs.extend(row["embedding"] for row in rows)
            except urllib.error.HTTPError:
                for item in chunk:
                    body1 = json.dumps({"input": item[:600]}).encode("utf-8")
                    req1 = urllib.request.Request(
                        emb_url,
                        data=body1,
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req1, timeout=60.0) as resp1:
                        d1 = json.loads(resp1.read().decode("utf-8"))
                    all_vecs.append(d1["data"][0]["embedding"])

        vecs = np.asarray(all_vecs, dtype=np.float32)
        if target_dim is not None and target_dim < vecs.shape[1]:
            vecs = vecs[:, :target_dim]
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        normed: NDArray[np.float32] = (vecs / np.maximum(norms, 1e-12)).astype(np.float32)
        return normed

    def close(self) -> None:
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5.0)

    def __enter__(self) -> GgufEmbeddingBackend:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
