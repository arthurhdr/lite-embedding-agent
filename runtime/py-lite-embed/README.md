# lite-embed (Python SDK)

Ultra-light offline bilingual (PT-BR & EN) semantic embeddings in Python — powered by Rust (`lite-core-rs`) + ONNX Runtime, **zero PyTorch and zero Python dependencies required**.

- **Peak RSS:** `75.9 MiB` in pure Python (`21.6×` less RAM than PyTorch FP32)
- **Cold-Start:** `110.7 ms` (`71.5×` faster than PyTorch)
- **Warm Latency (`1T`, `BS=1`):** `12.7 ms`
- **Bit-Exact Parity:** `1.00000000` cosine (`i8 max_abs_diff == 0`) with the Rust `lite-embed` CLI
- **Single ABI3 Wheel:** Compatible with Python `3.9` through `3.14` (`dependencies = []`)

## Quickstart

```python
from lite_embed import LiteEmbedder

# Auto-downloads 17.2 MiB edge-int4 + official ONNX Runtime with SHA-256 verification
emb = LiteEmbedder.from_pretrained("edge-int4", threads=1)

vecs = emb.encode(["apagar as luzes do escritório", "Turn off the lights"], dim=128)
print("Cosine:", emb.similarity("apagar as luzes do escritório", "Turn off the office lights"))
print("Route:", emb.route("apagar as luzes", {"off": "Turn off office lights", "on": "Turn on lights"}))
```

Full benchmarks (MTEB v2 / BEIR / MASSIVE), CLI, OpenAI-compatible HTTP server, and ESP32 C11 runtime:
https://github.com/arthurhdr/lite-embedding-agent
