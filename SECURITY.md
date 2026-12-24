# Security Policy

## Scope

`lite-embedding-agent` is an offline-first inference engine and compression laboratory. Security-sensitive boundaries include:
- Parsing untrusted `model_manifest.json`, `tokenizer.json`, ONNX graphs, or `LMCU` binary weight blobs.
- Handling arbitrary untrusted UTF-8 text inputs in `core-rs` (Rust) and `mcu-esp32` (C11) without buffer overflows, integer overflows, panics, or OOM crashes.
- Integrity verification of downloaded model artifacts via SHA256 checksums (`SHA256SUMS.txt` and `model_manifest.json`).

## Memory Safety Guarantees

- **Rust (`runtime/core-rs/`):** `#![forbid(unsafe_code)]` enforced at compile time; zero `.unwrap()` / `.expect()` in library code.
- **C11 (`runtime/mcu-esp32/`):** Zero dynamic heap allocation (`malloc`/`free`), bounds-checked binary header parsing, static fixed-size buffers, audited in CI under GCC and Clang with `-fsanitize=address,undefined`.

## Reporting a Vulnerability

Please report suspected security vulnerabilities privately via GitHub Security Advisories on `arthurhdr/lite-embedding-agent` rather than opening a public issue. Include reproduction steps, input payloads, and compiler/platform details.
