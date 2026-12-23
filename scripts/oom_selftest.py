#!/usr/bin/env python3
"""Deterministic memory allocation probe to verify Docker cgroups hard RAM caps."""

from __future__ import annotations

import argparse
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Touch target_mb of RAM to verify OOM kill.")
    parser.add_argument(
        "--allocate-mb",
        type=int,
        required=True,
        help="Megabytes to allocate and fault into physical pages.",
    )
    args = parser.parse_args()

    chunk_size = 1024 * 1024  # 1 MiB
    blocks: list[bytearray] = []
    for idx in range(args.allocate_mb):
        buf = bytearray(chunk_size)
        # Touch every 4 KiB page so Linux commits physical RSS instead of lazy overcommit.
        for offset in range(0, chunk_size, 4096):
            buf[offset] = (idx + offset) & 0xFF
        blocks.append(buf)
        if (idx + 1) % 32 == 0:
            print(f"[oom_selftest] allocated {idx + 1} MiB", file=sys.stderr, flush=True)

    print(
        f"[oom_selftest] WARNING: survived allocating {len(blocks)} MiB without OOM!",
        file=sys.stderr,
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
