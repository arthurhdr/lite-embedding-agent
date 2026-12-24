"""Generate a small deterministic Tier 3 MCU binary fixture + 100-probe golden file for CI.

Allows GitHub Actions to run full GCC & Clang ASan/UBSan bit-exact parity (`Max Abs Diff == 0`)
and zero-malloc `nm -u` audits without committing model binaries to Git.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lite_lab.baseline.gemma_loader import set_global_determinism
from lite_lab.mcu.export_c import write_golden_parity_binary
from lite_lab.mcu.model import (
    IntegerMcuSimulator,
    LiteMcuStudent,
    pack_weights_to_binary,
    quantize_student_to_int8,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic Tier 3 MCU fixture for CI.")
    parser.add_argument("--out-dir", required=True, help="Output directory for CI fixture files.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    set_global_determinism(42)
    model = LiteMcuStudent(num_buckets=256, embedding_dim=64, hidden_dim=64)
    q_weights = quantize_student_to_int8(
        model,
        [
            "apagar as luzes do escritório agora",
            "Turn off all lights in the office",
            "Lock the front door security bolt",
        ],
    )
    weights_path = out_dir / "lite_mcu_weights.bin"
    weights_path.write_bytes(pack_weights_to_binary(q_weights))

    repo_root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(repo_root / "scripts"))
    from verify_parity import build_fixed_100_probes

    sim = IntegerMcuSimulator(q_weights)
    golden_path = out_dir / "parity_golden_100.bin"
    write_golden_parity_binary(sim, list(build_fixed_100_probes()), golden_path)
    print(f"[gen_ci_fixture] Wrote {weights_path} and {golden_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
