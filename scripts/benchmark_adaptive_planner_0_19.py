"""Run the public baseline benchmark into the adaptive-planner 0.19 artifact."""

from __future__ import annotations

import os
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

os.environ["PROTEIN_AUDIT_BENCHMARK_OUTPUT"] = "adaptive-planner-0.19"
os.environ["PROTEIN_AUDIT_BENCHMARK_VERSION"] = "0.19.0"

from benchmark_baselines_ablation_0_18 import main  # noqa: E402


if __name__ == "__main__":
    if "--log" in sys.argv:
        destination = Path(__file__).parents[1] / "validation" / "adaptive-planner-0.19"
        destination.mkdir(parents=True, exist_ok=True)
        with (
            (destination / "benchmark.log").open("w", encoding="utf-8") as output,
            (destination / "benchmark.err.log").open("w", encoding="utf-8") as errors,
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            main()
    else:
        main()
