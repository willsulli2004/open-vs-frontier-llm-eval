"""Rebuild every table, figure and number in the paper from the committed results.

    python reproduce.py            # tables, figures, agreement, tests (no downloads, no API calls)
    python reproduce.py --data     # also download the UCI dataset, rebuild the perturbed copy
                                   # and check every reference answer against it

Nothing here calls a model. Re-running the models themselves is described in
README.md ("Running the models again").
"""

from __future__ import annotations

import argparse
import subprocess
import sys

PY = sys.executable

# The hourly GPU rate and billed total are inputs measured during the
# self-hosting session; see results/selfhost_session.md.
FIGURES = [
    PY, "-m", "src.figures",
    "--full", "full", "--rule", "rule", "--memo", "memo", "--selfhost", "selfhost",
    "--gpu-usd-per-hour", "21.16",
    "--gpu-rate-source", "RunPod deploy page, 4x H200 on-demand",
    "--gpu-rate-date", "2026-12-16",
    "--gpu-bench", "results/gpu_bench_2026-12-17.csv",
    "--session-billed-usd", "106.48",
]


def step(title: str, cmd: list[str]) -> None:
    print(f"\n== {title}\n   {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", action="store_true",
                        help="download the dataset and check the item bank and reference answers against it")
    args = parser.parse_args(argv)

    if args.data:
        step("Download and perturb the dataset", [PY, "-m", "src.data_prep"])
        step("Check the item bank against the dataset", [PY, "-m", "src.items_gen", "--check"])
        step("Check the reference answers against the dataset", [PY, "-m", "src.reference", "--check"])
        step("Check the original-data answers (memorization subset)",
             [PY, "-m", "src.reference", "--check", "--dataset", "original"])
    step("Tables, figures and the list of quoted numbers", FIGURES)
    step("Grader vs blind hand-label agreement", [PY, "-m", "src.agreement", "score", "--run-id", "full"])
    step("Tests", [PY, "-m", "pytest", "-q"])
    print("\nDone. Compare with `git status`: the rebuilt files should match the committed ones "
          "(a few CSV values may differ in the last floating-point digit, and --data "
          "rewrites the creation date in data/perturbation.json).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
