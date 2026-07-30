#!/usr/bin/env python3
"""Entry point: run the iMSE study, then render figures.

Works with the package installed (``pip install -e .``) or straight from a
checkout -- ``src/`` is added to sys.path as a fallback.

    python scripts/run_experiment.py --days 6 --epochs 2
    python scripts/run_experiment.py --no-plots
"""
import argparse
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if SRC.exists() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from imse import experiment, plotting  # noqa: E402


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--no-plots", action="store_true",
                   help="skip figure generation")
    args, rest = p.parse_known_args()

    experiment.main(rest)
    if not args.no_plots:
        plotting.main([])


if __name__ == "__main__":
    main()
