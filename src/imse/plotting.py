"""Render figures from the JSON outputs written by ``imse.experiment``.

Produces three PNGs in ``figures/``:
  prediction_curve.png       per-strategy AUC on the current day vs day
  forgetting_fingerprint.png final model AUC across all past days
  comparison.png             bar chart of the aggregate comparison metrics

Run it::

    python -m imse.plotting                       # default outputs/ + figures/
    python -m imse.plotting --outdir outputs --figdir figures
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _load(outdir):
    outdir = Path(outdir)
    comparison = json.loads((outdir / "merge_comparison.json").read_text())
    curves = json.loads((outdir / "prediction_curve.json").read_text())
    return comparison, curves


def _line_plot(series, title, ylabel, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, points in series.items():
        days = [p["day"] for p in points]
        aucs = [p["auc"] for p in points]
        ax.plot(days, aucs, marker="o", label=name)
    ax.set_xlabel("day")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _comparison_bars(comparison, path):
    strategies = list(comparison.keys())
    metrics = ["mean_pred_auc", "final_mean_auc", "mean_forgetting"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(13, 4.5))
    for ax, metric in zip(axes, metrics):
        vals = [comparison[s][metric] for s in strategies]
        ax.bar(range(len(strategies)), vals, color="tab:blue")
        ax.set_xticks(range(len(strategies)))
        ax.set_xticklabels(strategies, rotation=45, ha="right", fontsize=8)
        ax.set_title(metric)
        ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_figures(outdir, figdir):
    comparison, curves = _load(outdir)
    figdir = Path(figdir)
    figdir.mkdir(parents=True, exist_ok=True)

    _line_plot(
        curves["prediction_curve"],
        "Prediction curve (AUC on current day)",
        "AUC",
        figdir / "prediction_curve.png",
    )
    _line_plot(
        curves["forgetting_fingerprint"],
        "Forgetting fingerprint (final model across days)",
        "AUC",
        figdir / "forgetting_fingerprint.png",
    )
    _comparison_bars(comparison["comparison"], figdir / "comparison.png")
    print(f"wrote figures to {figdir}")


def main(argv=None):
    root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--outdir", type=str, default=str(root / "outputs"))
    p.add_argument("--figdir", type=str, default=str(root / "figures"))
    args = p.parse_args(argv)
    make_figures(args.outdir, args.figdir)


if __name__ == "__main__":
    main()
