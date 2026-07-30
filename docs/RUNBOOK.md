# RUNBOOK

Operational notes for the iMSE study.

## Running

```bash
pip install -e .
python scripts/run_experiment.py            # writes outputs/ + figures/
```

Key flags (see `python -m imse.experiment --help`): `--days`, `--n_train`,
`--n_eval`, `--vocab`, `--epochs`, `--bs`, `--lr`, `--seed`, `--outdir`.

## Swapping in real data

Phase 1 uses synthetic Criteo-format data (13 dense + 26 sparse + label) whose
label function drifts per day — see `src/imse/data.py`. The drift is what makes
the merging strategies diverge from a single online model.

To use real Criteo:

1. Land parquet/CSV shards under a data dir (one shard per "day"), each with the
   13 dense + 26 sparse + click columns.
2. Replace `build_dataset()` in `src/imse/data.py` with a loader returning the
   same structure: `{day: {"train": (dense, sparse, y), "eval": (dense, sparse, y)}}`
   where `dense` is `float32 (n, 13)`, `sparse` is `int64 (n, 26)` (hashed to
   `vocab`), and `y` is `float32 (n,)`.
3. Keep `N_DENSE`, `N_SPARSE`, and the `vocab` size consistent with the model.

Nothing downstream (`model.py`, `merging.py`, `experiment.py`) needs to change.

## Known Phase-2 TODOs

- Replace the placeholder importance-weighted soup in `merging.py::imse` with the
  exact iMSE/MOPA algorithm once its pseudocode is finalized.
- Real Criteo loader (above).
