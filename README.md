# iMSE — incremental Model-Soup Ensemble

An online continual-learning study of **weight-space merging** for CTR models
under temporal concept drift. A single DLRM is trained online across a sequence
of drifting "days"; each day's checkpoint is snapshotted, and several merging
strategies are compared post-hoc on the shared checkpoint sequence.

Strategies compared: `NoMerge` (latest online model), `EMA`, `SWA`,
`ModelSoups` (uniform soup), and `iMSE` (validation-AUC importance-weighted soup).

## Repository layout

```
imse/
├── src/imse/            # package
│   ├── data.py          # synthetic Criteo-format data with day-to-day drift
│   ├── model.py         # DLRM (emb=64, bottom=[512,256,64], top=[512,256,1])
│   ├── merging.py       # NoMerge / EMA / SWA / ModelSoups / iMSE
│   ├── experiment.py    # online training + comparison driver (writes outputs/)
│   └── plotting.py      # figures from the JSON outputs
├── scripts/
│   └── run_experiment.py  # entry point: run experiment + render figures
├── outputs/             # merge_comparison.json, prediction_curve.json
├── figures/             # generated PNGs
└── docs/RUNBOOK.md      # notes, incl. swapping in real Criteo data
```

## Install

```bash
pip install -e .          # or: pip install -r requirements.txt
```

## Run

```bash
python scripts/run_experiment.py            # full run + figures
python scripts/run_experiment.py --days 6 --epochs 2
python scripts/run_experiment.py --no-plots

# module entry points also work:
python -m imse.experiment
python -m imse.plotting
```

## Outputs

`outputs/merge_comparison.json` — per-strategy aggregates plus run `config`:

| metric | meaning |
|---|---|
| `mean_pred_auc` / `mean_pred_logloss` | mean over days of the model *on the current day* |
| `final_mean_auc` | mean AUC of the **final** model across all past days |
| `mean_forgetting` | `mean_t(prediction_curve.auc − forgetting_fingerprint.auc)`; **negative = backward transfer** |

`outputs/prediction_curve.json` — per-day series:

- `prediction_curve[strategy][t]` — strategy model merged through day `t`, evaluated on day `t`
- `forgetting_fingerprint[strategy][t]` — the final strategy model evaluated on day `t`

> The JSON files checked in are reference outputs from a CUDA run. Re-running
> reproduces the same schema and qualitative ordering; exact floats vary with
> hardware, library versions, and nondeterminism.

## Status

Phase 1 validates the end-to-end pipeline on **synthetic** drifting data. The
real Criteo loader and the exact iMSE/MOPA algorithm are Phase-2 items — see
[`docs/RUNBOOK.md`](docs/RUNBOOK.md) and the notes in `merging.py`.

## License

[MIT](LICENSE) © 2026 Lexi Luo
