"""Online continual training + weight-merging comparison driver.

A single DLRM is trained *online* across a sequence of drifting days (see
``imse.data``). After each day we snapshot the checkpoint and its validation AUC.
Every strategy in ``imse.merging`` is then applied post-hoc to that shared
checkpoint sequence and scored two ways:

  prediction_curve       strategy model merged through day t, evaluated on day t
                         -> "how good are we on today, right now?"
  forgetting_fingerprint final strategy model, evaluated on every past day
                         -> "how much of each past day did we retain?"

Aggregate metrics (``comparison``) per strategy:
  mean_pred_auc      mean over days of prediction_curve.auc
  mean_pred_logloss  mean over days of prediction_curve.logloss
  final_mean_auc     mean over days of forgetting_fingerprint.auc
  mean_forgetting    mean_t(prediction_curve[t].auc - forgetting_fingerprint[t].auc);
                     negative == backward transfer (later data helps earlier days).

Run it::

    python -m imse.experiment                 # defaults below
    python -m imse.experiment --days 6 --epochs 2

The two JSON files written to ``outdir`` are consumed by ``imse.plotting``.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from . import merging
from .data import build_dataset
from .model import DLRM

STRATEGIES = ["NoMerge", "EMA(0.99)", "EMA(0.95)", "SWA(7)", "ModelSoups(5)", "iMSE"]

DEFAULT_CONFIG = {
    "days": 6,
    "n_train": 30000,
    "n_eval": 8000,
    "vocab": 5000,
    "emb": 64,
    "bottom": [512, 256, 64],
    "top": [512, 256, 1],
    "epochs": 2,
    "bs": 1024,
    "lr": 0.001,
    "seed": 0,
    "outdir": str(Path(__file__).resolve().parents[2] / "outputs"),
}


def train_one_day(model, train_set, opt, epochs, bs, device, gen):
    """Train ``model`` in place on one day's data (online, shared optimizer)."""
    model.train()
    dense, sparse, y = train_set
    n = len(y)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen).numpy()
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            d = torch.from_numpy(dense[idx]).to(device)
            s = torch.from_numpy(sparse[idx]).to(device)
            t = torch.from_numpy(y[idx]).to(device)
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(d, s), t)
            loss.backward()
            opt.step()


@torch.no_grad()
def evaluate(model, eval_set, device, bs=8192):
    """Return (auc, logloss) for ``model`` on one day's eval set."""
    model.eval()
    dense, sparse, y = eval_set
    logits = []
    for i in range(0, len(y), bs):
        d = torch.from_numpy(dense[i:i + bs]).to(device)
        s = torch.from_numpy(sparse[i:i + bs]).to(device)
        logits.append(model(d, s).cpu())
    logit = torch.cat(logits)
    target = torch.from_numpy(y)
    prob = torch.sigmoid(logit)
    logloss = F.binary_cross_entropy(prob, target).item()
    auc = float(roc_auc_score(y, prob.numpy()))
    return auc, logloss


def _parse_paren_arg(name):
    """'EMA(0.99)' -> 0.99, 'SWA(7)' -> 7 (as float)."""
    return float(name[name.index("(") + 1:name.index(")")])


def merged_state(name, checkpoints, val_aucs):
    """Produce a merged state_dict for ``name`` from checkpoints[:len]."""
    if name == "NoMerge":
        return checkpoints[-1]
    if name.startswith("EMA"):
        beta = _parse_paren_arg(name)
        ema = None
        for sd in checkpoints:
            ema = merging.ema_update(ema, sd, beta)
        return ema
    if name.startswith("SWA"):
        return merging.swa(checkpoints, int(_parse_paren_arg(name)))
    if name.startswith("ModelSoups"):
        return merging.model_soup(checkpoints, int(_parse_paren_arg(name)))
    if name == "iMSE":
        return merging.imse(checkpoints, val_aucs)
    raise ValueError(f"unknown strategy: {name}")


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def run(config):
    """Run the full study and return the two result payloads as dicts."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    start = time.time()

    data = build_dataset(
        config["days"], config["n_train"], config["n_eval"],
        config["vocab"], seed=config["seed"],
    )

    def new_model():
        return DLRM(
            config["vocab"], config["emb"],
            tuple(config["bottom"]), tuple(config["top"]),
        ).to(device)

    # --- shared online continual training -> daily checkpoints + val AUCs ---
    model = new_model()
    opt = torch.optim.Adam(model.parameters(), lr=config["lr"])
    gen = torch.Generator().manual_seed(config["seed"])
    checkpoints, val_aucs = [], []
    for t in range(config["days"]):
        train_one_day(model, data[t]["train"], opt, config["epochs"],
                      config["bs"], device, gen)
        checkpoints.append(copy.deepcopy(model.state_dict()))
        auc, _ = evaluate(model, data[t]["eval"], device)
        val_aucs.append(auc)

    # --- score every strategy on the shared checkpoint sequence ---
    scratch = new_model()
    prediction_curve = {s: [] for s in STRATEGIES}
    forgetting = {s: [] for s in STRATEGIES}
    for s in STRATEGIES:
        for t in range(config["days"]):
            scratch.load_state_dict(
                merged_state(s, checkpoints[:t + 1], val_aucs[:t + 1])
            )
            auc, ll = evaluate(scratch, data[t]["eval"], device)
            prediction_curve[s].append({"day": t, "auc": auc, "logloss": ll})

        scratch.load_state_dict(merged_state(s, checkpoints, val_aucs))
        for t in range(config["days"]):
            auc, ll = evaluate(scratch, data[t]["eval"], device)
            forgetting[s].append({"day": t, "auc": auc, "logloss": ll})

    comparison = {}
    for s in STRATEGIES:
        pc, ff = prediction_curve[s], forgetting[s]
        comparison[s] = {
            "mean_pred_auc": _mean(p["auc"] for p in pc),
            "mean_pred_logloss": _mean(p["logloss"] for p in pc),
            "final_mean_auc": _mean(f["auc"] for f in ff),
            "mean_forgetting": _mean(
                pc[t]["auc"] - ff[t]["auc"] for t in range(config["days"])
            ),
        }

    merge_comparison = {
        "comparison": comparison,
        "config": config,
        "device": device,
        "wallclock_sec": round(time.time() - start, 1),
    }
    prediction_payload = {
        "prediction_curve": prediction_curve,
        "forgetting_fingerprint": forgetting,
    }
    return merge_comparison, prediction_payload


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for key in ("days", "n_train", "n_eval", "vocab", "emb", "epochs", "bs", "seed"):
        p.add_argument(f"--{key}", type=int, default=DEFAULT_CONFIG[key])
    p.add_argument("--lr", type=float, default=DEFAULT_CONFIG["lr"])
    p.add_argument("--outdir", type=str, default=DEFAULT_CONFIG["outdir"])
    args = p.parse_args(argv)

    config = dict(DEFAULT_CONFIG)
    config.update(vars(args))

    merge_comparison, prediction_payload = run(config)

    outdir = Path(config["outdir"])
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "merge_comparison.json").write_text(
        json.dumps(merge_comparison, indent=2)
    )
    (outdir / "prediction_curve.json").write_text(
        json.dumps(prediction_payload, indent=2)
    )
    print(f"wrote outputs to {outdir}")
    for s, m in merge_comparison["comparison"].items():
        print(f"  {s:>14}  pred_auc={m['mean_pred_auc']:.4f} "
              f"final_auc={m['final_mean_auc']:.4f} "
              f"forgetting={m['mean_forgetting']:+.4f}")


if __name__ == "__main__":
    main()
