"""Synthetic Criteo-format data with temporal concept drift.

Criteo Display Advertising format: 13 dense (integer) features + 26 sparse
(categorical) features + 1 binary click label.

Real Criteo 1TB download is blocked for the agent identity (HF CDN 403), so for
Phase-1 pipeline verification we generate data with a *known* label function
whose parameters drift day-to-day. The drift is what makes weight-merging
(EMA/SWA/Soup/iMSE) behave differently from a single online model -- it is the
mechanism the "prediction curve" and "forgetting fingerprint" are meant to expose.

For Phase 2, swap build_dataset() for a real parquet loader over
/data/users/lexiluo/criteo/ (see RUNBOOK.md -> "Swapping in real data").
"""
import numpy as np

N_DENSE = 13
N_SPARSE = 26


def make_day_generators(n_days, vocab, seed=0):
    """Build a per-day 'true' label function that drifts smoothly across days."""
    rng = np.random.default_rng(seed)
    w_dense0 = rng.normal(0, 0.7, size=N_DENSE)
    sparse_tab0 = [rng.normal(0, 0.6, size=vocab) for _ in range(N_SPARSE)]
    bias0 = -1.1  # keeps CTR in a realistic-ish low range

    w_dense_drift = rng.normal(0, 0.18, size=N_DENSE)
    sparse_drift = [rng.normal(0, 0.15, size=vocab) for _ in range(N_SPARSE)]

    days = []
    for t in range(n_days):
        denom = max(1, n_days - 1)
        w_dense = w_dense0 + t * w_dense_drift / denom
        sparse_tab = [sparse_tab0[j] + t * sparse_drift[j] / denom
                      for j in range(N_SPARSE)]
        days.append((w_dense, sparse_tab, bias0))
    return days


def sample_day(params, n, vocab, seed):
    rng = np.random.default_rng(seed)
    w_dense, sparse_tab, bias = params
    dense_raw = rng.lognormal(mean=0.0, sigma=1.0, size=(n, N_DENSE))
    dense = np.log1p(dense_raw).astype(np.float32)
    dense_norm = (dense - dense.mean(0)) / (dense.std(0) + 1e-6)
    sparse = rng.integers(0, vocab, size=(n, N_SPARSE)).astype(np.int64)

    logit = np.full(n, bias, dtype=np.float64)
    logit += dense_norm @ w_dense
    for j in range(N_SPARSE):
        logit += sparse_tab[j][sparse[:, j]]
    logit += 0.05 * (dense_norm[:, 0] * dense_norm[:, 1])
    p = 1.0 / (1.0 + np.exp(-logit))
    label = (rng.random(n) < p).astype(np.float32)
    return dense_norm.astype(np.float32), sparse, label


def build_dataset(n_days, n_train, n_eval, vocab, seed=0):
    """Returns dict: day -> {'train': (dense,sparse,y), 'eval': (...)}."""
    params = make_day_generators(n_days, vocab, seed=seed)
    data = {}
    for t in range(n_days):
        tr = sample_day(params[t], n_train, vocab, seed=1000 + t)
        ev = sample_day(params[t], n_eval, vocab, seed=5000 + t)
        data[t] = {"train": tr, "eval": ev}
    return data
