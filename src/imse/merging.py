"""Weight-space merging strategies compared in the iMSE study.

All operate on lists of checkpoint state_dicts (same architecture). Merging in
weight space is valid here because checkpoints are produced by *online continual*
training from a shared init, so consecutive models live in the same loss basin
(the standard precondition for SWA / Model Soups / EMA).

Strategies:
  - NoMerge        : latest online checkpoint (baseline)
  - EMA(beta)      : exponential moving average of checkpoints
  - SWA(k)         : uniform average of last k checkpoints
  - ModelSoups(m)  : uniform average of last m checkpoints (uniform soup)
  - iMSE           : importance-weighted soup -- checkpoints weighted by their
                     validation AUC via softmax(auc / temp).
                     NOTE: the paper's exact iMSE/MOPA algorithm is not specified
                     in the research doc (it is itself flagged there as a TODO:
                     "supplement MOPA Agent algorithm details + pseudocode").
                     This is a faithful *performance-weighted-merge* interpretation
                     used for Phase-1 pipeline validation, to be replaced with the
                     exact algorithm before Phase-2 / paper numbers.
"""
import copy
import torch


def weighted_average(state_dicts, weights):
    weights = [float(w) for w in weights]
    s = sum(weights)
    weights = [w / s for w in weights]
    out = copy.deepcopy(state_dicts[0])
    for k in out.keys():
        if out[k].dtype.is_floating_point:
            acc = torch.zeros_like(out[k], dtype=torch.float32)
            for sd, w in zip(state_dicts, weights):
                acc += w * sd[k].float()
            out[k] = acc.to(out[k].dtype)
        else:
            out[k] = state_dicts[-1][k].clone()
    return out


def ema_update(ema_sd, new_sd, beta):
    if ema_sd is None:
        return copy.deepcopy(new_sd)
    out = copy.deepcopy(ema_sd)
    for k in out.keys():
        if out[k].dtype.is_floating_point:
            out[k] = (beta * out[k].float() + (1 - beta) * new_sd[k].float()).to(out[k].dtype)
        else:
            out[k] = new_sd[k].clone()
    return out


def swa(checkpoints, k):
    ck = checkpoints[-k:]
    return weighted_average(ck, [1.0] * len(ck))


def model_soup(checkpoints, m):
    ck = checkpoints[-m:]
    return weighted_average(ck, [1.0] * len(ck))


def imse(checkpoints, val_aucs, m=None, temp=0.05):
    if m is not None:
        checkpoints = checkpoints[-m:]
        val_aucs = val_aucs[-m:]
    a = torch.tensor(val_aucs, dtype=torch.float32)
    w = torch.softmax((a - a.max()) / temp, dim=0).tolist()
    return weighted_average(checkpoints, w)
