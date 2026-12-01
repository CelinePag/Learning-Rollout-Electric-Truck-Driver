"""Train the regret, feasibility and charging networks on the LA's scores.

    python -m src.train --tag net
    python -m src.train --tag netA --fset T --groups base,kwh300,...,cs100

Regret: Huber loss (quadratic below 1 h) on the actions feasible in all
scenarios, rows weighted by how clearly the LA separated its two best actions
(dataset.sample_weights), plus, per decision, the cross-entropy between
softmax(-regret / tau) and softmax(-prediction / tau).  Feasibility: all rows.
Charging duration: rows that charge.  Early stopping on route seeds 20-21; each
of the three networks is kept at its own best epoch (regret: regret of the
chosen action on these routes).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time

import numpy as np

from . import dataset, paths
from .models import split_net


def _huber(pred, y, w, delta):
    import torch.nn.functional as F
    loss = F.huber_loss(pred, y, reduction="none", delta=delta)
    return (loss * w).sum() / w.sum().clamp_min(1e-9)


def _listwise(pred, regret, ok, w, tau):
    """Cross-entropy between softmax(-regret/tau) and softmax(-pred/tau) over
    the clean actions of each decision with at least two of them."""
    import torch
    use = ok.sum(1) >= 2
    if not bool(use.any()):
        return pred.sum() * 0.0
    p, r, m = pred[use], regret[use], ok[use]
    tgt = torch.softmax((-r / tau).masked_fill(~m, -torch.inf), dim=1)
    logp = torch.log_softmax((-p / tau).masked_fill(~m, -torch.inf), dim=1)
    ce = -(tgt * logp.masked_fill(~m, 0.0)).sum(1)
    wd = (w[use] * m).sum(1) / m.sum(1)
    return (ce * wd).sum() / wd.sum().clamp_min(1e-9)


def train_net(d, tag, seed, threads=2, hidden=(256, 256, 128), hidden_aux=(128, 128),
              lr=1e-3, wd=1e-4, batch=192, epochs=80, patience=10, tau=0.25, delta=1.0):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(threads)
    X = d["X"].astype(np.float32)
    tr, va, _ = dataset.split_masks(d)
    mean, std = X[tr].mean(0), X[tr].std(0)
    std[std < 1e-6] = 1.0
    Xs = (X - mean) / std
    clean, regret = d["clean"], d["regret"].astype(np.float32)
    m_cost = clean & np.isfinite(regret)
    w = dataset.sample_weights(d).astype(np.float32)
    tauc_rows = clean & d["a_y"]
    T = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in dict(
        X=Xs, w=np.where(m_cost, w, 0.0).astype(np.float32),
        yc=np.where(m_cost, regret, 0.0).astype(np.float32), yf=clean.astype(np.float32),
        yt=np.where(tauc_rows, d["tauc"], 0.0).astype(np.float32),
        mt=tauc_rows.astype(np.float32)).items()}
    T["ok"] = torch.from_numpy(m_cost)
    i_va = np.flatnonzero(va)
    # decisions x actions table of row indices (-1: action not scored)
    _, inv = np.unique(d["decision"], return_inverse=True)
    tab = np.full((inv.max() + 1, 12), -1, np.int64)
    tab[inv, d["action_ix"]] = np.arange(len(inv))
    dec_tr = np.flatnonzero(tr[tab.max(1)])

    config = dict(arch="split", n_in=X.shape[1], hidden=list(hidden), dropout=0.0,
                  hidden_aux=list(hidden_aux))
    net = split_net(config)
    parts = {h: getattr(net, h) for h in ("cost", "feas", "tauc")}
    opts = {k: torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd) for k, m in parts.items()}
    scheds = {k: torch.optim.lr_scheduler.ReduceLROnPlateau(o, factor=0.5, patience=3)
              for k, o in opts.items()}

    def row_losses(idx):
        c, f, t = net(T["X"][idx])
        return (_huber(c, T["yc"][idx], T["w"][idx], delta),
                F.binary_cross_entropy_with_logits(f, T["yf"][idx]),
                _huber(t, T["yt"][idx], T["mt"][idx], 0.25), c)

    def batch_loss(dec):
        rows = torch.from_numpy(tab[dec])
        present = rows >= 0
        idx = rows[present]
        lc, lf, lt, c = row_losses(idx)

        def block(v, fill=0.0):
            out = torch.full(rows.shape, fill, dtype=v.dtype)
            out[present] = v
            return out
        ll = _listwise(block(c), block(T["yc"][idx]), block(T["ok"][idx], False),
                       block(T["w"][idx]), tau)
        return lc + lf + lt + ll

    def validate():
        net.eval()
        tot, n = np.zeros(3), 0
        pc = np.zeros(len(Xs))
        with torch.no_grad():
            for s in range(0, len(i_va), 8192):
                b = torch.from_numpy(i_va[s:s + 8192])
                lc, lf, lt, _ = row_losses(b)
                tot += np.array([lc.item(), lf.item(), lt.item()]) * len(b)
                n += len(b)
            for s in range(0, len(i_va), 65536):
                b = torch.from_numpy(i_va[s:s + 65536])
                pc[b.numpy()] = net(T["X"][b])[0].numpy()
        net.train()
        vc, vf, vt = tot / max(n, 1)
        return dict(cost=dataset.argmin_regret(d, va, pc), feas=vf, tauc=vt), vc

    best = {k: (np.inf, -1, None) for k in parts}
    hist, t0 = [], time.time()
    for ep in range(epochs):
        perm = rng.permutation(dec_tr)
        for s in range(0, len(perm), batch):
            loss = batch_loss(perm[s:s + batch])
            for o in opts.values():
                o.zero_grad()
            loss.backward()
            for o in opts.values():
                o.step()
        metric, vc = validate()
        hist.append([float(vc)] + [float(metric[k]) for k in ("feas", "tauc", "cost")])
        for k, m in parts.items():
            scheds[k].step(metric[k])
            if metric[k] < best[k][0] - 1e-6:
                best[k] = (metric[k], ep, copy.deepcopy(m.state_dict()))
        print(f"  epoch {ep + 1:3d}  stop-split regret {60 * metric['cost']:.2f} min  "
              f"feas {metric['feas']:.4f}  tauc {metric['tauc']:.4f}  {time.time() - t0:.0f}s",
              flush=True)
        if all(ep - best[k][1] >= patience or opts[k].param_groups[0]["lr"] < lr * 1e-2
               for k in parts):
            break
    for k, m in parts.items():
        m.load_state_dict(best[k][2])
    torch.save(dict(config=config, state_dict=net.state_dict(), mean=torch.from_numpy(mean),
                    std=torch.from_numpy(std)), os.path.join(paths.MODELS, f"{tag}_torch.pt"))
    return dict(config=config, best_epoch={k: b[1] + 1 for k, b in best.items()}, history=hist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fset", default="F", choices=["F", "T"])
    ap.add_argument("--groups", default="base", help="datasets to pool, e.g. base,kw150,pmix")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(paths.MODELS, exist_ok=True)
    groups = a.groups.split(",")
    d = dataset.load(groups, a.fset)
    print(f"[{a.tag}] {len(d['X'])} rows, {len(d['feature_names'])} features from {groups}")
    info = train_net(d, a.tag, a.seed, a.threads)
    with open(os.path.join(paths.MODELS, f"{a.tag}_meta.json"), "w") as fh:
        json.dump(dict(tag=a.tag, groups=groups, fset=a.fset, seed=a.seed,
                       features=d["feature_names"], n_state=d["n_state"], **info), fh, indent=1)


if __name__ == "__main__":
    main()
