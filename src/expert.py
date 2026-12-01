"""Expert iteration: train the network on the decisions of its own rollout.

collect: the network drives every training route under fresh travel-time
    draws; at each decisive stop the rollout measures, for each candidate, the
    hours it saves or costs compared with the network's action, and the
    network's action is executed (so the labeled stops are those it reaches).
finetune: the regret network of the previous round (c_prev) is trained
    further on the stops labeled in this round, minimizing
        mean_s sum_j p(j|s) d_sj  +  beta KL(p || p_prev)  +  alpha |c - c_prev|^2
        on the candidates  +  gamma |c - c_0|^2 on training rows of the LA data,
    with p = softmax(-c / tau) over the candidates and c_0 the original
    network (--original; in round 1, c_0 = c_prev).  The epoch is selected on
    the stops of route seeds 17-19, left out of this training.

    python -m src.expert collect net --name exit_r1
    python -m src.expert finetune net --labels exit_r1 --out net_exit1
    python -m src.expert collect net_exit1 --name exit_r2
    python -m src.expert finetune net_exit1 --labels exit_r2 --original net --out net_exit2
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
from multiprocessing import Pool

import numpy as np

from . import paths
from .dataset import la_routes
from .instances import load
from .models import meta as model_meta, split_net
from .policy import Student, drive
from .rollout import Rollout, fresh_draws

K = 4                    # candidates per labeled stop
_G = {}


def _init(tag, cfg):
    _G.update(student=Student(tag), cfg=cfg)


def _collect_one(path):
    c = _G["cfg"]
    out = os.path.join(c["dir"], paths.name_of(path) + ".npz")
    if os.path.exists(out):
        return 0
    fd, _, _, cv = load(path)
    name = fd["title"]
    draws = fresh_draws(fd, cv, c["draws"], f"{name}|exit|{c['seed']}")
    recs, jobs = [], []
    for k, w in enumerate(draws):
        rec = []
        ro = Rollout(_G["student"], seed=1000 * c["seed"] + k, record=rec, follow="student")
        ro.route, ro.cv = name, cv
        recs.append(rec)
        jobs.append((ro, w))
    drive(_G["student"], fd, cv, jobs)
    states = [r for rec in recs for r in rec]
    np.savez_compressed(out + ".tmp.npz", recs=np.array(states, dtype=object))
    os.replace(out + ".tmp.npz", out)
    return len(states)


def collect(tag, groups, name, draws=2, seed=0, workers=4):
    out_dir = os.path.join(paths.LABELS, name)
    os.makedirs(out_dir, exist_ok=True)
    routes = []
    for g in groups:
        routes += la_routes(g, "fit") if g == "base" else paths.route_files(g, "fit")
    with Pool(workers, initializer=_init,
              initargs=(tag, dict(dir=out_dir, draws=draws, seed=seed))) as pool:
        n = sum(pool.imap_unordered(_collect_one, routes))
    print(f"{name}: {n} new labeled stops on {len(routes)} routes")


def _states(names):
    rows, d, mask, seeds = [], [], [], []
    for name in names:
        for f in sorted(glob.glob(os.path.join(paths.LABELS, name, "*.npz"))):
            seed = paths.seed_of(paths.name_of(f))
            for r in np.load(f, allow_pickle=True)["recs"]:
                n = min(len(r["keys"]), K)
                if n < 2:
                    continue
                x = np.zeros((K, r["rows"].shape[1]), dtype=np.float32)
                x[:n] = r["rows"][:n]
                dd = np.zeros(K, dtype=np.float32)
                dd[:n] = r["d_mean"][:n]
                rows.append(x)
                d.append(dd)
                mask.append(np.arange(K) < n)
                seeds.append(seed)
    return np.stack(rows), np.stack(d), np.stack(mask), np.array(seeds)


def _anchor_rows(features, n, rng, groups):
    """n random LA-data rows of fit routes, spread over the groups."""
    parts = []
    for g in groups:
        z = np.load(os.path.join(paths.DATASETS, f"{g}.npz"))
        names = [str(x) for x in z["feature_names"]]
        parts.append((z, [names.index(c) for c in features],
                      np.where(np.isin(z["seed"], list(paths.FIT)))[0]))
    total = sum(len(ok) for _, _, ok in parts)
    out = []
    for z, cols, ok in parts:
        pick = rng.choice(ok, size=min(len(ok), int(round(n * len(ok) / total))), replace=False)
        out.append(np.asarray(z["X"][np.sort(pick)][:, cols], dtype=np.float32))
    return np.vstack(out)


def _frozen_cost(tag):
    import torch
    ck = torch.load(os.path.join(paths.MODELS, f"{tag}_torch.pt"), map_location="cpu",
                    weights_only=True)
    net = split_net(ck["config"])
    net.load_state_dict(ck["state_dict"])
    c = copy.deepcopy(net.cost).eval()
    for p in c.parameters():
        p.requires_grad_(False)
    return ck, net, c


def finetune(base, labels, out, groups, original=None, hold=(17, 18, 19), tau=0.25, beta=0.1,
             alpha=0.1, gamma=1.0, anchor_n=200_000, lr=1e-4, epochs=40, batch=256, threads=4,
             seed=0):
    """base: the network of the previous round, the starting point; original:
    the network trained on the LA's data that anchors its rows (default base)."""
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    meta = model_meta(base)
    ck, net, c0 = _frozen_cost(base)
    mean, std = ck["mean"].numpy(), ck["std"].numpy()
    c_rows = c0                                 # anchor of the LA's rows
    if original and original != base:
        ck_o, _, c_rows = _frozen_cost(original)
        if not (torch.equal(ck_o["mean"], ck["mean"]) and torch.equal(ck_o["std"], ck["std"])):
            raise SystemExit(f"{original}: feature scaling differs from {base}")

    rows, d, mask, seeds = _states(labels)
    held = np.isin(seeds, list(hold))
    tr, va = np.where(~held)[0], np.where(held)[0]
    A = _anchor_rows(meta["features"], anchor_n, rng, groups)

    def costs(model, x):
        xs = torch.from_numpy(((x.reshape(-1, x.shape[-1]) - mean) / std).astype(np.float32))
        return model(xs).squeeze(-1).reshape(x.shape[:-1])

    def gain(idx):
        """Measured gain (h) per stop of acting on the network's ranking."""
        with torch.no_grad():
            c = np.where(mask[idx], costs(net.cost, rows[idx]).numpy(), np.inf)
        return float(d[idx][np.arange(len(idx)), np.argmin(c, axis=1)].mean())

    opt = torch.optim.Adam(net.cost.parameters(), lr=lr)
    dt, mt = torch.from_numpy(d), torch.from_numpy(mask)
    best = (gain(va), copy.deepcopy(net.state_dict()), 0)
    print(f"{len(rows)} labeled stops ({len(va)} held out); held-out gain before: {best[0]:+.4f} h")
    for ep in range(1, epochs + 1):
        net.cost.train()
        order = rng.permutation(tr)
        for b0 in range(0, len(order), batch):
            ib = order[b0:b0 + batch]
            c = costs(net.cost, rows[ib])
            with torch.no_grad():
                cz = costs(c0, rows[ib])
            m = mt[ib]
            neg = torch.finfo(c.dtype).min / 4
            logp = torch.log_softmax(torch.where(m, -c / tau, torch.full_like(c, neg)), dim=1)
            logp0 = torch.log_softmax(torch.where(m, -cz / tau, torch.full_like(cz, neg)), dim=1)
            p = logp.exp() * m
            loss = ((p * dt[ib]).sum(1).mean() + beta * (p * (logp - logp0)).sum(1).mean()
                    + alpha * (((c - cz) ** 2) * m).sum() / m.sum())
            ia = rng.integers(0, len(A), size=4 * len(ib))
            ca = costs(net.cost, A[ia])
            with torch.no_grad():
                ca0 = costs(c_rows, A[ia])
            loss = loss + gamma * ((ca - ca0) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.cost.eval()
        g = gain(va)
        if g < best[0]:
            best = (g, copy.deepcopy(net.state_dict()), ep)
        print(f"  epoch {ep:2d}  held-out gain {g:+.4f} h", flush=True)
    torch.save(dict(config=ck["config"], state_dict=best[1], mean=ck["mean"], std=ck["std"]),
               os.path.join(paths.MODELS, f"{out}_torch.pt"))
    meta = dict(meta, tag=out, expert_iteration=dict(start=base, original=original or base,
                                                     labels=labels, epoch=best[2],
                                                     held_out_gain=best[0]))
    with open(os.path.join(paths.MODELS, f"{out}_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"saved {out} (epoch {best[2]})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["collect", "finetune"])
    ap.add_argument("model", help="the network of the current round")
    ap.add_argument("--group", default="base", help="route groups, e.g. base or pmix,mix")
    ap.add_argument("--name", help="collect: name of the label set")
    ap.add_argument("--labels", help="finetune: the label set(s) of this round")
    ap.add_argument("--original", help="finetune: the network trained on the LA's data")
    ap.add_argument("--anchor", default="base", help="finetune: that network's training datasets")
    ap.add_argument("--out", help="finetune: tag of the new network")
    ap.add_argument("--draws", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    if a.step == "collect":
        collect(a.model, a.group.split(","), a.name, a.draws, workers=a.workers)
    else:
        finetune(a.model, a.labels.split(","), a.out, a.anchor.split(","), a.original,
                 threads=a.threads)


if __name__ == "__main__":
    main()
