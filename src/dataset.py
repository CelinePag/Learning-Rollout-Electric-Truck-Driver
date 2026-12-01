"""Training data: one row per (decision, action) scored by the LA.

The regret of an action is its mean score minus the lowest mean score among
the actions feasible in all scenarios ("clean").  Routes are split by seed:
fit 1-19, stop (early stopping, validation) 20-21, test 22-25.

    python -m src.dataset base          # -> data/datasets/base.npz
    python -m src.dataset kw150         # one file per route group
"""
from __future__ import annotations

import argparse
import json
import os
from types import SimpleNamespace

import numpy as np

from . import paths
from .features import ACTION_VOCAB, Precomp, action_features, action_key, state_features
from .instances import load as load_route

LABELS = {"action_ix": np.int16, "regret": np.float32, "cost": np.float64, "std": np.float32,
          "ok": np.int16, "n_scen": np.int16, "tauc": np.float32, "clean": np.int8,
          "stop": np.int32, "chosen": np.int8, "tiebreak": np.int8}


def la_routes(group, split=None):
    """Instance files of a group whose LA run completed without a violation."""
    out = []
    for f in paths.route_files(group, split):
        s = os.path.join(paths.la_dir(group), paths.name_of(f) + ".json")
        if os.path.exists(s):
            with open(s) as fh:
                if json.load(fh)["completed"]:
                    out.append(f)
    return out


def route_rows(path, records):
    """Feature rows and labels of one route's LA decisions."""
    fd, _, _, cv = load_route(path)
    pre = Precomp(fd)
    X, lab, names = [], [], None
    for rec in records:
        st = SimpleNamespace(**rec["state"])
        sf, _ = state_features(fd, pre, rec["stop"], st, cv)
        clean = [a for a in rec["actions"] if a["ok"] == a["n"]]
        best = min((a["score"] for a in clean), default=np.nan)
        for a in rec["actions"]:
            af = action_features(fd, sf, a)
            if names is None:
                names = (list(sf), list(af))
            X.append([sf[n] for n in names[0]] + [af[n] for n in names[1]])
            key = action_key(a)
            is_clean = a["ok"] == a["n"]
            lab.append((ACTION_VOCAB.index(key), a["score"] - best if is_clean else np.nan,
                        a["score"], a["std"], a["ok"], a["n"], a["tauc"], int(is_clean),
                        rec["stop"], int(key == rec["chosen"]), int(rec["tiebreak"])))
    return np.array(X, dtype=np.float32), lab, names


def build(group):
    Xs, labs, inst, names = [], [], [], None
    # rows in the order of the published datasets ("_10" before "_1"), so that
    # retraining reproduces the published models (bagging and input scaling
    # depend on the row order)
    split = "fit" if group in paths.MIXED else None       # mixed: training routes only
    for f in sorted(la_routes(group, split), key=lambda f: paths.name_of(f) + "_"):
        with open(os.path.join(paths.la_dir(group), paths.name_of(f) + ".jsonl")) as fh:
            records = [json.loads(line) for line in fh if line.strip()]
        X, lab, nm = route_rows(f, records)
        if not lab:
            continue
        names = names or nm
        Xs.append(X)
        labs += lab
        inst += [paths.name_of(f)] * len(lab)
    instances = sorted(set(inst))
    families = sorted({paths.family_of(n) for n in instances})
    lab = np.array(labs, dtype=np.float64)
    os.makedirs(paths.DATASETS, exist_ok=True)
    np.savez_compressed(
        os.path.join(paths.DATASETS, f"{group}.npz"),
        X=np.vstack(Xs), feature_names=np.array(names[0] + names[1]), n_state=len(names[0]),
        **{k: lab[:, i].astype(t) for i, (k, t) in enumerate(LABELS.items())},
        instance_ix=np.array([instances.index(n) for n in inst], dtype=np.int32),
        family_ix=np.array([families.index(paths.family_of(n)) for n in inst], dtype=np.int16),
        seed=np.array([paths.seed_of(n) for n in inst], dtype=np.int16),
        instances=np.array(instances), families=np.array(families))
    print(f"{group}: {len(lab)} rows, {len(instances)} routes")


def load(groups, fset="F"):
    """Rows of several groups with the columns of feature set F (95) or T (144)."""
    parts = [np.load(os.path.join(paths.DATASETS, f"{g}.npz")) for g in groups]
    all_names = [str(x) for x in parts[0]["feature_names"]]
    n_state = int(parts[0]["n_state"])
    keep = [i for i, n in enumerate(all_names) if fset == "T" or not n.startswith("tok")]
    d = {k: np.concatenate([p[k] for p in parts]) for k in list(LABELS) + ["seed"]}
    d["X"] = np.concatenate([p["X"][:, keep] for p in parts])
    d["feature_names"] = [all_names[i] for i in keep]
    d["n_state"] = sum(1 for i in keep if i < n_state)
    d["a_y"] = d["X"][:, d["feature_names"].index("a_y")] > 0.5
    # one id per (route, stop) across all groups
    offs, inst = 0, []
    for p in parts:
        inst.append(p["instance_ix"].astype(np.int64) + offs)
        offs += len(p["instances"])
    d["decision"] = np.concatenate(inst) * 100_000 + d["stop"].astype(np.int64)
    d["clean"] = d["clean"].astype(bool)
    return d


def split_masks(d):
    s = d["seed"]
    return (np.isin(s, list(paths.FIT)), np.isin(s, list(paths.VAL)), np.isin(s, list(paths.TEST)))


def sample_weights(d):
    """margin / (margin + 2 SEM): low where the LA's two best actions are
    within its own scenario noise (margin = second best minus best clean score)."""
    cost = np.where(d["clean"], d["cost"], np.inf)
    order = np.lexsort((cost, d["decision"]))
    dec, cs = d["decision"][order], cost[order]
    margin = np.full(len(dec), np.inf)
    starts = np.flatnonzero(np.r_[True, dec[1:] != dec[:-1]])
    for a, b in zip(starts, np.r_[starts[1:], len(dec)]):
        if b - a >= 2 and np.isfinite(cs[a + 1]):
            margin[a:b] = cs[a + 1] - cs[a]
    m = np.empty_like(margin)
    m[order] = margin
    sem = d["std"] / np.sqrt(np.maximum(d["n_scen"], 1))
    with np.errstate(invalid="ignore"):
        w = m / (m + 2.0 * sem + 1e-9)
    return np.clip(np.nan_to_num(w, nan=1.0, posinf=1.0), 0.01, 1.0)


def argmin_regret(d, mask, pred, feas=None):
    """Mean regret (h) of the action with the lowest prediction at each decision."""
    p = pred[mask].astype(np.float64).copy()
    if feas is not None:
        p += 1e6 * (feas[mask] < 0.5)
    p[~d["clean"][mask]] = np.inf
    dec = d["decision"][mask]
    order = np.lexsort((p, dec))
    starts = np.flatnonzero(np.r_[True, dec[order][1:] != dec[order][:-1]])
    chosen = d["regret"][mask][order][starts]
    return float(np.nanmean(chosen[np.isfinite(chosen)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="+", help="base, OAT tags, pmix, mix")
    for g in ap.parse_args().groups:
        build(g)


if __name__ == "__main__":
    main()
