"""Drive a policy, alone and with the rollout, on a set of routes.

The policy is a trained network (its tag in models/) or "greedy", the greedy
heuristic.  Each route is driven on its stored realization (the one the LA and
the oracle were run on) and, with --draws k, on k fresh travel-time draws.
One JSON line per route in results/<name>.jsonl.

    python -m src.evaluate net --rollout --name test_net
    python -m src.evaluate greedy --rollout --name test_greedy
    python -m src.evaluate net --split val --rollout --every-stop --name val_net_every
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool

from . import paths
from .dataset import la_routes
from .features import Precomp
from .instances import load
from .policy import Student, drive
from .rollout import GreedyRollout, Rollout, decisive, drive_greedy, fresh_draws, realised

_G = {}


def _init(tag, rollout, every_stop, draws, safe, pay_mseq):
    if tag == "greedy":
        _G.update(student=None, rollout=GreedyRollout() if rollout else None, draws=draws)
        return
    st = Student(tag, safe=safe, pay_mseq=pay_mseq)
    _G.update(student=st, rollout=Rollout(st, every_stop=every_stop) if rollout else None,
              draws=draws)


def _greedy_runs(fd, cv, draws, choosers):
    res = [[drive_greedy(fd, cv, d, ch, charged=True) for d in draws] for ch in choosers]
    for r in (x for v in res for x in v):
        r["decisive"] = 0
    return res


def _network_runs(fd, cv, draws, choosers, pre):
    jobs = [(ch, d) for ch in choosers for d in draws]
    n_decisive = [0] * len(jobs)

    def hook(i, veh, legal, rows, score, flags, j):
        n_decisive[i] += decisive(legal, score)[0] is not None

    res = drive(_G["student"], fd, cv, jobs, pre=pre, on_decision=hook, charged=True)
    for r, k in zip(res, n_decisive):
        r["decisive"] = k
    k = len(draws)
    return [res[v * k:(v + 1) * k] for v in range(len(choosers))]


def one(path):
    fd, D, E, cv = load(path)
    name = fd["title"]
    pre = Precomp(fd)
    draws = [realised(D, E)] + fresh_draws(fd, cv, _G["draws"], f"{name}|rl1|0")
    ro = _G["rollout"]
    choosers = [None]
    if ro is not None:
        ro.route, ro.seconds = name, []
        if isinstance(ro, Rollout):
            ro.cv, ro.calls = cv, 0
        choosers.append(ro)
    greedy = _G["student"] is None
    t0 = time.perf_counter()
    res = (_greedy_runs(fd, cv, draws, choosers) if greedy
           else _network_runs(fd, cv, draws, choosers, pre))
    out = dict(instance=name, variants=["policy"] + (["rollout"] if ro is not None else []),
               res=res, seconds=time.perf_counter() - t0)
    if ro is not None:
        out["rollout_seconds"] = ro.seconds
    # time per decision of the policy alone
    t0 = time.perf_counter()
    solo = (drive_greedy(fd, cv, draws[0]) if greedy
            else drive(_G["student"], fd, cv, [(None, draws[0])], pre=pre)[0])
    out["policy_seconds_per_decision"] = (time.perf_counter() - t0) / max(solo["decisions"], 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="model tag in models/, or greedy")
    ap.add_argument("--group", default="base", help="base, an OAT tag, or mixed (pmix + mix)")
    ap.add_argument("--split", default="test", choices=["fit", "val", "test"])
    ap.add_argument("--rollout", action="store_true")
    ap.add_argument("--every-stop", action="store_true",
                    help="the rollout at every stop instead of the decisive stops only")
    ap.add_argument("--draws", type=int, default=0, help="fresh travel-time draws per route")
    ap.add_argument("--no-filter", action="store_true", help="no safety filter")
    ap.add_argument("--no-bay-overhead", action="store_true",
                    help="no repositioning time between a charge and a rest")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    if a.group == "mixed":
        routes = paths.route_files("pmix", a.split) + paths.route_files("mix", a.split)
    elif a.group == "base":
        routes = la_routes("base", a.split)         # the routes on which the LA was run
    else:
        routes = paths.route_files(a.group, a.split)
    os.makedirs(paths.RESULTS, exist_ok=True)
    out = os.path.join(paths.RESULTS, f"{a.name}.jsonl")
    done = set()
    if os.path.exists(out):
        with open(out) as fh:
            done = {json.loads(line)["instance"] for line in fh if line.strip()}
    todo = [r for r in routes if paths.name_of(r) not in done]
    print(f"{a.model}: {len(todo)} of {len(routes)} routes to drive -> {out}", flush=True)
    init = (a.model, a.rollout, a.every_stop, a.draws, not a.no_filter, not a.no_bay_overhead)
    with Pool(a.workers, initializer=_init, initargs=init) as pool, open(out, "a") as fh:
        for rec in pool.imap_unordered(one, todo):
            fh.write(json.dumps(rec) + "\n")
            fh.flush()


if __name__ == "__main__":
    main()
