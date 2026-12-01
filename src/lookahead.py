"""The rolling-horizon look-ahead policy (LA), the teacher of the learned policies.

At every stop, each candidate action is fixed and the MILP is solved over the
next 24 hours for each of 25 travel-time scenarios; the action with the lowest
mean objective is executed, with the charging duration of a final MILP at
nominal travel times.  Every decision is written to <instance>.jsonl: the
state, and for each action its mean score, standard deviation, number of
feasible scenarios and charging time.  These records are the training data.

    python -m src.lookahead base --split fit --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import paths
from .features import action_key
from .instances import load
from .milp import INFEASIBLE_PENALTY as PEN, solve_horizon
from .rules import enumerate_actions, find_horizon_end_stop
from .settings import draw_scenarios
from .vehicle import Vehicle

CONFIG = dict(n_scenarios=25, horizon_h=24.0, time_limit=300, tiebreak_min=5.0,
              energy_quantile=0.5)


def _prune(actions, stop, state, fd, horizon_h):
    """No b15 during a split, no charge-only on a full battery and, on a short
    horizon with reduced rests left, no regular rest."""
    out = []
    for a in actions:
        y, brk, rst = a["y"], a["break_type"], a["rest_type"]
        if brk == "b15" and state.phi == 1:
            continue
        if y and stop in fd["_K"] and state.e_arr > fd["Ecap"] - 1.0 and not brk and not rst:
            continue
        if horizon_h <= 48 and rst == "r1" and state.rho2_used < 2:
            continue
        out.append(a)
    return out or actions


def _solve_one(args):
    return solve_horizon(*args)


def select(fd, stop, veh, pool, cfg, prev_sol, cv, seed):
    """Score every action at `stop`.  Returns the action, its plan, the
    decision record, and the nominal plan of the window (the warm start of the
    next stop)."""
    t0 = time.perf_counter()
    acts = _prune(enumerate_actions(stop, veh, fd), stop, veh, fd, cfg["horizon_h"])
    end, _ = find_horizon_end_stop(fd, stop, cfg["horizon_h"], veh)
    sseed = None if seed is None else zlib.crc32(f"{fd['title']}|{seed}|{stop}".encode())
    scen = draw_scenarios(fd, stop, end, cfg["n_scenarios"], cv, sseed)
    init = veh.as_init_state()
    rho2_left = int(fd["rho_bar"]) - veh.rho2_used
    ext_left = int(fd["ext_bar"]) - veh.ext_shift_used
    tl = cfg["time_limit"]

    free = None                         # nominal plan without a fixed action, a warm start
    if prev_sol is not None:
        tail = [dict(s, i=s["i"] - 1) for s in prev_sol[1:] if s["i"] - 1 >= 0] or None
        r = solve_horizon(fd, stop, end, init, None, None, None, rho2_left, ext_left,
                          max(tl, 15), tail)
        free = r["sol"] if r["feasible"] else None

    scored = []
    for a in acts:
        jobs = [(fd, stop, end, init, a, s["D"], s["E"], rho2_left, ext_left, tl, free)
                for s in scen]
        futs = [pool.submit(_solve_one, j) for j in jobs]
        res = []
        for f in futs:
            try:
                res.append(f.result())
            except Exception:
                res.append(dict(feasible=False, obj=PEN, sol=[]))
        objs = [r["obj"] for r in res]
        ok = [o for o in objs if o < PEN / 2]
        first = next((r for r in res if r["feasible"] and r["obj"] < PEN / 2 and r["sol"]), None)
        s0 = first["sol"][0] if first else {}
        scored.append(dict(a=a, score=float(np.mean(objs)) if ok else PEN,
                           std=float(np.std(ok)) if ok else 0.0, ok=len(ok), n=len(scen),
                           tauc=float(s0.get("tauc", 0.0)), taub=float(s0.get("taub", 0.0))))

    # within 5 minutes, prefer charging during a break or rest
    tb = cfg["tiebreak_min"] / 60.0
    win, tiebreak = min(scored, key=lambda s: s["score"]), False
    if win["a"]["y"] == 0 and (win["a"]["break_type"] or win["a"]["rest_type"]):
        peers = [s for s in scored if s["a"]["y"] == 1 and s["score"] < PEN / 2
                 and s["a"]["break_type"] == win["a"]["break_type"]
                 and s["a"]["rest_type"] == win["a"]["rest_type"]]
        if peers and min(peers, key=lambda s: s["score"])["score"] <= win["score"] + tb:
            win, tiebreak = min(peers, key=lambda s: s["score"]), True
    if win["a"]["y"] == 1 and not win["a"]["break_type"]:
        peers = [s for s in scored
                 if s["a"]["y"] == 1 and s["a"]["break_type"] and s["score"] < PEN / 2]
        if peers and min(peers, key=lambda s: s["score"])["score"] <= win["score"] + tb:
            win, tiebreak = min(peers, key=lambda s: s["score"]), True
    best = dict(win["a"])

    if not (best["y"] or best["break_type"] or best["rest_type"]):
        nominal = dict(feasible=True, sol=[dict(i=0, tauc=0.0, tauq=0.0, taub=0.0, taur=0.0, y=0,
                                                b45=0, b15=0, b30=0, rho1=0, rho2=0, sigma=0)])
    else:
        nominal = solve_horizon(fd, stop, end, init, best, None, None, rho2_left, ext_left,
                                tl * 4, free)
        s0 = nominal["sol"][0] if nominal["feasible"] and nominal["sol"] else None
        # a charge long enough to hold a break counts as one
        if (s0 is not None and stop in fd["_K"] and best["y"] == 1
                and best["break_type"] in (None, "b15", "b30") and not best["rest_type"]
                and s0["sigma"] == 0):
            if s0["tauc"] >= fd["Tb45"] - 1e-6:
                s0["b45"], best["break_type"] = 1, "b45"
            elif s0["tauc"] >= fd["Tb30"] - 1e-6 and best["break_type"] in (None, "b15"):
                s0["b30"], best["break_type"] = 1, "b30"
    plan = nominal["sol"][0] if nominal["feasible"] and nominal["sol"] else None
    state = {k: getattr(veh, k) for k in ("t_arr", "e_arr", "cd", "sd", "sw", "h", "phi",
                                          "rho2_used", "ext_shift_used")}
    rec = dict(stop=stop, state=state, chosen=action_key(best), tiebreak=tiebreak,
               actions=[dict(s["a"], score=s["score"], std=s["std"], ok=s["ok"], n=s["n"],
                             tauc=s["tauc"], taub=s["taub"]) for s in scored],
               action=best, plan=plan, seconds=time.perf_counter() - t0)
    return best, plan, rec, (nominal["sol"] if nominal["feasible"] and nominal["sol"] else None)


def summary(fd, veh, E_real) -> dict:
    """Outcome of an LA run: duration, missed windows, daily rests and the
    energy charged at each charger."""
    done = (not veh.is_halted) and veh.stop >= fd["N"]
    st, ea = veh.stop_history, veh.e_arr_history
    charged = {}
    for k in range(len(st) - 1):
        c = ea[k + 1] + float(E_real[st[k]]) - ea[k]
        if st[k] in fd["_K"] and c > 1e-3:
            charged[str(st[k])] = c
    return dict(instance=fd["title"], completed=bool(done), halt_reason=veh.halt_reason,
                duration=(veh.t_arr - fd["T_START"]) if done else None,
                misses=len(veh.tw_misses),
                rests=sum(a.get("rest_type") in ("r1", "r2") for a in veh.actions),
                charged=charged)


def run(path, out_dir, workers=8, seed=0, cfg=CONFIG):
    """Drive one route with the LA on its stored realization.  Resumes from
    the decisions already in <instance>.jsonl."""
    fd, D_real, E_real, cv = load(path)
    fd["la_energy_quantile"], fd["la_energy_cv"] = cfg["energy_quantile"], cv
    name = fd["title"]
    rec_path = os.path.join(out_dir, name + ".jsonl")
    warm_path = os.path.join(out_dir, name + ".warm.json")
    veh = Vehicle(fd)
    veh.advance(dict(y=0, break_type=None, rest_type=None), D_real[0], E_real[0], None)
    done = []
    if os.path.exists(rec_path):
        with open(rec_path) as fh:
            done = [json.loads(line) for line in fh if line.strip()]
    for r in done:
        veh.advance(r["action"], D_real[r["stop"]], E_real[r["stop"]], r["plan"])
    prev = None
    if done and os.path.exists(warm_path):
        with open(warm_path) as fh:
            prev = json.load(fh)
    seconds = [r["seconds"] for r in done]
    with ProcessPoolExecutor(max_workers=workers) as pool, open(rec_path, "a") as out:
        while not veh.is_halted and veh.stop < fd["N"]:
            stop = veh.stop
            action, plan, rec, prev = select(fd, stop, veh, pool, cfg, prev, cv, seed)
            seconds.append(rec["seconds"])
            if all(a["score"] >= PEN / 2 for a in rec["actions"]):
                veh.halted_at, veh.halt_reason = stop, "no_feasible_action"
                break
            veh.advance(action, D_real[stop], E_real[stop], plan)
            out.write(json.dumps(rec) + "\n")
            out.flush()
            with open(warm_path, "w") as fh:
                json.dump(prev, fh)
    res = summary(fd, veh, E_real)
    res["decision_seconds"] = seconds
    with open(os.path.join(out_dir, name + ".json"), "w") as fh:
        json.dump(res, fh)
    if os.path.exists(warm_path):
        os.remove(warm_path)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("group", help="base, an OAT tag, pmix or mix")
    ap.add_argument("--split", default=None, choices=["fit", "val", "test"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0, help="scenario seed (-1: unseeded)")
    ap.add_argument("--slice", default="0/1", help="i/n: this process's share of the routes")
    a = ap.parse_args()
    out_dir = paths.la_dir(a.group)
    os.makedirs(out_dir, exist_ok=True)
    i, n = (int(x) for x in a.slice.split("/"))
    for f in paths.route_files(a.group, a.split)[i::n]:
        if os.path.exists(os.path.join(out_dir, paths.name_of(f) + ".json")):
            continue
        r = run(f, out_dir, a.workers, None if a.seed < 0 else a.seed)
        print(f"{r['instance']}: completed={r['completed']} duration={r['duration']}", flush=True)


if __name__ == "__main__":
    main()
