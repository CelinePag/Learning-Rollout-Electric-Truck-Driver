"""The hindsight oracle: the full-route MILP with the realized travel times
known, the benchmark every policy's gap is measured against.

    python -m src.oracle base --split test                       # 2 h per route
    python -m src.oracle pmix --split test --time-limit 600 --cold
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import pyomo.environ as pyo

from . import greedy, paths
from .instances import compute_time_bounds, load
from .milp import add_valid_inequalities, build_model, extract, solve
from .settings import ecr
from .vehicle import curve_of, energy_after_charging, slowest_curve


def _warm_start(m, fd, veh):
    """The greedy schedule's binary decisions as a (partial) MIP start."""
    Es = [fd["Ebar"][r] for r in fd["R"]]

    def segment(e):
        e = max(Es[0], min(e, Es[-1]))
        for j in range(len(Es) - 1):
            if Es[j] <= e <= Es[j + 1] + 1e-9:
                return fd["R"][j + 1]
        return fd["R"][-1]

    phi = 0
    for k, s in enumerate(veh.stop_history):
        a = veh.actions[k] if k < len(veh.actions) else {}
        dur = veh.durations[k] if k < len(veh.durations) else {}
        y, brk, rst = int(a.get("y", 0)), a.get("break_type"), a.get("rest_type")
        x = dict(b45=int(brk == "b45"), b15=int(brk == "b15"), b30=int(brk == "b30"),
                 rho1=int(rst == "r1"), rho2=int(rst == "r2"))
        vals = [(m.x_b45, x["b45"]), (m.x_b15, x["b15"]), (m.x_b30, x["b30"]), (m.rho1, x["rho1"]),
                (m.rho2, x["rho2"]), (m.phi, phi),
                (m.z, int(veh.sd_history[k] > fd["Tdrv_sh1"] + 1e-9))]
        if s in fd["_C"]:
            t = veh.t_arr_history[k]
            vals.append((m.delta, int(t < fd["Wha"][s] - 1e-3 or t > fd["Whf"][s] + 1e-3)))
        if s in fd["_K"]:
            tauc = dur.get("tauc", 0.0)
            ea = veh.e_arr_history[k]
            ed = energy_after_charging(ea, tauc, fd, curve_of(fd, s)) if (y and tauc > 0) else ea
            sigma = 1 if (y and rst) else int(dur.get("sigma", 0))
            vals += [(m.y, y), (m.sigma, sigma), (m.v, int(bool(y or brk or rst)))]
            for var, seg in ((m.mu_a, segment(ea)), (m.mu_d, segment(ed))):
                for r in m.RsegS:
                    var[s, r].set_value(int(r == seg))
        for var, v in vals:
            if s in var:
                var[s].set_value(v)
        if x["b45"] or x["b30"] or x["rho1"] or x["rho2"]:
            phi = 0
        elif x["b15"]:
            phi = 1


def solve_oracle(fd, D_real, E_real=None, cv=0.15, time_limit=7200, mip_gap=0.005, warm=True):
    N = fd["N"]
    od = dict(fd)
    od["D"] = {i: float(D_real[i]) for i in range(N)}
    # hindsight energy follows the realized speed of each leg
    od["E"] = {i: (0.0 if fd["E"].get(i, 0.0) <= 0.0 else
                   fd["km"][i] * ecr(fd["km"][i] / od["D"][i]) if od["D"][i] > 1e-9 else fd["E"][i])
               for i in range(N)}
    od["lb_t"], od["ub_t"] = compute_time_bounds(od["I"], od["C"], od["K"], od["D"], od["S"],
                                                 od["Q"], slowest_curve(od), od["T_hor"],
                                                 t0=od["T_START"])
    m = build_model(od)
    add_valid_inequalities(m, od)
    if warm:
        _warm_start(m, od, greedy.run(fd, D_real, E_real, cv))
    status, res = solve(m, time_limit, mip_gap, warm=warm,
                        options=dict(Heuristics=0.05, MIPFocus=3, Cuts=2))
    obj = None
    if status in ("optimal", "feasible", "maxTimeLimit"):
        try:
            obj = pyo.value(m.obj)
        except Exception:
            obj = None
    if obj is None or obj >= 1e8:
        return dict(feasible=False, status=status)
    try:
        bound = float(res.problem[0].lower_bound)
    except Exception:
        bound = None
    if bound is not None and abs(bound) < 1e18:
        gap = abs(obj - bound) / max(abs(obj), 1e-10)
    else:
        gap = 0.0 if status == "optimal" else math.nan
    sol = extract(m, od)
    return dict(feasible=True, status=status, obj=obj, best_bound=bound, gap=gap,
                arrival=sol[-1]["ta"], misses=int(sum(s["delta"] for s in sol)),
                rests=int(sum(s["rho1"] + s["rho2"] for s in sol)),
                charged={str(s["i"]): s["ed"] - s["ea"] for s in sol
                         if s["i"] in fd["_K"] and s["ed"] - s["ea"] > 1e-3},
                schedule=[{k: s[k] for k in ("i", "ta", "td", "tauc", "taub", "taur")}
                          for s in sol])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("group", help="base, an OAT tag, pmix or mix")
    ap.add_argument("--split", default="test", choices=["fit", "val", "test"])
    ap.add_argument("--time-limit", type=int, default=7200)
    ap.add_argument("--cold", action="store_true", help="no greedy warm start")
    ap.add_argument("--slice", default="0/1")
    a = ap.parse_args()
    out_dir = paths.oracle_dir(a.group)
    os.makedirs(out_dir, exist_ok=True)
    i, n = (int(x) for x in a.slice.split("/"))
    for f in paths.route_files(a.group, a.split)[i::n]:
        out = os.path.join(out_dir, paths.name_of(f) + ".json")
        if os.path.exists(out):
            continue
        fd, D, E, cv = load(f)
        t0 = time.perf_counter()
        r = solve_oracle(fd, D, E, cv, a.time_limit, warm=not a.cold)
        r.update(instance=fd["title"], seconds=time.perf_counter() - t0)
        with open(out, "w") as fh:
            json.dump(r, fh)
        print(f"{fd['title']}: obj={r.get('obj')} gap={r.get('gap')}", flush=True)


if __name__ == "__main__":
    main()
