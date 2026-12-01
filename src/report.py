"""Tables 1 and 2 of the paper and the numbers quoted in its text, from the
stored runs.

Gaps are to the oracle on the stored realization: with a penalty of 0.5 h per
missed window, and in route duration only; differences are paired by route,
mean +- one standard error.  Table 1 compares all policies on the test routes
on which every one of them completes; in Table 2, a policy is averaged over
the routes on which it completes.

    python -m src.report
"""
from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

import numpy as np

from . import paths
from .features import charger_kw
from .instances import load

BETA, T0 = 0.5, 8.0
TABLE1 = [("Greedy heuristic", "test_greedy"), ("Network", "test_net"),
          ("Network, expert iteration", "test_net_exit2")]
TABLE2 = [("Greedy heuristic", "mixed_greedy"), ("Network, single-power routes", "mixed_netA"),
          ("Network, mixed-power routes", "mixed_netB"), ("  expert iteration", "mixed_netB_exit2")]


def _read(kind, group, name):
    p = os.path.join(paths.RUNS, kind, group, name + ".json")
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return json.load(fh)


def _results(name):
    p = os.path.join(paths.RESULTS, name + ".jsonl")
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return {r["instance"]: r for r in (json.loads(line) for line in fh if line.strip())}


def gaps(duration, misses, orc):
    """(gap in duration, gap with window penalty) in % of the oracle."""
    d = orc["arrival"] - T0
    pen = orc["obj"] - orc["arrival"]
    return 100 * (duration - d) / d, 100 * (duration + BETA * misses - d - pen) / (d + pen)


def ms(x):
    x = np.asarray(x, dtype=float)
    return x.mean(), (x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0)


def references(group, names, max_oracle_gap=None):
    """Oracle and LA per route; routes with a usable oracle and a complete LA run."""
    ref = {}
    for n in names:
        o = _read("oracle", group(n), n)
        la = _read("la", group(n), n)
        if o is None or not o.get("feasible") or la is None or not la["completed"]:
            continue
        if max_oracle_gap is not None and (o.get("gap") or 0) > max_oracle_gap:
            continue
        ref[n] = dict(oracle=o, la=la)
    return ref


def per_route(rec, v, orc):
    """Gaps, misses, rests and counts of variant v of one route's record."""
    x = rec["res"][v][0]
    if x["failed"]:
        return None
    g = gaps(x["duration"], x["misses"], orc)
    return dict(gap=g[0], pen=g[1], misses=x["misses"], rests=x["rests"],
                changed=x["changed"], decisions=x["decisions"], decisive=x.get("decisive", 0))


def policy_rows(name, ref):
    """{variant: {route: row}} of a result file, routes that break a rule left out."""
    data = _results(name)
    if data is None:
        return None
    out = defaultdict(dict)
    for n in ref:
        rec = data.get(n)
        if rec is None:
            continue
        for v, var in enumerate(rec["variants"]):
            row = per_route(rec, v, ref[n]["oracle"])
            if row is not None:
                out[var][n] = row
    return dict(out), data


def time_per_stop(data, rows, var, routes):
    """Mean over all stops and maximum of the decision time."""
    pol = np.mean([data[n]["policy_seconds_per_decision"] for n in routes])
    if var == "policy":
        return "<1 ms" if pol < 1e-3 else f"{1000 * pol:.1f} ms"
    ro = [s for n in routes for s in data[n].get("rollout_seconds", [])]
    dec = sum(rows[n]["decisions"] for n in routes)
    return f"{sum(ro) / max(dec, 1) + pol:.1f} s / {max(ro, default=0):.0f} s"


def table1(ref, visits):
    pols = [(lab, name, policy_rows(name, ref)) for lab, name in TABLE1]
    pols = [(lab, name, r[0], r[1]) for lab, name, r in pols if r is not None]
    routes = set(ref)
    for _lab, _name, rows, _data in pols:
        for var in rows:
            routes &= set(rows[var])
    routes = sorted(routes)
    print(f"\nTable 1: {len(routes)} test routes on which every policy completes "
          f"({sum(visits[n] for n in routes)} customer visits)")
    print(f"{'policy':30s} {'gap':>6s} {'dur.':>6s} {'vs LA (pp)':>15s} {'missed':>7s} "
          f"{'rests>LA':>8s}  time per stop")
    la = {n: gaps(ref[n]["la"]["duration"], ref[n]["la"]["misses"], ref[n]["oracle"])
          for n in routes}
    la_s = [s for n in routes for s in ref[n]["la"].get("decision_seconds") or []]
    print(f"{'LA':30s} {np.mean([la[n][1] for n in routes]):6.2f} "
          f"{np.mean([la[n][0] for n in routes]):6.2f} {'':15s} "
          f"{sum(ref[n]['la']['misses'] for n in routes):7d} {'':8s}  "
          + (f"{np.mean(la_s):.0f} s / {max(la_s) / 60:.0f} min" if la_s else ""))
    out = {}
    for lab, name, rows, data in pols:
        for var in ("policy", "rollout"):
            if var not in rows:
                continue
            sub = {n: rows[var][n] for n in routes}
            m, se = ms([sub[n]["pen"] - la[n][1] for n in routes])
            more = sum(sub[n]["rests"] > ref[n]["la"]["rests"] for n in routes)
            t = time_per_stop(data, sub, var, routes)
            label = lab if var == "policy" else "  + rollout"
            print(f"{label:30s} {np.mean([x['pen'] for x in sub.values()]):6.2f} "
                  f"{np.mean([x['gap'] for x in sub.values()]):6.2f} {m:+7.2f} +- {se:4.2f} "
                  f"{sum(x['misses'] for x in sub.values()):7d} {more:8d}  {t}")
            out[(name, var)] = sub
    return out, routes


def paired(a, b, label):
    common = sorted(set(a) & set(b))
    m, se = ms([a[n]["pen"] - b[n]["pen"] for n in common])
    print(f"  {label}: {m:+.2f} +- {se:.2f} pp ({len(common)} routes)")


def labeled_stops(name):
    n = 0
    for f in glob.glob(os.path.join(paths.LABELS, name, "*.npz")):
        n += sum(min(len(r["keys"]), 4) >= 2 for r in np.load(f, allow_pickle=True)["recs"])
    return n


def text_base(rows, routes, ref):
    """The numbers of Sections 4.1 and 5.2."""
    print("\nIn the text:")
    p = os.path.join(paths.DATASETS, "base.npz")
    if os.path.exists(p):
        z = np.load(p)
        fit = np.isin(z["seed"], list(paths.FIT))
        dec = z["instance_ix"][fit].astype(np.int64) * 100_000 + z["stop"][fit]
        print(f"  training data: {fit.sum()} state-action pairs from {len(np.unique(dec))} "
              f"LA decisions on the training routes")
    nf = _results("nofilter_net")
    if nf:
        res = [r["res"][0][0] for n, r in nf.items() if n in ref]
        k = sum(x["failed"] for x in res)
        print(f"  network without the safety filter: {k} of {len(res)} test runs "
              f"({100 * k / len(res):.0f} %) break a limit")
    if ("test_net", "policy") in rows and ("test_net", "rollout") in rows:
        a, b = rows[("test_net", "policy")], rows[("test_net", "rollout")]
        dec = sum(a[n]["decisions"] for n in routes)
        print(f"  rollout of the network: decisive at {100 * sum(a[n]['decisive'] for n in routes) / dec:.0f} % "
              f"of the stops, changes the action at "
              f"{100 * sum(b[n]['changed'] for n in routes) / sum(b[n]['decisions'] for n in routes):.1f} % "
              f"of all stops")
    for r in ("exit_r1", "exit_r2"):
        if os.path.isdir(os.path.join(paths.LABELS, r)):
            print(f"  expert iteration, labeled stops of {r}: {labeled_stops(r)}")
    if ("test_net_exit2", "policy") in rows and ("test_net", "policy") in rows:
        paired(rows[("test_net_exit2", "policy")], rows[("test_net", "policy")],
               "network after expert iteration vs before")


def every_stop():
    """Validation routes: the rollout at every stop against the decisive stops only."""
    dec, ev = _results("val_net"), _results("val_net_every")
    if dec is None or ev is None:
        return
    names = [paths.name_of(f) for f in paths.route_files("base", "val")]
    ref = references(lambda n: "base", names)
    routes = [n for n in ref if n in dec and n in ev
              and not dec[n]["res"][1][0]["failed"] and not ev[n]["res"][1][0]["failed"]]
    a = {n: per_route(dec[n], 1, ref[n]["oracle"]) for n in routes}
    b = {n: per_route(ev[n], 1, ref[n]["oracle"]) for n in routes}

    def secs(data):
        return sum(sum(data[n].get("rollout_seconds", [])) for n in routes)
    m, se = ms([b[n]["pen"] - a[n]["pen"] for n in routes])
    more = [sum(x[n]["rests"] > ref[n]["la"]["rests"] for n in routes) for x in (a, b)]
    la = np.mean([gaps(ref[n]["la"]["duration"], ref[n]["la"]["misses"], ref[n]["oracle"])[1]
                  for n in routes])
    print(f"\nValidation routes ({len(routes)}): rollout of the network at the decisive stops "
          f"{np.mean([a[n]['pen'] for n in routes]):.2f} %, at every stop "
          f"{np.mean([b[n]['pen'] for n in routes]):.2f} % (LA {la:.2f} %)")
    print(f"  every stop - decisive stops: {m:+.2f} +- {se:.2f} pp, {secs(ev) / secs(dec):.1f} "
          f"times the time; routes with more daily rests than the LA {more[0]} vs {more[1]}")


def energy_shares(group, mixed_files):
    """Share of the charged energy taken at each charger power, on the routes
    with an LA run."""
    tot = defaultdict(lambda: defaultdict(float))
    res = {name: _results(name) for _lab, name in TABLE2}
    for path in mixed_files:
        n = paths.name_of(path)
        la = _read("la", group(n), n)
        if la is None:
            continue
        fd, *_ = load(path)
        kw = {k: int(round(charger_kw(fd, k))) for k in fd["K"]}
        sources = [("Oracle", (_read("oracle", group(n), n) or {}).get("charged", {})),
                   ("LA", la["charged"])]
        for lab, name in TABLE2:
            rec = (res[name] or {}).get(n)
            if rec:
                for v, var in enumerate(rec["variants"]):
                    sources.append((lab.strip() + (" + rollout" if var == "rollout" else ""),
                                    rec["res"][v][0].get("charged", {})))
        for lab, ch in sources:
            for s, e in ch.items():
                tot[lab][kw[int(s)]] += e
    return tot


def table2():
    mixed_files = paths.route_files("pmix", "test") + paths.route_files("mix", "test")
    group = lambda n: "pmix" if n.endswith("__pmix") else "mix"   # noqa: E731
    ref = references(group, [paths.name_of(f) for f in mixed_files], max_oracle_gap=0.01)
    if not ref:
        return
    shares = energy_shares(group, mixed_files)

    def share(lab):
        c = shares.get(lab, {})
        s = sum(c.values()) or 1.0
        return "".join(f"{100 * c.get(k, 0) / s:6.0f}" for k in (150, 350, 700, 1000))
    print(f"\nTable 2: mixed charger powers, {len(ref)} test routes with an oracle within 1 %")
    print(f"{'policy':34s} {'gap':>6s}   energy charged at 150 / 350 / 700 / 1000 kW (%)")
    la = {n: gaps(r["la"]["duration"], r["la"]["misses"], r["oracle"])[1] for n, r in ref.items()}
    print(f"{'Oracle':34s} {0:6.2f}   {share('Oracle')}")
    print(f"{'LA':34s} {np.mean(list(la.values())):6.2f}   {share('LA')}")
    rows = {}
    for lab, name in TABLE2:
        r = policy_rows(name, ref)
        if r is None:
            continue
        for var in ("policy", "rollout"):
            if var not in r[0]:
                continue
            sub = r[0][var]
            rows[(name, var)] = sub
            key = lab.strip() + (" + rollout" if var == "rollout" else "")
            label = lab if var == "policy" else lab[:len(lab) - len(lab.lstrip())] + "  + rollout"
            broken = len(ref) - len(sub)
            print(f"{label:34s} {np.mean([x['pen'] for x in sub.values()]):6.2f}   {share(key)}"
                  + (f"   ({broken} routes break a rule)" if broken else ""))
    for name in ("mixed_netB", "mixed_netB_exit2"):
        if (name, "rollout") in rows:
            lab = {n: {"pen": la[n]} for n in ref}
            paired(rows[(name, "rollout")], lab, f"{name} + rollout vs LA")
    for r in ("exitB_r1", "exitB_r2"):
        if os.path.isdir(os.path.join(paths.LABELS, r)):
            print(f"  expert iteration on mixed routes, labeled stops of {r}: {labeled_stops(r)}")


def main():
    files = paths.route_files("base", "test")
    visits = {paths.name_of(f): len(load(f)[0]["C"]) for f in files}
    ref = references(lambda n: "base", list(visits))
    rows, routes = table1(ref, visits)
    text_base(rows, routes, ref)
    every_stop()
    table2()


if __name__ == "__main__":
    main()
