"""Figure 2 of the paper: the schedules of the oracle, the LA, the network and
its rollout on one test route, on its stored realization.

The oracle's schedule is read from its run, the LA's is replayed from its
decision records, and the network and its rollout are driven again.

    python -m src.figure                      # RlongCmediumTmedium_25, model net
    python -m src.figure --route RshortCfewTnone_22 --model net
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from . import paths
from .instances import load
from .policy import Student, drive
from .report import gaps
from .rollout import Rollout, realised
from .vehicle import Vehicle

COL = dict(drive="#D0D0D0", charge="#0072B2", brk="#E69F00", rest="#3A3A3A", service="#009E73",
           window="#009E73", miss="#D55E00")


def _row(name, fd, stops, orc, changed=()):
    """Mark the customer visits outside their windows; gap of the schedule."""
    T0 = fd["T_START"]
    miss = 0
    for s in stops:
        s["cust"] = s["stop"] in fd["_C"]
        t = s["ta"] + T0
        s["miss"] = bool(s["cust"] and (t < fd["Wha"][s["stop"]] - 1e-3
                                        or t > fd["Whf"][s["stop"]] + 1e-3))
        miss += int(s["miss"])
    arrival = stops[-1]["ta"]
    return dict(name=name, stops=stops, arrival=arrival, misses=miss,
                gap=gaps(arrival, miss, orc)[1], changed=list(changed))


def _vehicle_stops(fd, veh):
    T0 = fd["T_START"]
    out = [dict(stop=k, ta=veh.t_arr_history[k] - T0, td=veh.td_list[k] - T0, **{
        x: float(veh.durations[k][x]) for x in ("tauc", "taub", "taur")})
        for k in range(len(veh.td_list))]
    out.append(dict(stop=len(veh.td_list), ta=veh.t_arr - T0, td=veh.t_arr - T0,
                    tauc=0.0, taub=0.0, taur=0.0))
    return out


def schedules(route, model):
    path = [f for f in paths.route_files("base") if paths.name_of(f) == route][0]
    fd, D, E, cv = load(path)
    T0 = fd["T_START"]
    with open(os.path.join(paths.oracle_dir("base"), route + ".json")) as fh:
        orc = json.load(fh)
    rows = [_row("Oracle", fd, [dict(stop=s["i"], ta=s["ta"] - T0, td=s["td"] - T0, tauc=s["tauc"],
                                     taub=s["taub"], taur=s["taur"]) for s in orc["schedule"]], orc)]
    # the LA, replayed from its decisions
    veh = Vehicle(fd)
    veh.advance(dict(y=0, break_type=None, rest_type=None), D[0], E[0], None)
    with open(os.path.join(paths.la_dir("base"), route + ".jsonl")) as fh:
        for rec in (json.loads(line) for line in fh if line.strip()):
            veh.advance(rec["action"], D[rec["stop"]], E[rec["stop"]], rec["plan"])
    rows.append(_row("LA", fd, _vehicle_stops(fd, veh), orc))
    st = Student(model)
    for name, roll in (("Network", False), ("Network + rollout", True)):
        rec = []
        ch = None
        if roll:
            ch = Rollout(st, record=rec)
            ch.route, ch.cv = route, cv
        (res,), (v,) = drive(st, fd, cv, [(ch, realised(D, E))], vehicles=True)
        rows.append(_row(name, fd, _vehicle_stops(fd, v), orc,
                         [r["stop"] for r in rec if r["choice"] != 0]))
    return fd, rows


def draw(fd, rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "font.size": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.0, "pdf.fonttype": 42})
    T0, n = fd["T_START"], len(rows)
    fig, ax = plt.subplots(figsize=(4.8, 0.34 * n + 0.72))
    xmax = max(r["arrival"] for r in rows)
    for c in fd["C"]:
        ax.axvspan(fd["Wha"][c] - T0, fd["Whf"][c] - T0, color=COL["window"], alpha=0.13, lw=0,
                   zorder=0)
    for y, r in zip(range(n - 1, -1, -1), rows):
        ax.barh(y, r["arrival"], height=0.16, color=COL["drive"], lw=0, zorder=1)
        for s in r["stops"]:
            if s["td"] - s["ta"] <= 1e-4:
                continue
            t = s["ta"]
            if s["cust"]:                       # service starts on arrival, before a rest there
                sv = fd["S"].get(s["stop"], 0.0)
                ax.barh(y, sv, left=t, height=0.46, color=COL["service"], lw=0, zorder=3)
                t += sv
            c = (COL["rest"] if s["taur"] > 0.5 else COL["charge"] if s["tauc"] > 1e-6
                 else COL["brk"] if s["taub"] > 1e-6 else None)
            if c is None or s["td"] <= t + 1e-4:
                continue
            ax.barh(y, s["td"] - t, left=t, height=0.46, color=c, lw=0, zorder=2)
            if s["taur"] > 0.5:                 # 9 h (reduced) or 11 h (regular)
                ax.text(t + s["taur"] / 2, y, f"{s['taur']:.0f} h", ha="center", va="center",
                        fontsize=5.6, color="white", zorder=5)
        for s in r["stops"]:
            if s["miss"]:
                ax.plot(s["ta"], y + 0.36, marker="x", ms=4.2, mew=1.1, color=COL["miss"],
                        zorder=4, ls="none")
        ta = {s["stop"]: s["ta"] for s in r["stops"]}
        for k in r["changed"]:
            ax.plot(ta[k], y - 0.36, marker="^", ms=3.2, color="#000000", zorder=4, ls="none")
        lab = f"gap {r['gap']:.2f}%, " + (f"{r['misses']} missed" if r["misses"] else "no miss")
        ax.text(-2.0, y + 0.13, r["name"], va="center", ha="right", fontsize=8, color="#111111")
        ax.text(-2.0, y - 0.22, lab, va="center", ha="right", fontsize=6.5, color="#444444")
    ax.set_yticks([])
    ax.set_ylim(-0.7, n - 0.4)
    ax.set_xlim(0, xmax + 1)
    ax.set_xticks(np.arange(0, xmax + 1, 12 if xmax <= 130 else 24))
    ax.set_xlabel("Hours since departure")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    handles = [Patch(color=COL["drive"], label="Driving"),
               Patch(color=COL["charge"], label="Charging"),
               Patch(color=COL["brk"], label="Break"), Patch(color=COL["rest"], label="Daily rest"),
               Patch(color=COL["service"], label="Customer service"),
               Patch(color=COL["window"], alpha=0.13, label="Time window"),
               Line2D([], [], marker="x", ls="none", color=COL["miss"], mew=1.1, ms=4.2,
                      label="Missed window"),
               Line2D([], [], marker="^", ls="none", color="#000000", ms=3.2,
                      label="Changed by the rollout")]
    ax.legend(handles=handles, ncol=4, loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False,
              fontsize=7, handlelength=1.2, columnspacing=1.0, handletextpad=0.4,
              borderaxespad=0.2)
    fig.tight_layout(pad=0.2)
    fig.subplots_adjust(left=0.21, right=0.99)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=300)
    print(f"wrote {out}.pdf and .png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", default="RlongCmediumTmedium_25")
    ap.add_argument("--model", default="net")
    a = ap.parse_args()
    fd, rows = schedules(a.route, a.model)
    for r in rows:
        print(f"{r['name']:18s} {r['arrival']:7.2f} h  gap {r['gap']:.2f} %  {r['misses']} missed"
              + (f"  {len(r['changed'])} actions changed by the rollout" if r["changed"] else ""))
    draw(fd, rows, os.path.join(paths.FIGURES, "fig_schedule"))


if __name__ == "__main__":
    main()
