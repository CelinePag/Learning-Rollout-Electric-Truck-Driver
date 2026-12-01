"""The learned policy and the loop that drives it.

At a stop the policy takes, among the actions allowed by a rule-based safety
filter, the one with the lowest predicted regret that is predicted feasible,
and charges for the predicted duration clipped between the energy needed to
reach the next charger and a full battery.  The filter removes an action if a
driving-time limit or the 15 h spread would be exceeded when the next leg is
driven at the 0.99 quantile of the travel times, or if another action is
mandatory.  Features are computed at nominal travel times.
"""
from __future__ import annotations

import numpy as np

from . import models
from .features import Precomp, action_features, action_key, state_features
from .rules import action_min_dwell, action_passes, compute_flags, enumerate_actions
from .vehicle import Vehicle, energy_after_charging, norm, time_to_full

BETA = 0.5          # h per missed window


class Student:
    """The learned policy behind the safety filter."""

    def __init__(self, tag, guard_q=0.99, safe=True, pay_mseq=True):
        m = models.meta(tag)
        self.model = models.load(tag)
        self.state_names = m["features"][:m["n_state"]]
        self.action_names = m["features"][m["n_state"]:]
        self.guard_q = guard_q
        self.safe = safe            # False: no filter, only the feasibility model
        self.pay_mseq = pay_mseq    # a charge before a rest leaves the bay (as in the MILP)

    def predict(self, rows):
        return self.model.predict(rows)

    def scores(self, rows):
        cost, feas = self.predict(rows)
        return np.asarray(cost, dtype=float) + 1e6 * (np.asarray(feas, dtype=float) < 0.5)

    def candidates(self, fd, pre, stop, veh, cv):
        """(allowed actions, their feature rows, flags at the guard quantile)."""
        acts = enumerate_actions(stop, veh, fd)
        sf, _ = state_features(fd, pre, stop, veh, cv)
        flags = compute_flags(fd, stop, veh, cv, self.guard_q)
        legal = acts
        if self.safe:
            legal = [a for a in acts if action_passes(fd, stop, veh, a, flags)]
            if legal:
                # the spread must also hold the least charge the next leg needs
                need = (charge_needed(fd, pre.curve(fd, stop), veh.e_arr, flags)
                        if any(a["y"] for a in legal) else 0.0)
                fits = [a for a in legal if (r := spread_room(fd, stop, a, flags)) is None
                        or r >= (need if a["y"] else 0.0) - 1e-9]
                legal = fits or legal
            legal = legal or acts
        sv = [sf[n] for n in self.state_names]
        rows = np.array([sv + [af[n] for n in self.action_names]
                         for af in (action_features(fd, sf, a) for a in legal)], dtype=np.float32)
        return legal, rows, flags

    def charge_hours(self, fd, pre, stop, veh, act, flags, raw):
        """Predicted charging duration, clipped to what is physically useful."""
        if not act["y"]:
            return 0.0
        curve = pre.curve(fd, stop)
        hi = time_to_full(veh.e_arr, fd, curve)
        if not self.safe:
            return min(max(raw, 0.0), hi)
        lo = charge_needed(fd, curve, veh.e_arr, flags)
        room = spread_room(fd, stop, act, flags)
        if room is not None and room < hi:
            hi = room
        return min(max(raw, lo), max(hi, lo))


def charge_needed(fd, curve, e_arr, flags):
    """Charging hours so that the next charger is reached at the guard quantile."""
    deficit = float(flags["e_needed"]) - (e_arr - fd["Emin"])
    if deficit <= 0:
        return 0.0
    lo, hi = 0.0, time_to_full(e_arr, fd, curve)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if energy_after_charging(e_arr, mid, fd, curve) < e_arr + deficit:
            lo = mid
        else:
            hi = mid
    return hi


def spread_room(fd, stop, action, flags):
    """Hours of charging the 15 h spread still allows (None for a rest)."""
    brk, rst = norm(action.get("break_type")), norm(action.get("rest_type"))
    if rst:
        return None
    overhead = 0.0
    if stop in fd["_K"]:
        overhead = fd["M_stop"].get(stop, 0.0) if (action.get("y") or brk) else 0.0
    elif stop in fd["_L"] and brk:
        overhead = fd["M_lay"].get(stop, 0.0)
    return (flags["Tspr2"] - flags["h_state"] - action_min_dwell(fd, stop, action)
            - overhead - flags["D_next_wc"])


def plan(fd, stop, action, tauc, pay_mseq):
    """Durations of an action: a break during a charge only lasts what the
    charge does not cover."""
    is_cs = stop in fd["_K"]
    y = int(action.get("y", 0))
    brk, rst = norm(action.get("break_type")), norm(action.get("rest_type"))
    bmin = {"b45": fd["Tb45"], "b15": fd["Tb15"], "b30": fd["Tb30"]}.get(brk, 0.0)
    if is_cs and y:
        taub = max(0.0, bmin - tauc)
    else:
        tauc, taub = 0.0, bmin
    taur = fd["Tr1"] if rst == "r1" else fd["Tr2"] if rst == "r2" else 0.0
    return dict(taub=taub, tauc=tauc, taur=taur,
                tauq=fd["Q"].get(stop, 0.0) * y if is_cs else 0.0,
                b45=int(brk == "b45"), b15=int(brk == "b15"), b30=int(brk == "b30"),
                rho1=int(rst == "r1"), rho2=int(rst == "r2"), y=y,
                sigma=int(bool(pay_mseq) and is_cs and y == 1 and rst is not None))


class ForceFirst:
    """Execute the action `key` at the first decision, then the student."""

    def __init__(self, key):
        self.key, self.used = key, False

    def choose(self, fd, pre, veh, legal, rows, score, flags):
        if self.used:
            return int(np.argmin(score))
        self.used = True
        for j, a in enumerate(legal):
            if action_key(a) == self.key:
                return j
        raise ValueError(f"{self.key} not allowed at stop {veh.stop}")


def summary(fd, veh, n_dec, changed, E=None):
    done = (not veh.is_halted) and veh.stop >= fd["N"]
    dur = veh.t_arr - fd["T_START"]
    rests = [norm(a.get("rest_type")) for a in veh.actions]
    out = dict(failed=not done, halt_reason=veh.halt_reason,
               duration=dur if done else None,
               cost=dur + BETA * len(veh.tw_misses) if done else None,
               misses=len(veh.tw_misses), rests=sum(r is not None for r in rests),
               charges=sum(int(a.get("y", 0)) for a in veh.actions),
               decisions=n_dec, changed=changed)
    if E is not None:           # energy charged at each charger (kWh)
        st, ea = veh.stop_history, veh.e_arr_history
        out["charged"] = {str(st[k]): ea[k + 1] + E[st[k]] - ea[k] for k in range(len(st) - 1)
                          if st[k] in fd["_K"] and ea[k + 1] + E[st[k]] - ea[k] > 1e-3}
    return out


def drive(student, fd, cv, jobs, pre=None, start=None, on_decision=None, charged=False,
          vehicles=False):
    """Drive len(jobs) trucks to the destination in lockstep, one stop per tick.

    jobs: [(chooser, draw)]; a chooser picks the index of the action to execute
    among the student's allowed actions (None: the student's own choice); a
    draw is {"D": {leg: h}, "E": {leg: kWh}}.  `start`: vehicles to continue
    from (copies of a truck mid-route) instead of the departure.  Returns the
    run summaries (and the trucks, with vehicles=True).
    """
    pre = pre or Precomp(fd)
    N = fd["N"]
    vehs = list(start) if start is not None else [Vehicle(fd) for _ in jobs]
    n_dec, changed = [0] * len(jobs), [0] * len(jobs)
    live = [i for i, v in enumerate(vehs) if not v.is_halted and v.stop < N]
    while live:
        built = [student.candidates(fd, pre, vehs[i].stop, vehs[i], cv) for i in live]
        score_all = student.scores(np.vstack([b[1] for b in built]))
        picks, o = [], 0
        for i, (legal, rows, flags) in zip(live, built):
            sc = score_all[o:o + len(legal)]
            o += len(legal)
            j0 = int(np.argmin(sc))
            ch = jobs[i][0]
            j = j0 if ch is None else int(ch.choose(fd, pre, vehs[i], legal, rows, sc, flags))
            if on_decision is not None:
                on_decision(i, vehs[i], legal, rows, sc, flags, j)
            changed[i] += int(j != j0)
            n_dec[i] += 1
            picks.append((i, legal[j], rows[j:j + 1], flags))
        charging = [k for k, p in enumerate(picks) if p[1]["y"] == 1]
        raw = {}
        if charging:
            vals = student.model.predict_tauc(np.vstack([picks[k][2] for k in charging]))
            raw = {k: float(x) for k, x in zip(charging, vals)}
        for k, (i, act, _row, flags) in enumerate(picks):
            v = vehs[i]
            s = v.stop
            tc = student.charge_hours(fd, pre, s, v, act, flags, raw.get(k, 0.0))
            draw = jobs[i][1]
            v.advance(act, draw["D"][s], draw["E"][s], plan(fd, s, act, tc, student.pay_mseq))
        live = [i for i in live if not vehs[i].is_halted and vehs[i].stop < N]
    out = [summary(fd, v, n_dec[i], changed[i], jobs[i][1]["E"] if charged else None)
           for i, v in enumerate(vehs)]
    return (out, vehs) if vehicles else out
