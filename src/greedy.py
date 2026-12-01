"""Greedy heuristic: a driver without planning tools.

Stops only when forced: a daily rest when the shift or the spread would run
out on the next leg, a break when continuous driving would, a charge when the
battery would not reach the next charger.  Every charge goes to full, and at a
charging stop the truck stays at the bay until any break is complete.  The
greedy and its rollout are driven by evaluate.py (model "greedy").
"""
from __future__ import annotations

from .rules import compute_flags, energy_to_next_cs
from .vehicle import Vehicle, curve_of, time_to_full

GUARD_Q, BUFFER = 0.95, 0.10       # travel-time quantile of the checks, energy buffer
T_MIN_CHARGE = 0.25


def durations(fd, stop, action, state) -> dict:
    """Plan of an action: charge to full; a charge with a break lasts
    max(charge, break); a charge before a rest is sequential."""
    is_cs = stop in fd["_K"]
    y = int(action.get("y", 0) or 0)
    brk, rst = action.get("break_type"), action.get("rest_type")
    bmin = {"b45": fd["Tb45"], "b15": fd["Tb15"], "b30": fd["Tb30"]}.get(brk, 0.0)
    taur = fd["Tr2"] if rst == "r2" else fd["Tr1"] if rst == "r1" else 0.0
    tauq = fd["Q"].get(stop, 0.0) * y if is_cs else 0.0
    sigma, tauc, taub = 0, 0.0, bmin
    if is_cs and y:
        tauc = time_to_full(state.e_arr, fd, curve_of(fd, stop))
        if rst in ("r1", "r2"):
            sigma, taub = 1, 0.0
        elif brk in ("b45", "b15", "b30"):
            taub = 0.0 if tauc >= bmin - 1e-9 else bmin - tauc
        else:
            taub = 0.0
    return dict(taub=taub, tauc=tauc, taur=taur, tauq=tauq, sigma=sigma, y=y,
                b45=int(brk == "b45"), b15=int(brk == "b15"), b30=int(brk == "b30"),
                rho1=int(rst == "r1"), rho2=int(rst == "r2"))


def decide(fd, stop, state, cv, q=GUARD_Q, buffer=BUFFER) -> dict:
    K, C, L = fd["_K"], fd["_C"], fd["_L"]
    is_cs, is_lay = stop in K, stop in L
    Emin, usable = fd["Emin"], fd["Ecap"] - fd["Emin"]
    phi = state.phi
    flags = compute_flags(fd, stop, state, cv, q)
    must_rest = flags["must_rest"]
    must_break = flags["must_reset_cd"] and not must_rest
    must_charge = flags["must_charge"] or (
        is_cs and state.e_arr - flags["e_needed"] < Emin + buffer * usable)
    tauc_full = time_to_full(state.e_arr, fd, curve_of(fd, stop)) if is_cs else 0.0
    can_charge = is_cs and tauc_full >= T_MIN_CHARGE - 1e-9
    qmax = 0.8 * max(fd["Q"].values()) if fd["Q"] else float("inf")
    avoid_queue = is_cs and fd["Q"].get(stop, 0.0) > qmax and not must_charge

    y, brk, rst = 0, None, None
    next_rest = "r2" if state.rho2_used < int(fd["rho_bar"]) else "r1"
    if must_rest:
        rst = next_rest
        y = int(can_charge and not avoid_queue)
    elif must_break:
        brk = "b30" if phi == 1 else "b45"
        y = int(can_charge and not avoid_queue)
    elif must_charge and is_cs and can_charge:
        y, brk = 1, ("b30" if phi == 1 else "b45")

    def dwell(y_, brk_, rest_here):
        """On-duty time at this stop before a rest could start."""
        d = durations(fd, stop, dict(y=y_, break_type=None if rest_here else brk_,
                                     rest_type="r1" if rest_here else None), state)
        o = d["tauq"] + d["tauc"] + d["taub"] + d["sigma"] * fd["M_seq"].get(stop, 0.0)
        if is_cs and (y_ or brk_ or rest_here):
            o += fd["M_stop"].get(stop, 0.0)
        if is_lay and (brk_ or rest_here):
            o += fd["M_lay"].get(stop, 0.0)
        if stop in C:
            o += fd["S"].get(stop, 0.0)
        return o

    def forced_dwell(s):
        """Time the next stop takes before a rest could start there."""
        if s >= fd["N"]:
            return 0.0
        if s in C:
            return fd["S"].get(s, 0.0)
        if s in L:
            return fd["M_lay"].get(s, 0.0)
        if s not in K:
            return 0.0
        o = fd["M_stop"].get(s, 0.0)
        soc = state.e_arr - flags["e_needed"]
        if soc - energy_to_next_cs(fd, s, cv, q) < Emin + buffer * usable:
            o += (fd["Q"].get(s, 0.0) + time_to_full(soc, fd, curve_of(fd, s))
                  + fd["M_seq"].get(s, 0.0))
        return o

    cap = lambda r: flags["Tspr2"] if r == "r2" else fd["Tspr1"]     # noqa: E731
    # rest here if a rest at the next stop could no longer start within the spread
    if rst is None and (state.h + dwell(y, brk, False) + flags["D_next_wc"]
                        + forced_dwell(stop + 1) > cap(next_rest) + 1e-9):
        rst, brk = next_rest, None
    # defer an optional charge that would push the rest past its cap
    if rst is not None and y and not must_charge:
        if (state.h + dwell(y, None, True) > cap(rst) + 1e-9
                and state.h + dwell(0, None, True) <= cap(rst) + 1e-9):
            y = 0
    if not is_cs:
        y = 0
    if brk == "b30" and phi == 0:
        brk = "b45"
    if brk == "b15" and phi == 1:
        brk = "b30"
    return dict(y=y, break_type=brk, rest_type=rst)


def run(fd, D_real, E_real, cv, q=GUARD_Q, buffer=BUFFER) -> Vehicle:
    """The greedy schedule on one realization, the oracle's MIP start.  It
    stops at the first stop where a rule, including the spread before a rest,
    would break, so the start is a legal prefix."""
    veh = Vehicle(fd, strict_spread=True)
    for stop in range(fd["N"]):
        a = decide(fd, stop, veh, cv, q, buffer)
        veh.advance(a, D_real[stop], E_real[stop], durations(fd, stop, a, veh))
        if veh.is_halted:
            break
    return veh


def nominal_arrivals(fd) -> list[float]:
    """Arrival times of the greedy schedule at nominal travel times."""
    veh = Vehicle(fd)
    for stop in range(fd["N"]):
        a = decide(fd, stop, veh, 0.0, None, 0.0)
        veh.advance(a, fd["D"].get(stop, 0.0), fd["E"].get(stop, 0.0), durations(fd, stop, a, veh))
    return list(veh.t_arr_history)
