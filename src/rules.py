"""Actions available at a stop and the one-step feasibility checks.

The checks look at the next leg only: at travel-time quantile q (None = nominal
travel times) would the driver exceed 4.5 h of continuous driving, the daily
driving limit or the 15 h spread, and does the battery reach the next charger?
"""
from __future__ import annotations

from .settings import V_NOM, ecr, xi_quantile


def enumerate_actions(stop: int, state, fd: dict) -> list[dict]:
    """Every (charge, break, rest) combination allowed at `stop`.  A break and
    a rest exclude each other, b30 needs a pending b15, r2 needs budget left."""
    is_cs = stop in fd["_K"]
    breaks = [None, "b45", "b15"] + (["b30"] if state.phi == 1 else [])
    rests = [None, "r1"] + (["r2"] if state.rho2_used < int(fd["rho_bar"]) else [])
    out = []
    for brk in breaks:
        for rst in rests:
            if brk and rst:
                continue
            for y in ((0, 1) if is_cs else (0,)):
                out.append(dict(y=y, break_type=brk, rest_type=rst))
    return out


def find_horizon_end_stop(fd: dict, start: int, horizon_h: float, state=None):
    """(end stop, forced rests) of a window holding `horizon_h` hours of nominal
    driving plus the breaks and rests that driving forces, extended past any
    customers that would sit right at its end."""
    N = fd["N"]
    cd = state.cd if state is not None else 0.0
    sd = state.sd if state is not None else 0.0
    left, n_rests, stop = horizon_h, 0, start
    while stop < N and left > 0:
        d = fd["D"].get(stop, 0.0)
        if d <= 0.0:
            stop += 1
            continue
        cd += d
        sd += d
        if cd > fd["Tdrv_cons"] + 1e-6:
            left -= fd["Tb45"]
            cd = d
        if sd > fd["Tdrv_sh1"] + 1e-6:
            left -= fd["Tr1"]
            n_rests += 1
            sd = cd = 0.0
        left -= d
        stop += 1
    while stop in fd["_C"] and stop < N:
        stop += 1
    return min(stop, N), n_rests


def energy_to_next_cs(fd: dict, stop: int, cv: float, q) -> float:
    """Energy to the next charger (or the destination) at the q-quantile of
    consumption, i.e. driving at the (1-q)-quantile of the travel times."""
    xi_lo = 1.0 if q is None else xi_quantile(1.0 - q, cv)
    e, cur = 0.0, stop
    while cur < fd["N"]:
        d = fd["D"].get(cur, 0.0)
        L = fd["km"].get(cur, d * V_NOM)
        e += L * ecr(L / max(d * xi_lo, 1e-9))
        cur += 1
        if cur in fd["_K"] or cur == fd["N"]:
            break
    return e


def compute_flags(fd: dict, stop: int, state, cv: float, q) -> dict:
    """must_charge / must_reset_cd / must_rest at travel-time quantile q."""
    Tspr2 = fd["Tspr2"]
    h = getattr(state, "h", 0.0)
    if stop >= fd["N"]:
        return dict(must_charge=False, must_reset_cd=False, must_rest=False,
                    D_next_wc=0.0, e_needed=0.0, sd_limit=fd["Tdrv_sh1"],
                    h_state=h, Tspr2=Tspr2)
    D_wc = fd["D"].get(stop, 0.0) * (1.0 if q is None else xi_quantile(q, cv))
    e_needed = energy_to_next_cs(fd, stop, cv, q)
    sd_limit = fd["Tdrv_sh2"] if state.ext_shift_used < fd["ext_bar"] else fd["Tdrv_sh1"]
    return dict(
        must_charge=stop in fd["_K"] and state.e_arr - e_needed < fd["Emin"],
        must_reset_cd=state.cd + D_wc > fd["Tdrv_cons"],
        must_rest=state.sd + D_wc > sd_limit or h + D_wc > Tspr2,
        D_next_wc=D_wc, e_needed=e_needed, sd_limit=sd_limit, h_state=h, Tspr2=Tspr2)


def action_min_dwell(fd: dict, stop: int, action: dict) -> float:
    """Service, queue and minimum break of an action (no charge, no rest)."""
    dwell = fd["S"].get(stop, 0.0) if stop in fd["_C"] else 0.0
    if stop in fd["_K"] and action.get("y", 0):
        dwell += fd["Q"].get(stop, 0.0)
    return dwell + {"b45": fd["Tb45"], "b15": fd["Tb15"],
                    "b30": fd["Tb30"]}.get(action.get("break_type"), 0.0)


def action_passes(fd: dict, stop: int, state, action: dict, flags: dict) -> bool:
    """True iff `action` clears every raised flag and keeps the spread legal."""
    brk, rst = action.get("break_type"), action.get("rest_type")
    rest = rst in ("r1", "r2")
    if flags["must_charge"] and stop in fd["_K"] and not action.get("y", 0):
        return False
    if flags["must_reset_cd"] and not (brk in ("b45", "b30") or rest):
        return False
    if flags["must_rest"] and not rest:
        return False
    if not rest and (flags["h_state"] + action_min_dwell(fd, stop, action)
                     + flags["D_next_wc"] > flags["Tspr2"] + 1e-9):
        return False
    return True
