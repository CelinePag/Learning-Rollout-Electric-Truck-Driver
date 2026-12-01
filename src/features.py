"""State and action features, computed from the route data and the state only
(never from travel times not yet driven), the same at training and at run time.

Feature set F (95): 77 state + 18 action features.  Feature set T (144): F plus,
for the charger here and each of the next six, its existence, distance, charge
on arrival, queue, reachability, power and time to a full charge.
"""
from __future__ import annotations

import numpy as np

from .rules import compute_flags, find_horizon_end_stop
from .vehicle import curve_of, energy_after_charging, norm, time_to_full

ACTION_VOCAB = ["y0_go", "y0_b45", "y0_b15", "y0_b30", "y0_r1", "y0_r2",
                "y1_go", "y1_b45", "y1_b15", "y1_b30", "y1_r1", "y1_r2"]
N_CS_AHEAD, N_CUST_AHEAD, N_TOK = 3, 2, 6


def action_key(a: dict) -> str:
    """'y1_b45', 'y0_r2', 'y0_go', ..."""
    brk, rst = norm(a.get("break_type")), norm(a.get("rest_type"))
    return f"y{int(a.get('y', 0))}_{brk or rst or 'go'}"


def charger_kw(fd, j) -> float:
    """Rated power of charger j (slope of the first segment of its curve)."""
    T, Eb = curve_of(fd, j), fd["Ebar"]
    return (Eb[1] - Eb[0]) / max(T[1] - T[0], 1e-9)


class Precomp:
    """Route geometry used at every stop."""

    def __init__(self, fd):
        N = self.N = int(fd["N"])
        self.K, self.C, self.L = fd["_K"], fd["_C"], fd["_L"]
        self.D = np.array([float(fd["D"].get(i, 0.0)) for i in range(N + 1)])
        self.E = np.array([float(fd["E"].get(i, 0.0)) for i in range(N + 1)])
        self.cumD = np.concatenate([[0.0], np.cumsum(self.D)])[: N + 1]
        self.cumE = np.concatenate([[0.0], np.cumsum(self.E)])[: N + 1]
        self.totD, self.totE = float(self.D[:N].sum()), float(self.E[:N].sum())
        self.next_cs = np.full(N + 2, N, dtype=int)
        nc = N
        for i in range(N, -1, -1):
            self.next_cs[i] = nc
            if i in self.K:
                nc = i
        # the charger whose curve describes charging "here": this one, else the
        # next one, else the last one passed
        self.ref_cs, last = np.full(N + 1, -1, dtype=int), -1
        for i in range(N + 1):
            last = i if i in self.K else last
            nx = int(self.next_cs[i])
            self.ref_cs[i] = i if i in self.K else (nx if nx < N else last)
        self.cs_list = np.array(sorted(self.K), dtype=int)
        self.cust_list = np.array(sorted(self.C), dtype=int)
        idx = np.arange(N + 2)
        self.n_cs_after = np.searchsorted(self.cs_list, idx, "right")
        self.n_cust_after = np.searchsorted(self.cust_list, idx, "right")

    def cs_ahead(self, stop, k):
        j = int(self.n_cs_after[stop]) + k
        return int(self.cs_list[j]) if j < len(self.cs_list) else -1

    def cust_ahead(self, stop, k):
        j = int(self.n_cust_after[stop]) + k
        return int(self.cust_list[j]) if j < len(self.cust_list) else -1

    def curve(self, fd, stop):
        return curve_of(fd, int(self.ref_cs[stop]))


def _walk(fd, pre, stop, target, cd, sd):
    """Nominal drive from stop to target with forced breaks and rests:
    (drive, added dwell, breaks, rests, legs to first break, legs to first rest)."""
    drive = added = 0.0
    nb = nr = n = 0
    to_break = to_rest = -1
    for i in range(stop, min(target, pre.N)):
        d = float(pre.D[i])
        if cd + d > fd["Tdrv_cons"] + 1e-9:
            to_break = n if to_break < 0 else to_break
            added += fd["Tb45"]
            nb += 1
            cd = 0.0
        if sd + d > fd["Tdrv_sh1"] + 1e-9:
            to_rest = n if to_rest < 0 else to_rest
            added += fd["Tr1"]
            nr += 1
            cd = sd = 0.0
        cd, sd, drive, n = cd + d, sd + d, drive + d, n + 1
    return drive, added, nb, nr, to_break, to_rest


def state_features(fd, pre, stop, state, cv, q=None):
    """(features, flags); the one-step checks are evaluated at quantile q."""
    N, Ecap, Emin = pre.N, float(fd["Ecap"]), float(fd["Emin"])
    e, t, h = float(state.e_arr), float(state.t_arr), float(state.h)
    usable = e - Emin
    flags = compute_flags(fd, stop, state, cv, q)
    f = {}
    f["t_elapsed"] = t - float(fd["T_START"])
    f["tod"] = t % 24.0
    f["soc_kwh"] = e
    f["soc_frac"] = e / Ecap
    f["usable_kwh"] = usable
    f["cd"], f["sd"], f["sw"] = float(state.cd), float(state.sd), float(state.sw)
    f["spread_h"] = h
    f["phi"], f["rho2_used"] = float(state.phi), float(state.rho2_used)
    f["ext_shift_used"] = float(state.ext_shift_used)

    f["cd_slack"] = fd["Tdrv_cons"] - state.cd
    f["sd_slack"] = float(flags["sd_limit"]) - state.sd
    f["sw_slack"] = fd["Twrk_cons2"] - state.sw
    f["spread_slack1"] = fd["Tspr1"] - h
    f["spread_slack2"] = fd["Tspr2"] - h
    f["rho2_left"] = float(fd["rho_bar"]) - state.rho2_used
    f["ext_left"] = float(fd["ext_bar"]) - state.ext_shift_used
    f["D_next"] = float(pre.D[stop]) if stop < N else 0.0
    f["E_next"] = float(pre.E[stop]) if stop < N else 0.0
    f["D_next_wc"] = float(flags["D_next_wc"])
    f["cd_slack_after"] = f["cd_slack"] - flags["D_next_wc"]
    f["sd_slack_after"] = f["sd_slack"] - flags["D_next_wc"]
    f["spread_slack2_after"] = f["spread_slack2"] - flags["D_next_wc"]
    for k in ("must_charge", "must_reset_cd", "must_rest"):
        f[k] = float(flags[k])

    f["e_needed_next_cs_wc"] = float(flags["e_needed"])
    f["e_margin_next_cs_wc"] = usable - float(flags["e_needed"])
    nxt = int(pre.next_cs[stop])
    f["stops_to_next_cs"] = float(nxt - stop)
    f["drive_to_next_cs"] = float(pre.cumD[min(nxt, N)] - pre.cumD[stop])
    f["energy_to_next_cs"] = float(pre.cumE[min(nxt, N)] - pre.cumE[stop])
    f["soc_at_next_cs_frac"] = (e - f["energy_to_next_cs"]) / Ecap
    curve = pre.curve(fd, stop)
    f["charge_time_to_full"] = time_to_full(e, fd, curve)
    f["charge_rate_now_kw"] = (energy_after_charging(e, 0.1, fd, curve) - e) / 0.1
    f["e_nom_margin_next_cs"] = usable - f["energy_to_next_cs"]

    is_cs, is_cu = stop in pre.K, stop in pre.C
    f["is_cs"], f["is_cust"] = float(is_cs), float(is_cu)
    f["is_layby"], f["is_ferry"] = float(stop in pre.L), 0.0
    f["queue_here"] = float(fd["Q"].get(stop, 0.0)) if is_cs else 0.0
    f["service_here"] = float(fd["S"].get(stop, 0.0)) if is_cu else 0.0
    wha, whf = fd["Wha"].get(stop), fd["Whf"].get(stop)
    f["tw_early_slack"] = float(wha) - t if (is_cu and wha is not None) else 0.0
    f["tw_late_slack"] = float(whf) - t if (is_cu and whf is not None) else 0.0

    for k in range(N_CS_AHEAD):
        j, p = pre.cs_ahead(stop, k), f"cs{k + 1}_"
        if j < 0:
            f[p + "drive"], f[p + "soc_frac"], f[p + "queue"] = -1.0, -1.0, -1.0
            f[p + "reach"] = 0.0
        else:
            ee = float(pre.cumE[j] - pre.cumE[stop])
            f[p + "drive"] = float(pre.cumD[j] - pre.cumD[stop])
            f[p + "soc_frac"] = (e - ee) / Ecap
            f[p + "queue"] = float(fd["Q"].get(j, 0.0))
            f[p + "reach"] = float(usable - ee > 0)
    for k in range(N_CUST_AHEAD):
        j, p = pre.cust_ahead(stop, k), f"cu{k + 1}_"
        if j < 0:
            f[p + "drive"], f[p + "open_slack"], f[p + "close_slack"], f[p + "rests_between"] = \
                -1.0, 0.0, 0.0, 0.0
        else:
            dr, ad, _, nr, _, _ = _walk(fd, pre, stop, j, state.cd, state.sd)
            eta = t + dr + ad
            wa, wf = fd["Wha"].get(j), fd["Whf"].get(j)
            f[p + "drive"] = float(pre.cumD[j] - pre.cumD[stop])
            f[p + "open_slack"] = (float(wa) - eta) if wa is not None else 0.0
            f[p + "close_slack"] = (float(wf) - eta) if wf is not None else 0.0
            f[p + "rests_between"] = float(nr)

    end, n_rests = find_horizon_end_stop(fd, stop, 24.0, state)
    f["hz_stops"] = float(end - stop)
    f["hz_drive"] = float(pre.cumD[min(end, N)] - pre.cumD[stop])
    f["hz_n_rests"] = float(n_rests)
    _, _, nb, _, to_break, to_rest = _walk(fd, pre, stop, min(end, N), state.cd, state.sd)
    f["hz_n_breaks"] = float(nb)
    f["legs_to_forced_break"] = float(to_break if to_break >= 0 else 99)
    f["legs_to_forced_rest"] = float(to_rest if to_rest >= 0 else 99)

    f["stops_left"] = float(N - stop)
    f["drive_left"] = float(pre.totD - pre.cumD[stop])
    f["energy_left"] = float(pre.totE - pre.cumE[stop])
    f["cs_left"] = float(len(pre.cs_list) - pre.n_cs_after[stop])
    f["cust_left"] = float(len(pre.cust_list) - pre.n_cust_after[stop])
    f["route_frac_done"] = float(pre.cumD[stop] / max(pre.totD, 1e-9))

    def token(p, j, exists, drive, e_at, queue, reach):
        f[p + "exists"] = float(exists)
        f[p + "drive"] = drive if exists else -1.0
        f[p + "soc_frac"] = e_at / Ecap if exists else -1.0
        f[p + "queue"] = queue if exists else 0.0
        f[p + "reach"] = float(reach) if exists else 0.0
        f[p + "kw"] = charger_kw(fd, j) if exists else 0.0
        f[p + "tfull"] = time_to_full(max(e_at, Emin), fd, curve_of(fd, j)) if exists else 0.0

    token("tok0_", stop, is_cs, 0.0, e, float(fd["Q"].get(stop, 0.0)) if is_cs else 0.0, is_cs)
    for k in range(N_TOK):
        j = pre.cs_ahead(stop, k)
        ok = j >= 0
        ee = float(pre.cumE[j] - pre.cumE[stop]) if ok else 0.0
        token(f"tok{k + 1}_", j, ok, float(pre.cumD[j] - pre.cumD[stop]) if ok else 0.0, e - ee,
              float(fd["Q"].get(j, 0.0)) if ok else 0.0, usable - ee > 0)
    return f, flags


def action_features(fd, state_f, action) -> dict:
    y = int(action.get("y", 0))
    brk, rst = norm(action.get("break_type")), norm(action.get("rest_type"))
    bmin = {"b45": fd["Tb45"], "b15": fd["Tb15"], "b30": fd["Tb30"]}.get(brk, 0.0)
    rmin = fd["Tr1"] if rst == "r1" else fd["Tr2"] if rst == "r2" else 0.0
    tauc_full = state_f["charge_time_to_full"] if y else 0.0
    # slack to the next customer's window left after this action's dwell
    dwell = (max(tauc_full, bmin) if y else bmin) + rmin
    close, opn = state_f["cu1_close_slack"], state_f["cu1_open_slack"]
    has_cu = state_f["cu1_drive"] >= 0.0
    return {
        "a_y": float(y),
        "a_cu1_slack_after": (close - dwell) if has_cu else 99.0,
        "a_cu1_late": float(has_cu and (close - dwell) < 0.0),
        "a_cu1_early": float(has_cu and (opn - dwell) > 0.0),
        "a_dwell_vs_cu1_drive": dwell / max(state_f["cu1_drive"], 0.05) if has_cu else 0.0,
        "a_b45": float(brk == "b45"), "a_b15": float(brk == "b15"), "a_b30": float(brk == "b30"),
        "a_r1": float(rst == "r1"), "a_r2": float(rst == "r2"),
        "a_break_min": bmin, "a_rest_min": rmin, "a_dwell_min": bmin + rmin,
        "a_resets_cd": float(brk in ("b45", "b30") or rst in ("r1", "r2")),
        "a_resets_sd": float(rst in ("r1", "r2")),
        "a_tauc_full": tauc_full,
        "a_break_absorbable": float(y == 1 and bmin > 0 and tauc_full >= bmin),
        "a_residual_break": max(0.0, bmin - tauc_full),
    }
