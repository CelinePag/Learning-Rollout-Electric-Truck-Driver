"""The truck: state at every stop and the transition of one stop decision.

A decision at a stop is an action dict {y, break_type, rest_type} (y = charge
or not; break_type in None/b45/b15/b30; rest_type in None/r1/r2) plus a plan
{taub, tauc, taur, tauq, b45, b15, b30, rho1, rho2, y, sigma} with the
durations to execute.  A violation of a driving-time limit or of the minimum
battery energy ends the run at that stop.
"""
from __future__ import annotations

import copy


def curve_of(fd: dict, stop=None) -> dict:
    """Charging curve {breakpoint: cumulative hours} of the charger at `stop`
    (routes with chargers of different powers carry one curve per charger in
    fd["TbarK"]; every other route has the single fd["Tbar"])."""
    per = fd.get("TbarK")
    if per and stop in per:
        return per[stop]
    return fd["Tbar"]


def slowest_curve(fd: dict) -> dict:
    per = fd.get("TbarK")
    if not per:
        return fd["Tbar"]
    return max([fd["Tbar"], *per.values()], key=lambda c: max(c.values()))


def _pwl(fd, curve):
    rs = sorted(fd["Ebar"])
    return [fd["Ebar"][r] for r in rs], [curve[r] for r in rs]


def _e2t(Es, Ts, e):
    e = max(Es[0], min(Es[-1], e))
    for k in range(len(Es) - 1):
        if Es[k] <= e <= Es[k + 1]:
            span = Es[k + 1] - Es[k]
            return Ts[k] + (e - Es[k]) / span * (Ts[k + 1] - Ts[k]) if span else Ts[k]
    return Ts[-1]


def _t2e(Es, Ts, t):
    t = max(Ts[0], min(Ts[-1], t))
    for k in range(len(Ts) - 1):
        if Ts[k] <= t <= Ts[k + 1]:
            span = Ts[k + 1] - Ts[k]
            return Es[k] + (t - Ts[k]) / span * (Es[k + 1] - Es[k]) if span else Es[k]
    return Es[-1]


def energy_after_charging(ea: float, tauc: float, fd: dict, curve: dict) -> float:
    """Energy after charging `tauc` hours from `ea` on the piecewise-linear curve."""
    Es, Ts = _pwl(fd, curve)
    ed = _t2e(Es, Ts, _e2t(Es, Ts, ea) + tauc)
    if ed < fd["Emin"] - 1e-3 or ed > fd["Ecap"] + 1e-3:
        raise ValueError(f"charging from {ea:.2f} kWh for {tauc:.2f} h gives {ed:.2f} kWh")
    return ed


def time_to_full(ea: float, fd: dict, curve: dict) -> float:
    Es, Ts = _pwl(fd, curve)
    return max(0.0, _e2t(Es, Ts, fd["Ecap"]) - _e2t(Es, Ts, ea))


def norm(v):
    """None for every spelling of "no break / no rest"."""
    return None if v is None or str(v).lower() in ("0", "none", "-", "") else str(v).lower()


class Vehicle:
    """State history of one run; index k of every list is the k-th stop reached."""

    def __init__(self, fd: dict, strict_spread: bool = False):
        self._fd = fd
        # also check the 13/15 h spread at the start of a rest and on arrival
        self.strict_spread = bool(strict_spread)
        self.stop_history = [0]
        self.t_arr_history = [float(fd.get("T_START", 8.0))]
        self.e_arr_history = [float(fd["E0"])]
        self.cd_history = [0.0]
        self.sd_history = [0.0]
        self.sw_history = [0.0]
        self.h_history = [0.0]
        self.phi_history = [0]
        self.rho2_used_history = [0]
        self.ext_shift_used_history = [0]
        self.actions, self.durations, self.td_list, self.D_actual_list = [], [], [], []
        self.violations = []
        self.tw_misses = {}
        self.halted_at = None
        self.halt_reason = None

    stop = property(lambda s: s.stop_history[-1])
    t_arr = property(lambda s: s.t_arr_history[-1])
    e_arr = property(lambda s: s.e_arr_history[-1])
    cd = property(lambda s: s.cd_history[-1])
    sd = property(lambda s: s.sd_history[-1])
    sw = property(lambda s: s.sw_history[-1])
    h = property(lambda s: s.h_history[-1])
    phi = property(lambda s: s.phi_history[-1])
    rho2_used = property(lambda s: s.rho2_used_history[-1])
    ext_shift_used = property(lambda s: s.ext_shift_used_history[-1])
    is_halted = property(lambda s: s.halted_at is not None)

    def as_init_state(self) -> dict:
        return dict(ta=self.t_arr, ea=self.e_arr, cd=self.cd, sd=self.sd,
                    sw=self.sw, h=self.h, phi=self.phi)

    def clone(self):
        """Independent copy for a what-if drive (the route data is shared)."""
        v = copy.copy(self)
        for k, val in vars(self).items():
            if k != "_fd" and isinstance(val, (list, dict)):
                setattr(v, k, copy.copy(val))
        return v

    def _violation(self, kind, stop, amount):
        self.violations.append(dict(type=kind, stop=stop, amount=amount))

    def advance(self, action: dict, D_next: float, E_next: float, plan: dict | None):
        """Execute `action` at the current stop with the durations of `plan`
        (None: minimum durations, charge to full), drive the next leg in
        D_next hours using E_next kWh, and append the new state."""
        fd = self._fd
        stop = self.stop
        n_viol = len(self.violations)
        N = fd["N"]
        is_cs = stop in fd["_K"]
        is_cust = stop in fd["_C"]
        is_lay = stop in fd["_L"]

        if plan is not None:
            taub, taur = float(plan["taub"]), float(plan["taur"])
            tauc, tauq = float(plan["tauc"]), float(plan["tauq"])
            brk = "b45" if plan["b45"] else "b15" if plan["b15"] else "b30" if plan["b30"] else None
            rst = "r1" if plan["rho1"] else "r2" if plan["rho2"] else None
            y = int(plan.get("y", action.get("y", 0)))
            sigma = int(plan.get("sigma", 0))
        else:
            brk, rst = norm(action.get("break_type")), norm(action.get("rest_type"))
            y = int(action.get("y", 0))
            taur = fd["Tr1"] if rst == "r1" else fd["Tr2"] if rst == "r2" else 0.0
            tauq = fd["Q"].get(stop, 0.0) * y if is_cs else 0.0
            tauc = time_to_full(self.e_arr, fd, curve_of(fd, stop)) if (y and is_cs) else 0.0
            bmin = {"b45": fd["Tb45"], "b15": fd["Tb15"], "b30": fd["Tb30"]}.get(brk, 0.0)
            taub = max(0.0, bmin - tauc)
            sigma = 1 if (y and rst) else 0

        if is_cust:                                   # service starts on arrival
            wa, wf = fd["Wha"].get(stop), fd["Whf"].get(stop)
            if wf is not None and self.t_arr > wf + 1e-3:
                self.tw_misses[stop] = dict(type="late", amount=self.t_arr - wf)
            elif wa is not None and self.t_arr < wa - 1e-3:
                self.tw_misses[stop] = dict(type="early", amount=wa - self.t_arr)

        brk_on, rst_on = brk is not None, rst is not None
        v = int(is_cs and (bool(y) or brk_on or rst_on))
        mstop = v * fd["M_stop"].get(stop, 0.0) if is_cs else 0.0
        mseq = sigma * fd["M_seq"].get(stop, 0.0) if is_cs else 0.0
        mlay = fd["M_lay"].get(stop, 0.0) if (is_lay and (brk_on or rst_on)) else 0.0

        if is_cs:
            td = self.t_arr + mstop + tauq + tauc + taub + taur + mseq
        elif is_cust:
            td = self.t_arr + fd["S"].get(stop, 0.0) + taub + taur
        elif is_lay:
            td = self.t_arr + mlay + taub + taur
        else:
            td = self.t_arr

        self.actions.append(action)
        self.durations.append(dict(taub=taub, tauc=tauc, taur=taur, tauq=tauq, sigma=sigma))
        self.td_list.append(td)
        if stop >= N:
            self.D_actual_list.append(0.0)
            return
        D_act, E_act = float(D_next), float(E_next)
        self.D_actual_list.append(D_act)

        e_dep = (energy_after_charging(self.e_arr, tauc, fd, curve_of(fd, stop))
                 if (y and is_cs and tauc > 0) else self.e_arr)
        e_new = e_dep - E_act
        if e_new < fd["Emin"] - 1e-3:
            self._violation("stranding", stop + 1, fd["Emin"] - e_new)
            e_new = fd["Emin"]

        reset_cd = brk in ("b45", "b30") or rst_on
        u = tauc if (not (brk_on or rst_on) or sigma) else 0.0   # charging as work
        if rst_on:
            work = 0.0
        elif is_cs:
            work = mstop + tauq + u + mseq
        elif is_cust:
            work = fd["S"].get(stop, 0.0)
        else:
            work = mlay
        cd_new = (0.0 if reset_cd else self.cd) + D_act
        sd_new = (0.0 if rst_on else self.sd) + D_act
        sw_new = (0.0 if rst_on else self.sw + work) + D_act
        h_pre = self.h + max(0.0, td - self.t_arr - taur)       # spread when a rest starts
        h_new = (0.0 if rst_on else h_pre) + D_act

        sd_lim = fd["Tdrv_sh2"] if self.ext_shift_used < fd["ext_bar"] else fd["Tdrv_sh1"]
        if cd_new > fd["Tdrv_cons"] + 1e-3:
            self._violation("hos_cd", stop + 1, cd_new - fd["Tdrv_cons"])
        if sd_new > sd_lim + 1e-3:
            self._violation("hos_sd", stop + 1, sd_new - sd_lim)
        if h_new > fd["Tspr2"] + 1e-3:
            self._violation("hos_spread", stop + 1, h_new - fd["Tspr2"])
        if self.strict_spread and rst_on:
            cap = fd["Tspr2"] if rst == "r2" else fd["Tspr1"]
            if h_pre > cap + 1e-3:
                self._violation("hos_spread_prerest", stop, h_pre - cap)
        if self.strict_spread and stop + 1 >= N and h_new > fd["Tspr1"] + 1e-3:
            self._violation("hos_spread_term", stop + 1, h_new - fd["Tspr1"])

        phi_new = 0 if (reset_cd or rst_on) else 1 if brk == "b15" else self.phi
        ext_new = self.ext_shift_used + int(rst_on and self.sd > fd["Tdrv_sh1"] - 1e-3)

        self.stop_history.append(stop + 1)
        self.t_arr_history.append(td + D_act)
        self.e_arr_history.append(e_new)
        self.cd_history.append(cd_new)
        self.sd_history.append(sd_new)
        self.sw_history.append(sw_new)
        self.h_history.append(h_new)
        self.phi_history.append(phi_new)
        self.rho2_used_history.append(self.rho2_used + int(rst == "r2"))
        self.ext_shift_used_history.append(ext_new)
        if len(self.violations) > n_viol and self.halted_at is None:
            first = self.violations[n_viol]
            self.halted_at, self.halt_reason = first["stop"], first["type"]
