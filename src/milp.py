"""The scheduling MILP: full route (oracle) and rolling-horizon sub-problem (LA).

Stops i = 0..N: customers C, charging stations K, rest areas L.  Decisions per
stop: charge (y, duration tauc on a piecewise-linear curve), a break (b45, or
the b15 + b30 split), a daily rest (rho1 = 11 h, rho2 = 9 h).  The objective is
the arrival time at N plus beta per customer served outside its window.
Solved with Gurobi through Pyomo.
"""
from __future__ import annotations

import contextlib
import io
import logging
import math

import pyomo.environ as pyo

from .instances import compute_time_bounds
from .settings import BETA_TW, TRAVEL_TIME_CV, apply_solver_threads, energy_at_quantile
from .vehicle import curve_of, slowest_curve

INFEASIBLE_PENALTY = 1e9
logging.getLogger("pyomo").setLevel(logging.ERROR)


def _xbrk(m, i):
    return m.x_b45[i] + m.x_b15[i] + m.x_b30[i]


def _xsum(m, i):
    return _xbrk(m, i) + m.rho1[i] + m.rho2[i]


def _ri(m, i):        # resets continuous driving
    return m.x_b45[i] + m.x_b30[i] + m.rho1[i] + m.rho2[i]


def _rho(m, i):       # resets the shift
    return m.rho1[i] + m.rho2[i]


def _params(m, d):
    N, C, K, R, Rseg = d["N"], d["C"], d["K"], d["R"], d["Rseg"]
    m.TK = pyo.Param(initialize=slowest_curve(d)[max(R)])   # longest full charge
    m.M_drv = pyo.Param(initialize=d["M_drv"])
    m.M_sd = pyo.Param(initialize=d["M_sd"])
    m.M_sw = pyo.Param(initialize=d["M_sw"])
    m.M_h = pyo.Param(initialize=d["M_h"])
    m.I = pyo.Set(initialize=d["I"], ordered=True)
    m.Cset = pyo.Set(initialize=C)
    m.Kset = pyo.Set(initialize=K)
    m.Lset = pyo.Set(initialize=d["L"])
    m.Rset = pyo.Set(initialize=R, ordered=True)
    m.RsegS = pyo.Set(initialize=Rseg, ordered=True)
    m.Legs = pyo.Set(initialize=list(range(N)), ordered=True)
    m.D_nom = pyo.Param(m.Legs, initialize=d["D"])
    m.Q_nom = pyo.Param(m.Kset, initialize=d["Q"], default=0)
    m.Mstop = pyo.Param(m.Kset, initialize=d["M_stop"], default=0)
    m.Mseq = pyo.Param(m.Kset, initialize=d["M_seq"], default=0)
    m.S = pyo.Param(m.Cset, initialize=d["S"], default=0)
    m.Eparam = pyo.Param(m.Legs, initialize=d["E"])
    m.E0 = pyo.Param(initialize=d["E0"])
    m.Ecap = pyo.Param(initialize=d["Ecap"])
    m.Emin = pyo.Param(initialize=d["Emin"])
    m.Ebar = pyo.Param(m.Rset, initialize=d["Ebar"])
    m.Tbar = pyo.Param(m.Rset, initialize=d["Tbar"])
    if d.get("TbarK"):
        m.TbarK = pyo.Param(m.Kset, m.Rset, initialize={
            (i, k): float(curve_of(d, i)[k]) for i in K for k in R})
    m.Wha = pyo.Param(m.Cset, initialize=d["Wha"], default=0)
    m.Whf = pyo.Param(m.Cset, initialize=d["Whf"], default=1e6)
    m.Mlay = pyo.Param(m.Lset, initialize=d["M_lay"], default=0)
    for k in ("Tb45", "Tb15", "Tb30", "Tr1", "Tr2", "Tdrv_cons", "Tdrv_sh1",
              "Tdrv_sh2", "Tspr1", "Tspr2"):
        setattr(m, k, pyo.Param(initialize=d[k]))
    m.beta = pyo.Param(initialize=d.get("beta", BETA_TW))
    m.H = pyo.Param(initialize=max(1e-3, float(d["H"])))   # big-M on route duration


def _vars(m):
    nn, b = pyo.NonNegativeReals, pyo.Binary
    for v in ("ta", "td", "ea", "ed"):
        setattr(m, v, pyo.Var(m.I, domain=nn))
    m.y = pyo.Var(m.Kset, domain=b)
    m.tauc = pyo.Var(m.Kset, domain=nn)
    m.lam_a = pyo.Var(m.Kset, m.Rset, domain=nn)
    m.lam_d = pyo.Var(m.Kset, m.Rset, domain=nn)
    m.mu_a = pyo.Var(m.Kset, m.RsegS, domain=b)
    m.mu_d = pyo.Var(m.Kset, m.RsegS, domain=b)
    for v in ("x_b45", "x_b15", "x_b30", "phi"):
        setattr(m, v, pyo.Var(m.I, domain=b))
    m.taub = pyo.Var(m.I, domain=nn)
    m.taub_hat = pyo.Var(m.I, domain=nn)
    m.rho1 = pyo.Var(m.I, domain=b)
    m.rho2 = pyo.Var(m.I, domain=b)
    for v in ("taur", "cd", "sd", "sw", "l1", "l2", "l4", "h", "l5"):
        setattr(m, v, pyo.Var(m.I, domain=nn))
    m.z = pyo.Var(m.I, domain=b)              # 10 h driving day
    m.q_ext = pyo.Var(m.I, domain=b)          # ... used up at this rest
    m.delta = pyo.Var(m.Cset, domain=b)       # window missed
    m.g = pyo.Var(m.Kset, domain=nn)          # charging credited as break
    m.v = pyo.Var(m.Kset, domain=b)           # any activity at the charger
    m.sigma = pyo.Var(m.Kset, domain=b)       # charge, then break/rest (sequential)


def _charging(m, K, R, Rseg):
    R = sorted(R)
    top = max(Rseg)
    if m.component("TbarK") is not None:            # one curve per charger
        T = lambda i, k: m.TbarK[i, k]                  # noqa: E731
    else:
        T = lambda i, k: m.Tbar[k]                      # noqa: E731
    m.pwl_ea = pyo.Constraint(m.Kset, rule=lambda m, i:
                              m.ea[i] == sum(m.lam_a[i, k] * m.Ebar[k] for k in R))
    m.pwl_ed = pyo.Constraint(m.Kset, rule=lambda m, i:
                              m.ed[i] == sum(m.lam_d[i, k] * m.Ebar[k] for k in R))
    m.pwl_tc = pyo.Constraint(m.Kset, rule=lambda m, i: m.tauc[i] == (
        sum(m.lam_d[i, k] * T(i, k) for k in R) - sum(m.lam_a[i, k] * T(i, k) for k in R)))
    m.pwl_ca = pyo.Constraint(m.Kset, rule=lambda m, i: sum(m.lam_a[i, k] for k in R) == 1)
    m.pwl_cd = pyo.Constraint(m.Kset, rule=lambda m, i: sum(m.lam_d[i, k] for k in R) == 1)
    m.pwl_sa = pyo.Constraint(m.Kset, rule=lambda m, i: sum(m.mu_a[i, k] for k in Rseg) == 1)
    m.pwl_sd = pyo.Constraint(m.Kset, rule=lambda m, i: sum(m.mu_d[i, k] for k in Rseg) == 1)
    m.sos2_lo_a = pyo.Constraint(m.Kset, rule=lambda m, i: m.lam_a[i, R[0]] <= m.mu_a[i, R[1]])
    m.sos2_hi_a = pyo.Constraint(m.Kset, rule=lambda m, i: m.lam_a[i, R[-1]] <= m.mu_a[i, top])
    m.sos2_lo_d = pyo.Constraint(m.Kset, rule=lambda m, i: m.lam_d[i, R[0]] <= m.mu_d[i, R[1]])
    m.sos2_hi_d = pyo.Constraint(m.Kset, rule=lambda m, i: m.lam_d[i, R[-1]] <= m.mu_d[i, top])
    mid = [(i, k) for i in K for k in Rseg[:-1]]
    m.sos2_mid_a = pyo.Constraint(mid, rule=lambda m, i, k:
                                  m.lam_a[i, k] <= m.mu_a[i, k] + m.mu_a[i, k + 1])
    m.sos2_mid_d = pyo.Constraint(mid, rule=lambda m, i, k:
                                  m.lam_d[i, k] <= m.mu_d[i, k] + m.mu_d[i, k + 1])


def _breaks_rests(m, N, I, K, rho2_limit):
    non_k = [i for i in I if i not in set(K)]
    m.g_ub1 = pyo.Constraint(m.Kset, rule=lambda m, i: m.g[i] <= m.tauc[i])
    m.g_ub2 = pyo.Constraint(m.Kset, rule=lambda m, i: m.g[i] <= m.TK * _xbrk(m, i))
    m.g_ub3 = pyo.Constraint(m.Kset, rule=lambda m, i: m.g[i] <= m.TK * (1 - m.sigma[i]))
    m.g_lb = pyo.Constraint(m.Kset, rule=lambda m, i:
                            m.g[i] >= m.tauc[i] - m.TK * (1 - _xbrk(m, i)) - m.TK * m.sigma[i])
    m.qb_K = pyo.Constraint(m.Kset, rule=lambda m, i: m.taub_hat[i] == m.taub[i] + m.g[i])
    m.qb_nonK = pyo.Constraint(non_k, rule=lambda m, i: m.taub_hat[i] == m.taub[i])
    m.one_brk = pyo.Constraint(m.I, rule=lambda m, i: _xsum(m, i) <= 1)
    m.brk45 = pyo.Constraint(m.I, rule=lambda m, i: m.taub_hat[i] >= m.Tb45 * m.x_b45[i])
    m.brk15 = pyo.Constraint(m.I, rule=lambda m, i: m.taub_hat[i] >= m.Tb15 * m.x_b15[i])
    m.brk30 = pyo.Constraint(m.I, rule=lambda m, i: m.taub_hat[i] >= m.Tb30 * m.x_b30[i])
    m.brk_ub = pyo.Constraint(m.I, rule=lambda m, i: m.taub[i] <= m.Tspr2 * _xbrk(m, i))
    m.split_ord = pyo.Constraint(m.I, rule=lambda m, i: m.x_b30[i] <= m.phi[i])
    skip = pyo.Constraint.Skip
    m.phi1 = pyo.Constraint(m.I, rule=lambda m, i: skip if i >= N else (
        m.phi[i + 1] >= m.phi[i] + m.x_b15[i] - m.x_b30[i] - m.x_b45[i] - m.rho1[i] - m.rho2[i]))
    m.phi2 = pyo.Constraint(m.I, rule=lambda m, i: skip if i >= N else
                            m.phi[i + 1] <= m.phi[i] + m.x_b15[i])
    m.phi3 = pyo.Constraint(m.I, rule=lambda m, i: skip if i >= N else (
        m.phi[i + 1] <= 1 - m.x_b30[i] - m.x_b45[i] - m.rho1[i] - m.rho2[i]))
    m.rst1 = pyo.Constraint(m.I, rule=lambda m, i: m.taur[i] >= m.Tr1 * m.rho1[i])
    m.rst2 = pyo.Constraint(m.I, rule=lambda m, i: m.taur[i] >= m.Tr2 * m.rho2[i])
    m.rst_ub = pyo.Constraint(m.I, rule=lambda m, i: m.taur[i] <= m.H * _rho(m, i))
    m.rst_lim = pyo.Constraint(expr=sum(m.rho2[i] for i in I) <= rho2_limit)


def _hos(m, N, I, C, K, S, M_lay, sub, ext_budget):
    """Continuous driving cd, daily driving sd (9 h, 10 h on extended days),
    working time sw and spread h, each reset by the right break or rest."""
    skip = pyo.Constraint.Skip
    m.l1u1 = pyo.Constraint(m.I, rule=lambda m, i: m.l1[i] <= m.M_drv * _ri(m, i))
    m.l1u2 = pyo.Constraint(m.I, rule=lambda m, i: m.l1[i] <= m.cd[i])
    m.l1lb = pyo.Constraint(m.I, rule=lambda m, i: m.l1[i] >= m.cd[i] - m.M_drv * (1 - _ri(m, i)))
    m.cd_prop = pyo.Constraint(m.I, rule=lambda m, i: skip if i >= N else
                               m.cd[i + 1] == m.cd[i] + m.D_nom[i] - m.l1[i])
    m.cd_ub = pyo.Constraint(m.I, rule=lambda m, i: m.cd[i] <= m.Tdrv_cons)
    m.l2u1 = pyo.Constraint(m.I, rule=lambda m, i: m.l2[i] <= m.M_sd * _rho(m, i))
    m.l2u2 = pyo.Constraint(m.I, rule=lambda m, i: m.l2[i] <= m.sd[i])
    m.l2lb = pyo.Constraint(m.I, rule=lambda m, i: m.l2[i] >= m.sd[i] - m.M_sd * (1 - _rho(m, i)))
    m.sd_prop = pyo.Constraint(m.I, rule=lambda m, i: skip if i >= N else
                               m.sd[i + 1] == m.sd[i] + m.D_nom[i] - m.l2[i])
    m.sd_ub = pyo.Constraint(m.I, rule=lambda m, i:
                             m.sd[i] <= m.Tdrv_sh1 + (m.Tdrv_sh2 - m.Tdrv_sh1) * m.z[i])
    m.z_persist = pyo.Constraint(m.I, rule=lambda m, i: skip if i >= N else
                                 m.z[i + 1] >= m.z[i] - _rho(m, i))
    m.q_ext_lb = pyo.Constraint(m.I, rule=lambda m, i: m.q_ext[i] >= m.z[i] + _rho(m, i) - 1)
    m.ext_budget = pyo.Constraint(expr=sum(m.q_ext[i] for i in I) + m.z[N] <= ext_budget)
    m.l4u1 = pyo.Constraint(m.I, rule=lambda m, i: m.l4[i] <= m.M_sw * _rho(m, i))
    m.l4u2 = pyo.Constraint(m.I, rule=lambda m, i: m.l4[i] <= m.sw[i])
    m.l4lb = pyo.Constraint(m.I, rule=lambda m, i: m.l4[i] >= m.sw[i] - m.M_sw * (1 - _rho(m, i)))
    C, K = set(C), set(K)

    def work(m, j):
        if j in K:
            return (m.v[j] * m.Mstop[j] + m.Q_nom[j] * m.y[j] + (m.tauc[j] - m.g[j])
                    + m.sigma[j] * m.Mseq[j])
        if j in C:
            return S.get(j, 0.0)
        if j in M_lay:
            return M_lay[j] * _xsum(m, j)
        return 0.0

    # in a sub-problem, sw[0] is the arrival value: add the work done at stop 0
    m.sw_prop = pyo.Constraint(m.I, rule=lambda m, i: skip if i >= N else (
        m.sw[i + 1] == m.sw[i] - m.l4[i] + (work(m, 0) if (i == 0 and sub) else 0.0)
        + m.D_nom[i] + work(m, i + 1)))

    def o(m, i):      # on-duty dwell before the rest
        return m.td[i] - m.ta[i] - m.taur[i]

    M_h = float(pyo.value(m.M_h))
    m.h_prop = pyo.Constraint(m.I, rule=lambda m, i: skip if i >= N else
                              m.h[i + 1] == m.h[i] + o(m, i) + m.D_nom[i] - m.l5[i])
    m.l5u1 = pyo.Constraint(m.I, rule=lambda m, i: m.l5[i] <= M_h * _rho(m, i))
    m.l5u2 = pyo.Constraint(m.I, rule=lambda m, i: m.l5[i] <= m.h[i] + o(m, i))
    m.l5lb = pyo.Constraint(m.I, rule=lambda m, i:
                            m.l5[i] >= m.h[i] + o(m, i) - M_h * (1 - _rho(m, i)))
    m.spread_prerest = pyo.Constraint(m.I, rule=lambda m, i: m.h[i] + o(m, i) <= (
        m.Tspr1 + (m.Tspr2 - m.Tspr1) * m.rho2[i] + m.Tspr2 * (1 - _rho(m, i))))
    m.spread_ub = pyo.Constraint(m.I, rule=lambda m, i: m.h[i] <= m.Tspr2)


def _modes(m):
    m.v_lb_y = pyo.Constraint(m.Kset, rule=lambda m, i: m.v[i] >= m.y[i])
    m.v_lb_xr = pyo.Constraint(m.Kset, rule=lambda m, i: m.v[i] >= _xsum(m, i))
    m.v_ub = pyo.Constraint(m.Kset, rule=lambda m, i: m.v[i] <= m.y[i] + _xsum(m, i))
    m.sigma_ub_y = pyo.Constraint(m.Kset, rule=lambda m, i: m.sigma[i] <= m.y[i])
    m.sigma_lb_r = pyo.Constraint(m.Kset, rule=lambda m, i: m.sigma[i] >= m.y[i] + _rho(m, i) - 1)
    m.sigma_ub_xr = pyo.Constraint(m.Kset, rule=lambda m, i: m.sigma[i] <= _xsum(m, i))
    # a declared break that the charge does not cover is taken after it
    m.sigma_lb_brk = pyo.Constraint(m.Kset, rule=lambda m, i: m.sigma[i] >= (
        m.Tb45 * m.x_b45[i] + m.Tb15 * m.x_b15[i] + m.Tb30 * m.x_b30[i] - m.tauc[i]) / m.Tb45
        - (1 - m.y[i]))


def _energy(m, N):
    skip = pyo.Constraint.Skip
    m.soc_prop = pyo.Constraint(m.I, rule=lambda m, i: skip if i >= N else
                                m.ea[i + 1] == m.ed[i] - m.Eparam[i])
    m.soc_nc_C = pyo.Constraint(m.Cset, rule=lambda m, i: m.ed[i] == m.ea[i])
    m.soc_nc_L = pyo.Constraint(m.Lset, rule=lambda m, i: m.ed[i] == m.ea[i])
    m.soc_mono_K = pyo.Constraint(m.Kset, rule=lambda m, i: m.ed[i] >= m.ea[i])
    m.soc_lb = pyo.Constraint(m.I, rule=lambda m, i: m.ea[i] >= m.Emin)
    m.soc_ub = pyo.Constraint(m.I, rule=lambda m, i: m.ed[i] <= m.Ecap)
    m.chg_act = pyo.Constraint(m.Kset, rule=lambda m, i: m.tauc[i] <= m.TK * m.y[i])
    m.chg_act2 = pyo.Constraint(m.Kset, rule=lambda m, i: m.tauc[i] >= 0.25 * m.y[i])
    m.pwl_no_free_charge = pyo.Constraint(m.Kset, rule=lambda m, i:
                                          m.ed[i] - m.ea[i] <= m.Ecap * m.y[i])


def _time(m, N, d):
    skip = pyo.Constraint.Skip
    m.time_prop = pyo.Constraint(m.I, rule=lambda m, i: skip if i >= N else
                                 m.ta[i + 1] == m.td[i] + m.D_nom[i])
    m.td_C = pyo.Constraint(m.Cset, rule=lambda m, i:
                            m.td[i] == m.ta[i] + m.S[i] + m.taub[i] + m.taur[i])
    m.td_K = pyo.Constraint(m.Kset, rule=lambda m, i: m.td[i] == (
        m.ta[i] + m.v[i] * m.Mstop[i] + m.Q_nom[i] * m.y[i] + m.tauc[i] + m.taub[i] + m.taur[i]
        + m.sigma[i] * m.Mseq[i]))
    if d["L"]:
        m.td_L = pyo.Constraint(m.Lset, rule=lambda m, i: m.td[i] == (
            m.ta[i] + m.Mlay[i] * _xsum(m, i) + m.taub[i] + m.taur[i]))
    lb_t = d.get("lb_t", {})

    def early(m, i):
        M_i = pyo.value(m.Wha[i]) - float(lb_t.get(i, 0.0))
        return skip if M_i <= 1e-9 else m.ta[i] >= m.Wha[i] - M_i * m.delta[i]
    m.tw_early = pyo.Constraint(m.Cset, rule=early)
    m.tw_late = pyo.Constraint(m.Cset, rule=lambda m, i: m.ta[i] <= m.Whf[i] + m.H * m.delta[i])


def add_valid_inequalities(m, d, init_state=None, rho2_limit=None):
    """Valid inequalities on the number of breaks, rests and charges."""
    N, I, D = d["N"], list(d["I"]), d["D"]
    usable = d["Ecap"] - d["Emin"]
    sd0 = float(init_state.get("sd", 0.0)) if init_state else 0.0
    h0 = float(init_state.get("h", 0.0)) if init_state else 0.0
    t0 = float(init_state["ta"]) if init_state else float(d.get("t0", d.get("T_START", 8.0)))
    rho2_limit = int(d["rho_bar"]) if rho2_limit is None else rho2_limit
    t_cd, t_sd = float(pyo.value(m.Tdrv_cons)), float(pyo.value(m.Tdrv_sh2))
    t_s1, t_s2 = float(pyo.value(m.Tspr1)), float(pyo.value(m.Tspr2))
    skip = pyo.Constraint.Skip

    if list(m.Kset):                             # tighter than pwl_no_free_charge
        m.pwl_no_free_charge.deactivate()
        m.vi1 = pyo.Constraint(m.Kset, rule=lambda m, i: m.ed[i] - m.ea[i] <= usable * m.y[i])

    def prefix(limit, start=0.0, minus=0):
        out, cum = {}, start
        for i in I:
            if i > 0:
                cum += D.get(i - 1, 0.0)
            rhs = max(0, math.ceil(cum / limit) - 1) - minus
            if rhs > 0 and i > 0:
                out[i] = int(rhs)
        return out

    rests = prefix(t_sd)                         # rests needed before stop i
    m.vi3 = pyo.Constraint(m.I, rule=lambda m, i: skip if i not in rests else
                           sum(_rho(m, l) for l in I if l < i) >= rests[i])
    resets = prefix(t_cd)                        # continuous-driving resets
    m.vi4 = pyo.Constraint(m.I, rule=lambda m, i: skip if i not in resets else
                           sum(_ri(m, l) for l in I if l < i) >= resets[i])
    n_rho = max(0, math.ceil((sum(D.get(i, 0.0) for i in range(N)) + sd0) / t_sd) - 1)
    if n_rho > 0:
        m.vi5 = pyo.Constraint(expr=sum(_rho(m, i) for i in I) >= n_rho)
    regular = prefix(t_sd, start=sd0, minus=rho2_limit)   # beyond the reduced budget
    if regular:
        m.vi6 = pyo.Constraint(m.I, rule=lambda m, i: skip if i not in regular else
                               sum(m.rho1[l] for l in I if l < i) >= regular[i])
    sub = init_state is not None
    m.vi7 = pyo.Constraint(m.I, rule=lambda m, i: skip if i <= 0 else (
        m.ta[i] - t0 - sum(m.taur[l] for l in I if l < i)
        <= t_s1 * sum(m.rho1[l] for l in I if l < i) + t_s2 * sum(m.rho2[l] for l in I if l < i)
        + (t_s1 if (i == N and not sub) else t_s2) - h0))

    # a stretch that needs more than a full battery needs a charge inside it
    cuts = []
    for a in range(N):
        seg = 0.0
        for b in range(a + 1, N + 1):
            seg += d["E"].get(b - 1, 0.0)
            rhs = math.ceil(max(0.0, (seg - usable) / usable))
            win = [i for i in d["K"] if a <= i <= b]
            if rhs > 0 and len(win) >= rhs:
                cuts.append((a, b, win, int(rhs)))
    cuts.sort(key=lambda c: -c[3])
    for a, b, win, rhs in cuts[:50]:
        setattr(m, f"vi_win_{a}_{b}", pyo.Constraint(expr=sum(m.y[i] for i in win) >= rhs))


def _common(m, d, N, rho2_limit, ext_budget, sub):
    _energy(m, N)
    _time(m, N, d)
    _modes(m)
    _charging(m, d["K"], d["R"], d["Rseg"])
    _breaks_rests(m, N, d["I"], d["K"], rho2_limit)
    _hos(m, N, d["I"], d["C"], d["K"], d["S"], d.get("M_lay") or {}, sub, ext_budget)


def build_model(d: dict) -> pyo.ConcreteModel:
    """Full route 0..N from the departure."""
    m = pyo.ConcreteModel()
    _params(m, d)
    _vars(m)
    N = d["N"]
    m.obj = pyo.Objective(expr=m.ta[N] + m.beta * sum(m.delta[i] for i in d["C"]),
                          sense=pyo.minimize)
    for i in d["I"]:
        m.ta[i].setlb(d["lb_t"].get(i, 0.0))
    m.init_ta = pyo.Constraint(expr=m.ta[0] == d.get("T_START", 0.0))
    m.init_ea = pyo.Constraint(expr=m.ea[0] == m.E0)
    for v in ("cd", "sd", "sw", "phi", "h", "z"):
        setattr(m, f"init_{v}", pyo.Constraint(expr=getattr(m, v)[0] == 0))
    for v in (m.x_b45, m.x_b15, m.x_b30, m.rho1, m.rho2):
        v[0].fix(0)
        v[N].fix(0)
    for v in (m.taub, m.taur):
        v[0].fix(0)
        v[N].fix(0)
    m.td_orig = pyo.Constraint(expr=m.td[0] == m.ta[0])
    m.td_dest = pyo.Constraint(expr=m.td[N] == m.ta[N])
    m.soc_nc_orig = pyo.Constraint(expr=m.ed[0] == m.ea[0])
    m.soc_nc_dest = pyo.Constraint(expr=m.ed[N] == m.ea[N])
    _common(m, d, N, int(d["rho_bar"]), int(d["ext_bar"]), sub=False)
    m.spread_term = pyo.Constraint(expr=m.h[N] <= m.Tspr1)   # last shift ends with a regular rest
    return m


def make_subproblem_data(fd: dict, start: int, end: int, init: dict, D=None, E=None) -> dict:
    """The window [start, end] in local indices; D / E are scenario travel
    times and energies (None: nominal)."""
    H = end - start
    loc = lambda S: [j for j in range(H + 1) if start + j in S]   # noqa: E731
    C_loc, K_loc, L_loc = loc(fd["_C"]), loc(fd["_K"]), loc(fd["_L"])
    D_src = D if D is not None else fd["D"]
    E_src = E if E is not None else fd["E"]
    D_loc = {j: D_src.get(start + j, 0.0) for j in range(H)}
    E_loc = {j: E_src.get(start + j, 0.0) for j in range(H)}
    q = fd.get("la_energy_quantile")
    if E is None and q:
        # the nominal plan whose charge is executed: size it for the legs up
        # to the next charger at the q-quantile of consumption
        nxt = next((g for g in range(start + 1, fd["N"] + 1) if g in fd["_K"]), fd["N"])
        for j in range(H):
            g = start + j
            if g >= nxt:
                break
            L, dd = fd["km"].get(g), fd["D"].get(g)
            if L and dd:
                E_loc[j] = max(E_loc[j], energy_at_quantile(
                    L, dd, q, fd.get("la_energy_cv", TRAVEL_TIME_CV)))
    lb_t, ub_t = compute_time_bounds(
        list(range(H + 1)), C_loc, K_loc, D_loc,
        {j: fd["S"].get(start + j, 0.0) for j in C_loc},
        {j: fd["Q"].get(start + j, 0.0) for j in K_loc},
        slowest_curve(fd), fd["T_hor"], t0=init["ta"],
        Man_default=fd["M"].get(start, 5.0 / 60))
    sub = dict(
        N=H, I=list(range(H + 1)), C=C_loc, K=K_loc, L=L_loc, R=fd["R"], Rseg=fd["Rseg"],
        D=D_loc, E=E_loc,
        S={j: fd["S"].get(start + j, 0.0) for j in C_loc},
        Q={j: fd["Q"].get(start + j, 0.0) for j in K_loc},
        M_stop={j: fd["M_stop"].get(start + j, 0.0) for j in K_loc},
        M_seq={j: fd["M_seq"].get(start + j, 0.0) for j in K_loc},
        M_lay={j: fd["M_lay"].get(start + j, 0.0) for j in L_loc},
        Wha={j: fd["Wha"][start + j] for j in C_loc if start + j in fd["Wha"]},
        Whf={j: fd["Whf"][start + j] for j in C_loc if start + j in fd["Whf"]},
        t0=init["ta"], H=fd["H"], beta=fd.get("beta", BETA_TW),
        E0=init["ea"], Ecap=fd["Ecap"], Emin=fd["Emin"], Ebar=fd["Ebar"], Tbar=fd["Tbar"],
        T_hor=fd["T_hor"], lb_t=lb_t, ub_t=ub_t, rho_bar=fd["rho_bar"], ext_bar=fd["ext_bar"],
        M_drv=fd["M_drv"], M_sd=fd["M_sd"], M_sw=fd["M_sw"], M_h=fd["M_h"])
    for k in ("Tb45", "Tb15", "Tb30", "Tr1", "Tr2", "Tdrv_cons", "Tdrv_sh1", "Tdrv_sh2",
              "Tspr1", "Tspr2"):
        sub[k] = fd[k]
    if fd.get("TbarK"):
        sub["TbarK"] = {j: curve_of(fd, start + j) for j in K_loc}
    return sub


def build_horizon_model(sub: dict, init: dict, action=None, rho2_left=3, ext_left=2):
    """The window model from the current state; `action` (if given) fixes the
    decision at local stop 0."""
    m = pyo.ConcreteModel()
    _params(m, sub)
    _vars(m)
    N, K = sub["N"], set(sub["K"])
    m.obj = pyo.Objective(expr=m.ta[N] + m.beta * sum(m.delta[i] for i in sub["C"]),
                          sense=pyo.minimize)
    for i in sub["I"]:
        m.ta[i].setlb(sub["lb_t"].get(i, 0.0))
    m.init_ta = pyo.Constraint(expr=m.ta[0] == init["ta"])
    m.init_ea = pyo.Constraint(expr=m.ea[0] == init["ea"])
    m.init_cd = pyo.Constraint(expr=m.cd[0] == init["cd"])
    m.init_sd = pyo.Constraint(expr=m.sd[0] == init["sd"])
    m.init_phi = pyo.Constraint(expr=m.phi[0] == init["phi"])
    m.init_sw = pyo.Constraint(expr=m.sw[0] == init["sw"])
    m.init_h = pyo.Constraint(expr=m.h[0] == init.get("h", 0.0))
    if action is not None:
        brk, rst = action.get("break_type"), action.get("rest_type")
        if 0 in K:
            m.fix_y0 = pyo.Constraint(expr=m.y[0] == int(action["y"]))
        m.fix_b45_0 = pyo.Constraint(expr=m.x_b45[0] == int(brk == "b45"))
        m.fix_b15_0 = pyo.Constraint(expr=m.x_b15[0] == int(brk == "b15"))
        m.fix_b30_0 = pyo.Constraint(expr=m.x_b30[0] == int(brk == "b30"))
        m.fix_rho1_0 = pyo.Constraint(expr=m.rho1[0] == int(rst == "r1"))
        m.fix_rho2_0 = pyo.Constraint(expr=m.rho2[0] == int(rst == "r2"))
    for name, v in (("b45", m.x_b45), ("b15", m.x_b15), ("b30", m.x_b30), ("rho1", m.rho1),
                    ("rho2", m.rho2), ("taub", m.taub), ("taur", m.taur)):
        setattr(m, f"fix_{name}_N", pyo.Constraint(expr=v[N] == 0))
    if N in K:
        m.fix_y_N = pyo.Constraint(expr=m.y[N] == 0)
    m.td_dest = pyo.Constraint(expr=m.td[N] == m.ta[N])
    m.soc_nc_dest = pyo.Constraint(expr=m.ed[N] == m.ea[N])
    _common(m, sub, N, rho2_left, ext_left, sub=True)
    add_valid_inequalities(m, sub, init_state=init, rho2_limit=rho2_left)
    return m


def _warm(m, sol):
    for s in sol:
        i = s.get("i")
        if i is None or i not in m.I:
            continue
        for var, key in ((m.ta, "ta"), (m.td, "td"), (m.ea, "ea"), (m.ed, "ed"), (m.cd, "cd"),
                         (m.sd, "sd"), (m.sw, "sw"), (m.h, "h"), (m.z, "z"), (m.taub, "taub"),
                         (m.taur, "taur"), (m.x_b45, "b45"), (m.x_b15, "b15"), (m.x_b30, "b30"),
                         (m.rho1, "rho1"), (m.rho2, "rho2")):
            var[i].set_value(s.get(key, 0.0))
        if i in m.Cset:
            m.delta[i].set_value(s.get("delta", 0.0))
        if i in m.Kset:
            m.y[i].set_value(s.get("y", 0.0))
            m.tauc[i].set_value(s.get("tauc", 0.0))
            m.g[i].set_value(s.get("g", 0.0))


def solve(m, time_limit, mip_gap=0.005, warm=False, options=None):
    """Solve quietly; returns the termination status as a string."""
    solver = apply_solver_threads(pyo.SolverFactory("gurobi"))
    solver.options["TimeLimit"] = time_limit
    solver.options["MIPGap"] = mip_gap
    for k, v in (options or {}).items():
        solver.options[k] = v
    sink = io.StringIO()
    try:
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            res = solver.solve(m, tee=False, warmstart=warm)
        return str(res.solver.termination_condition), res
    except RuntimeError:
        return "infeasible", None


def extract(m, d) -> list[dict]:
    """Per-stop solution (local indices for a sub-problem)."""
    C, K = set(d["C"]), set(d["K"])

    def val(x):
        try:
            v = pyo.value(x)
            return 0.0 if v is None else v
        except Exception:
            return 0.0
    out = []
    for i in d["I"]:
        y = round(val(m.y[i])) if i in K else 0
        out.append(dict(
            i=i, ta=val(m.ta[i]), td=val(m.td[i]), ea=val(m.ea[i]), ed=val(m.ed[i]),
            cd=val(m.cd[i]), sd=val(m.sd[i]), sw=val(m.sw[i]), h=val(m.h[i]),
            tauc=val(m.tauc[i]) if i in K else 0.0, tauq=d["Q"].get(i, 0.0) * y if i in K else 0.0,
            taub=val(m.taub[i]), taur=val(m.taur[i]), g=val(m.g[i]) if i in K else 0.0,
            delta=round(val(m.delta[i])) if i in C else 0, y=y,
            sigma=round(val(m.sigma[i])) if i in K else 0, z=round(val(m.z[i])),
            b45=round(val(m.x_b45[i])), b15=round(val(m.x_b15[i])), b30=round(val(m.x_b30[i])),
            rho1=round(val(m.rho1[i])), rho2=round(val(m.rho2[i]))))
    return out


def solve_horizon(fd, start, end, init, action=None, D=None, E=None, rho2_left=3,
                  ext_left=2, time_limit=300, warm=None) -> dict:
    """Build, solve and read one window; an infeasible window costs INFEASIBLE_PENALTY."""
    sub = make_subproblem_data(fd, start, end, init, D, E)
    m = build_horizon_model(sub, init, action, rho2_left, ext_left)
    if warm:
        _warm(m, warm)
    status, _ = solve(m, time_limit, warm=bool(warm))
    obj = None
    if status in ("optimal", "feasible", "maxTimeLimit"):
        try:
            obj = pyo.value(m.obj)
        except Exception:
            obj = None
    # a solve stopped by the time limit with an incumbent is used
    ok = status in ("optimal", "feasible") or (
        status == "maxTimeLimit" and obj is not None and math.isfinite(obj)
        and abs(obj) < INFEASIBLE_PENALTY / 2)
    if not ok:
        return dict(feasible=False, obj=INFEASIBLE_PENALTY, sol=[])
    return dict(feasible=True, obj=pyo.value(m.obj), sol=extract(m, sub))
