"""Model constants. Times in hours, energy in kWh, distances in km."""
from __future__ import annotations

import os
from math import erf, exp, log, sqrt

import numpy as np

# -- instance classes ---------------------------------------------------------
ROUTE_CLASSES = ["short", "medium", "long"]
CUST_CLASSES = ["few", "medium", "many"]
WINDOW_CLASSES = ["none", "tight", "medium", "large"]
ROUTE_TAG = {"short": "Rshort", "medium": "Rmedium", "long": "Rlong"}
CUST_TAG = {"few": "Cfew", "medium": "Cmedium", "many": "Cmany"}
WINDOW_TAG = {"none": "Tnone", "tight": "Ttight", "medium": "Tmedium", "large": "Tlarge"}
WINDOW_HALF_WIDTH = {"tight": (0.5, 1.0), "medium": (1.0, 3.0), "large": (3.0, 6.0)}
DISTANCES_CLASS = {"short": (800, 1200), "medium": (1500, 2500), "long": (3000, 4000)}
CUSTOMERS_PER_CLASS = {"few": (1, 3), "medium": (4, 6), "many": (7, 15)}

# -- energy consumption: ECR(v) = A/v + B + C v^2 (kWh/km), road-load model ----
VEH_MASS_KG = 40000.0
C_RR = 0.0055
FRONTAL_AREA_M2 = 10.0
RHO_AIR = 1.2
ETA_DRIVETRAIN = 0.85
P_AUX_KW = 3.2
C_D = 0.50
ECR_A = P_AUX_KW
ECR_B = C_RR * VEH_MASS_KG * 9.81 / 3600.0 / ETA_DRIVETRAIN
ECR_C = 0.5 * RHO_AIR * C_D * FRONTAL_AREA_M2 / 12.96 / 3600.0 / ETA_DRIVETRAIN
ECR_V_MIN, ECR_V_MAX = 20.0, 100.0
V_NOM = 80.0


def ecr(v_kmh: float) -> float:
    """Energy consumption rate (kWh/km) at speed v_kmh."""
    v = max(ECR_V_MIN, min(float(v_kmh), ECR_V_MAX))
    return ECR_A / v + ECR_B + ECR_C * v ** 2


# -- battery and charging curve -------------------------------------------------
BATTERY_CAPACITY = 500.0
SOC_MIN_FRAC = 0.20
EBAR_KNEE = 0.80
EBAR_FRACS = {0: 0.0, 1: EBAR_KNEE, 2: 1.0}
TAIL_C_RATE = 0.40              # acceptance above the knee, fraction of Ecap per hour
CHARGER_POWER_BASE_KW = 350.0


def charging_curve(power_kw: float, ecap: float = BATTERY_CAPACITY) -> dict:
    """Cumulative charging time (h) at each energy breakpoint of EBAR_FRACS:
    flat at the rated power up to the knee, then at the pack's tail acceptance."""
    p, ecap = float(power_kw), float(ecap)
    p_tail = min(p, TAIL_C_RATE * ecap)
    t = {0: 0.0}
    for r in sorted(EBAR_FRACS)[1:]:
        de = (EBAR_FRACS[r] - EBAR_FRACS[r - 1]) * ecap
        t[r] = t[r - 1] + de / (p if EBAR_FRACS[r] <= EBAR_KNEE + 1e-12 else p_tail)
    return t


# -- driving and working time (Reg. (EC) 561/2006, Dir. 2002/15/EC) -----------
Tb45, Tb15, Tb30 = 0.75, 0.25, 0.50
Tr1, Tr2 = 11.0, 9.0
Tdrv_cons = 4.5
Tdrv_sh1, Tdrv_sh2 = 9.0, 10.0
Twrk_cons2 = 9.0
T_SPR1, T_SPR2 = 13.0, 15.0     # spread before a regular / reduced daily rest
TWK_DRV = 56.0                  # weekly driving: a route must fit in one week
RHO_BAR = 3                     # reduced daily rests allowed
EXT_BAR = 2                     # 10 h driving days allowed

BETA_TW = 0.5                   # penalty (h) per customer served outside its window

# -- stops -----------------------------------------------------------------------
QUEUE_WAIT_MEAN_MIN, QUEUE_WAIT_STD_MIN = 10.0, 8.0
M_STOP_H = 10.0 / 60            # overhead of any activity at a charger
M_SEQ_H = 5.0 / 60              # leaving the bay between a charge and a break/rest
M_MAN_DEFAULT_H = 10.0 / 60
M_LAYBY_H = M_STOP_H
SERVICE_TIME_H = 0.5
CS_SPACING_KM = 60
T_START = 8.0
LAYBY_SPACING_KM = 25.0
LAYBY_MIN_LEG_H = 0.5

# -- travel times: xi = min(XI_MIN + eta, XI_MAX), eta lognormal, E[xi] = 1 ------
XI_MIN = V_NOM / 90.0           # speed limiter
XI_MAX = V_NOM / 50.0           # congested leg
TRAVEL_TIME_CV = 0.15

# Gurobi threads per solve (0 = Gurobi's default)
GUROBI_THREADS = int(os.environ.get("CAB_GRB_THREADS", "0") or 0)


def _phi(z):
    return 0.5 * (1.0 + erf(z / sqrt(2.0)))


def _probit(p):
    """Standard-normal quantile (Acklam's approximation)."""
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00)
    if p < 0.02425:
        q = sqrt(-2 * log(p))
        return ((((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])
                / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1))
    if p <= 1 - 0.02425:
        q = p - 0.5
        r = q * q
        return ((((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q
                / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1))
    q = sqrt(-2 * log(1 - p))
    return -((((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])
             / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1))


def _clipped_mean(mu, sigma):
    k = XI_MAX - XI_MIN
    d1 = (mu + sigma * sigma - log(k)) / sigma
    d2 = (mu - log(k)) / sigma
    m = exp(mu + 0.5 * sigma * sigma)
    return XI_MIN + m - (m * _phi(d1) - k * _phi(d2))


_LN = {}


def lognormal_params(cv: float = TRAVEL_TIME_CV):
    """(mu, sigma) of eta: sigma from the target cv, mu such that E[xi] = 1."""
    cv = float(cv)
    if cv not in _LN:
        m = 1.0 - XI_MIN
        s2 = log(1.0 + (cv / m) ** 2)
        sigma = sqrt(s2)
        lo, hi = log(m) - 0.5 * s2 - 0.5, log(m) - 0.5 * s2 + 0.5
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if _clipped_mean(mid, sigma) < 1.0:
                lo = mid
            else:
                hi = mid
        _LN[cv] = (0.5 * (lo + hi), sigma)
    return _LN[cv]


def xi_quantile(q: float, cv: float = TRAVEL_TIME_CV) -> float:
    if cv <= 0.0:
        return 1.0
    if q <= 0.0:
        return XI_MIN
    if q >= 1.0:
        return XI_MAX
    mu, sigma = lognormal_params(cv)
    return min(XI_MIN + exp(mu + sigma * _probit(q)), XI_MAX)


def energy_at_quantile(km_leg, d_nom, q, cv=TRAVEL_TIME_CV):
    """Leg energy at the q-quantile of consumption (fast legs consume more)."""
    if km_leg <= 0.0 or d_nom <= 0.0 or not q:
        return 0.0
    xi_lo = xi_quantile(1.0 - float(q), cv)
    return km_leg * ecr(km_leg / (d_nom * xi_lo)) if xi_lo > 0 else 0.0


def sample_multipliers(n_legs: int, rng, cv: float = TRAVEL_TIME_CV):
    """n_legs independent travel-time multipliers xi."""
    if n_legs <= 0:
        return np.array([])
    if cv <= 0.0:
        return np.ones(n_legs)
    z = rng.standard_normal(n_legs)
    mu, sigma = lognormal_params(cv)
    return np.minimum(XI_MIN + np.exp(mu + sigma * z), XI_MAX)


def draw_scenarios(fd: dict, start: int, end: int, n: int, cv: float, seed=None) -> list[dict]:
    """n draws {"D": {leg: h}, "E": {leg: kWh}} of the legs [start, end); the
    energy of a leg follows from its speed."""
    rng = np.random.default_rng(seed)
    legs = list(range(start, min(end, fd["N"])))
    out = []
    for _ in range(n):
        xi = sample_multipliers(len(legs), rng, cv=cv)
        D, E = {}, {}
        for j, leg in enumerate(legs):
            d = fd["D"].get(leg, 0.0) * float(xi[j])
            L = fd["km"].get(leg, fd["D"].get(leg, 0.0) * V_NOM)
            D[leg], E[leg] = d, L * ecr(L / d if d > 0 else V_NOM)
        out.append(dict(D=D, E=E))
    return out


def apply_solver_threads(solver):
    if GUROBI_THREADS:
        solver.options["Threads"] = GUROBI_THREADS
    return solver
