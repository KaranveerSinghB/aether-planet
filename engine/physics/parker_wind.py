"""
1D steady-state isothermal transonic Parker Wind hydrodynamic solver.
Solves u(r) from the subsonic base through the critical sonic point r_s = GM / (2 c_s^2).
"""

import math
from typing import Dict

import numpy as np

G_CONST = 6.67430e-11
K_B = 1.380649e-23
AMU = 1.660539e-27
M_EARTH = 5.9722e24
R_EARTH = 6.371e6


def _parker_mach_newton(rhs: float, supersonic: bool) -> float:
    """Solve y - ln(y) = rhs (where y = M^2) for Mach number M."""
    rhs_safe = max(1.0 + 1e-12, rhs)
    if rhs_safe - 1.0 < 1e-10:
        return 1.0

    def f(y: float) -> float:
        return y - math.log(max(y, 1e-300)) - rhs_safe

    if supersonic:
        lo, hi = 1.0, max(2.0, rhs_safe + math.log(max(rhs_safe, 2.0)) + 2.0)
        while f(hi) < 0.0:
            hi *= 2.0
    else:
        lo, hi = math.exp(-min(rhs_safe, 650.0)), 1.0
        while f(lo) < 0.0 and lo > 1e-300:
            lo *= 0.5

    # Safeguarded Newton-Raphson with bisection bracket
    y = 0.5 * (lo + hi)
    for _ in range(80):
        val = f(y)
        if abs(val) < 1e-12:
            break
        if (supersonic and val < 0.0) or (not supersonic and val > 0.0):
            lo = y
        else:
            hi = y
        df = 1.0 - 1.0 / max(y, 1e-300)
        if abs(df) > 1e-12:
            y_new = y - val / df
            if lo < y_new < hi:
                y = y_new
                continue
        y = 0.5 * (lo + hi)
    return math.sqrt(max(y, 1e-300))


def solve_parker_wind(
    m_earth: float = 0.692,
    r_earth: float = 0.920,
    t_wind_k: float = 3200.0,
    mu_amu: float = 1.0,
    rho_base_kg_m3: float = 1.0e-12,
    n_points: int = 180,
) -> Dict[str, object]:
    """Compute transonic velocity, Mach number, density profile, and mass-loss rate."""
    m_p = m_earth * M_EARTH
    r_p = r_earth * R_EARTH
    c_s = math.sqrt(K_B * t_wind_k / (mu_amu * AMU))
    r_s = (G_CONST * m_p) / (2.0 * c_s * c_s)
    r_s_rp = r_s / r_p

    r_max_rp = max(8.0, 2.6 * r_s_rp)
    r_rp = np.linspace(1.0, r_max_rp, n_points)
    mach = np.zeros_like(r_rp)

    for i, r_norm in enumerate(r_rp):
        r = r_norm * r_p
        # 4 ln(r/r_s) + 4 (r_s/r) - 3
        rhs = 4.0 * math.log(r / r_s) + 4.0 * (r_s / r) - 3.0
        mach[i] = _parker_mach_newton(rhs, supersonic=(r >= r_s))

    u_ms = mach * c_s
    # Steady mass flux Mdot = 4 pi r^2 rho u = constant
    mdot_kg_s = float(4.0 * math.pi * (r_p ** 2) * rho_base_kg_m3 * u_ms[0])
    rho_kg_m3 = mdot_kg_s / (4.0 * math.pi * ((r_rp * r_p) ** 2) * np.maximum(u_ms, 1e-12))

    # Residual check: M^2 - ln(M^2) - (4 ln(r/r_s) + 4 r_s/r - 3)
    rhs_arr = 4.0 * np.log((r_rp * r_p) / r_s) + 4.0 * (r_s / (r_rp * r_p)) - 3.0
    max_residual = float(np.max(np.abs((mach ** 2) - np.log(np.maximum(mach ** 2, 1e-300)) - rhs_arr)))

    return {
        "r_rp": r_rp,
        "mach": mach,
        "u_kms": u_ms / 1000.0,
        "rho_kg_m3": rho_kg_m3,
        "sound_speed_kms": c_s / 1000.0,
        "sonic_radius_rp": r_s_rp,
        "mdot_kg_s": mdot_kg_s,
        "max_ode_residual": max_residual,
    }
