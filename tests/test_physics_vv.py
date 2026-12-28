"""
Formal Verification & Validation (V&V) suite for AETHER-Planet.
Run with:
    pytest tests/test_physics_vv.py
or directly:
    python tests/test_physics_vv.py
"""

import math
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "engine"))

from physics.escape_regimes import compute_escape_rates, F_XUV_EARTH
from physics.parker_wind import solve_parker_wind
from inference.mcmc_retrieval import run_mcmc_retrieval


def _boris_step(x, v, E, B, qm, dt):
    vm = v + 0.5 * qm * dt * E
    t = 0.5 * qm * dt * B
    s = 2.0 * t / (1.0 + np.dot(t, t))
    vp = vm + np.cross(vm, t)
    v_new = vm + np.cross(vp, s) + 0.5 * qm * dt * E
    return x + v_new * dt, v_new


def test_boris_energy_conservation_pure_b():
    """Verify symplectic Boris preserves kinetic energy to <1e-12 over 10,000 steps."""
    x = np.array([1.0, 0.0, 0.0])
    v = np.array([0.0, 1.5, 0.4])
    E = np.zeros(3)
    B = np.array([0.0, 0.0, 2.0])
    ke0 = 0.5 * float(np.dot(v, v))
    for _ in range(10000):
        x, v = _boris_step(x, v, E, B, qm=1.0, dt=0.05)
    rel_err = abs(0.5 * float(np.dot(v, v)) - ke0) / ke0
    assert rel_err < 1e-12, f"Boris energy drift too large: {rel_err}"


def test_boris_exb_drift_exact():
    """Verify exact E x B drift velocity magnitude |E x B| / B^2."""
    E = np.array([0.0, 0.2, 0.0])
    B = np.array([0.0, 0.0, 2.0])
    v_exb_exact = np.cross(E, B) / np.dot(B, B)  # [0.1, 0, 0]
    x = np.zeros(3)
    v = np.array([0.1, 0.5, 0.0])
    vs = []
    for _ in range(2000):
        x, v = _boris_step(x, v, E, B, qm=1.0, dt=0.05)
        vs.append(v.copy())
    v_mean = np.mean(vs, axis=0)
    assert abs(v_mean[0] - v_exb_exact[0]) < 0.02, f"E x B drift mismatch: {v_mean[0]}"


def test_parker_wind_sonic_point_regularity():
    """Verify transonic Parker wind crosses M=1 cleanly with negligible residual."""
    res = solve_parker_wind(m_earth=0.692, r_earth=0.920, t_wind_k=3200.0)
    assert res["max_ode_residual"] < 1e-8, f"ODE residual too high: {res['max_ode_residual']}"
    assert res["mach"][0] < 1.0 and res["mach"][-1] > 1.0, "Wind must transition subsonic -> supersonic"


def test_escape_regime_monotonicity():
    """Verify hydrodynamic escape rate increases monotonically with XUV flux."""
    low = compute_escape_rates(1.0, 1.0, 1.0, 1.0, F_XUV_EARTH, 1361.0, steam_or_h_rich=True)
    high = compute_escape_rates(1.0, 1.0, 1.0, 1.0, F_XUV_EARTH * 100.0, 1361.0, steam_or_h_rich=True)
    assert high["hydro_total_kg_s"] > low["hydro_total_kg_s"]


def test_mcmc_acceptance_and_bounds():
    """Verify MCMC posterior stays in physical bounds with healthy acceptance rate."""
    out = run_mcmc_retrieval(n_samples=3000, burn_in=800)
    assert 0.15 <= out["acceptance_rate"] <= 0.65
    assert 0.02 <= out["init_oceans_median"] <= 1.20
    assert 0.03 <= out["eta_median"] <= 0.35


if __name__ == "__main__":
    tests = [
        test_boris_energy_conservation_pure_b,
        test_boris_exb_drift_exact,
        test_parker_wind_sonic_point_regularity,
        test_escape_regime_monotonicity,
        test_mcmc_acceptance_and_bounds,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print("All 5 physics V&V tests passed.")
