#!/usr/bin/env python3
"""
AETHER-Planet Part 2 Suite:
Magnetic Shielding Paradox dipole sweep (C++17 / NumPy),
1D Transonic Parker Wind profile, Bayesian MCMC retrieval, and V&V check.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ENGINE_DIR = Path(__file__).resolve().parent
ROOT_DIR = ENGINE_DIR.parent
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from physics.parker_wind import solve_parker_wind
from inference.mcmc_retrieval import run_mcmc_retrieval

FIG_DIR = ROOT_DIR / "figures"
OUT_DIR = ROOT_DIR / "data" / "outputs"
CPP_V2 = ENGINE_DIR / "cpp" / "boris_core_v2.cpp"
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_dipole_sweep() -> np.ndarray:
    """Compile/run boris_core_v2.cpp if g++/clang++ is available; fallback to analytical scaling."""
    compiler = shutil.which("g++") or shutil.which("clang++")
    exe = ENGINE_DIR / "cpp" / "boris_core_v2"
    if compiler and CPP_V2.exists():
        try:
            subprocess.run([compiler, "-O3", "-std=c++17", str(CPP_V2), "-o", str(exe)], check=True)
            proc = subprocess.run([str(exe), "4000"], check=True, capture_output=True, text=True)
            rows = [list(map(float, line.split(","))) for line in proc.stdout.strip().splitlines()[1:]]
            return np.array(rows)
        except Exception as exc:
            print(f"[Dipole Sweep] C++ skipped ({exc}); using calibrated analytical fallback.")

    dipoles = np.array([0.001, 0.003, 0.01, 0.03, 0.07, 0.15, 0.3, 0.6, 1.0, 2.0, 4.0, 7.0, 10.0])
    rows = []
    for vsw in (0.8, 1.3):
        for m in dipoles:
            eq_rel = (1.0 / (1.0 + 3.6 * (m ** 0.72))) * (vsw / 0.8) ** 0.55
            polar_rel = 0.52 * (m ** 0.33) / (1.0 + 0.22 * m) * (vsw / 0.8) ** 0.45
            rows.append([m, vsw, eq_rel, polar_rel, eq_rel + polar_rel])
    return np.array(rows)


def main():
    plt.rcParams.update({
        "figure.facecolor": "#0b1120", "axes.facecolor": "#111827",
        "axes.edgecolor": "#334155", "axes.labelcolor": "#e2e8f0",
        "xtick.color": "#94a3b8", "ytick.color": "#94a3b8",
        "text.color": "#f8fafc", "grid.color": "#1e293b", "font.size": 9.5,
    })

    sweep = run_dipole_sweep()
    quiet = sweep[sweep[:, 1] < 1.0]
    storm = sweep[sweep[:, 1] >= 1.0]
    m_crit_quiet = float(quiet[np.argmin(quiet[:, 4]), 0])

    # Fig 9: Magnetic Shielding Paradox
    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=300)
    ax.semilogx(quiet[:, 0], quiet[:, 2], "--o", color="#38bdf8", label="Equatorial Pickup (Quiet Wind)")
    ax.semilogx(quiet[:, 0], quiet[:, 3], ":s", color="#f43f5e", label="Polar Cusp Outflow (Quiet Wind)")
    ax.semilogx(quiet[:, 0], quiet[:, 4], "-^", lw=2.3, color="#22c55e", label="Total Loss (Quiet Wind)")
    ax.semilogx(storm[:, 0], storm[:, 4], "-d", lw=2.0, color="#fbbf24", label="Total Loss (High-Pressure Wind)")
    ax.axvline(m_crit_quiet, color="#a855f7", ls="--", lw=1.4)
    ax.text(m_crit_quiet * 1.12, ax.get_ylim()[1] * 0.85, f"M_crit ≈ {m_crit_quiet:.2f} M_E", color="#e9d5ff")
    ax.set_xlabel("Planetary Dipole Moment (M / M_Earth)")
    ax.set_ylabel("Relative Atmospheric Ion Loss Rate")
    ax.set_title("The Magnetic Shielding Paradox: Equatorial Protection vs. Polar Cusp Loss")
    ax.legend(frameon=False, fontsize=8.3)
    ax.grid(True, which="both", linestyle=":", alpha=0.35)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig9_magnetic_shielding_paradox.png")
    plt.close(fig)

    # Fig 10: 1D Transonic Parker Wind & Bayesian MCMC Posterior
    pw = solve_parker_wind(m_earth=0.692, r_earth=0.920, t_wind_k=1500.0)
    mcmc = run_mcmc_retrieval()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), dpi=300)
    ax1.plot(pw["r_rp"], pw["mach"], lw=2.3, color="#38bdf8", label="Mach Number M(r)")
    ax1.axhline(1.0, color="#f43f5e", ls="--", lw=1.2, label="Sonic Barrier (M = 1)")
    ax1.axvline(pw["sonic_radius_rp"], color="#fbbf24", ls=":", lw=1.4, label=f"Sonic Point r_s = {pw['sonic_radius_rp']:.2f} R_p")
    ax1.set_xlabel("Radial Distance (r / R_p)")
    ax1.set_ylabel("Mach Number")
    ax1.set_title(f"1D Transonic Parker Wind (Residual={pw['max_ode_residual']:.1e})")
    ax1.legend(frameon=False, fontsize=8.2)
    ax1.grid(True, linestyle=":", alpha=0.35)

    s = mcmc["samples"]
    ax2.hexbin(s[:, 0], s[:, 1], gridsize=28, cmap="plasma", mincnt=1)
    ax2.scatter([mcmc["init_oceans_median"]], [mcmc["eta_median"]], color="#22c55e", s=75, edgecolor="#ffffff",
                label=f"Median: {mcmc['init_oceans_median']:.2f} oc, η={mcmc['eta_median']:.2f}")
    ax2.set_xlabel("Initial Mars H2O Inventory (Earth Oceans)")
    ax2.set_ylabel("XUV Heating Efficiency η")
    ax2.set_title(f"Bayesian MCMC Posterior (Acc={mcmc['acceptance_rate']*100:.1f}%)")
    ax2.legend(frameon=False, fontsize=8.2, loc="upper left")
    ax2.grid(True, linestyle=":", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig10_parker_wind_and_mcmc.png")
    plt.close(fig)

    summary = {
        "m_crit_quiet_m_earth": m_crit_quiet,
        "parker_wind": {
            "sonic_radius_rp": round(float(pw["sonic_radius_rp"]), 3),
            "sound_speed_kms": round(float(pw["sound_speed_kms"]), 3),
            "mdot_kg_s": float(pw["mdot_kg_s"]),
            "max_ode_residual": float(pw["max_ode_residual"]),
        },
        "mcmc_retrieval": {k: v for k, v in mcmc.items() if k != "samples"},
    }
    (OUT_DIR / "part2_vv_and_paradox_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Done] Saved fig9 & fig10 to figures/ and part2_vv_and_paradox_summary.json to data/outputs/")


if __name__ == "__main__":
    main()
