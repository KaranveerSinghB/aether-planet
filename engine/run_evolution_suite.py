#!/usr/bin/env python3
"""
AETHER-Planet Part 1 Research Suite:
Multi-Regime Escape, 4.5-Gyr Geological Evolution, Fulton Radius Valley,
and 24-World Real Exoplanet + JWST Scorecard.

Run directly:
    python engine/run_evolution_suite.py
Optional live NASA Exoplanet Archive expansion:
    python engine/run_evolution_suite.py --fetch-nasa
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ENGINE_DIR = Path(__file__).resolve().parent
ROOT_DIR = ENGINE_DIR.parent
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from catalog.exoplanet_benchmark import BENCHMARK_CATALOG, run_catalog_benchmark
from evolution.geological_integrator import evolve_terrestrial_world, simulate_radius_valley
from physics.escape_regimes import compute_escape_rates, compute_regime_curves

FIG_DIR = ROOT_DIR / "figures"
OUT_DIR = ROOT_DIR / "data" / "outputs"
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _setup_dark_style():
    plt.rcParams.update({
        "figure.facecolor": "#0b1120",
        "axes.facecolor": "#111827",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#e2e8f0",
        "xtick.color": "#94a3b8",
        "ytick.color": "#94a3b8",
        "text.color": "#f8fafc",
        "grid.color": "#1e293b",
        "font.size": 9.5,
    })


def plot_fig5_escape_regimes() -> str:
    """Fig 5: Multi-regime escape curves + (Mass, XUV) regime dominance phase diagram."""
    curves = compute_regime_curves(m_earth=0.692, r_earth=0.920, a_au=0.02925, m_star_msun=0.0898)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=300)
    x = curves["xuv_wm2"]
    ax1.loglog(x, curves["energy_limited"], lw=2.2, color="#38bdf8", label="Energy-Limited (∝ F_XUV)")
    ax1.loglog(x, curves["rad_recomb"], lw=2.2, ls="--", color="#f43f5e", label="Rad/Recomb-Limited (∝ F_XUV^0.5)")
    ax1.loglog(x, curves["diffusion"], lw=2.0, color="#fbbf24", label="Diffusion-Limited (Hunten Cap)")
    ax1.loglog(x, np.maximum(curves["jeans"], 1e-6), lw=1.8, color="#22c55e", label="Jeans Thermal Escape")
    ax1.loglog(x, curves["nonthermal"], lw=1.8, ls=":", color="#c084fc", label="Photochemical + Ion Sputtering")
    ax1.axvline(4.64e-3, color="#94a3b8", ls="--", lw=1.0, alpha=0.7)
    ax1.text(5.5e-3, 2e7, "Modern Earth\nXUV", color="#cbd5e1", fontsize=8)
    ax1.axvline(10.0, color="#f43f5e", ls=":", lw=1.0, alpha=0.7)
    ax1.text(12.0, 2e2, "RR Turnover\n(10 W/m²)", color="#fda4af", fontsize=8)
    ax1.set_ylim(1e-3, 1e9)
    ax1.set_xlabel("Stellar XUV Flux F_XUV (W/m²)")
    ax1.set_ylabel("Atmospheric Mass-Loss Rate (kg/s)")
    ax1.set_title("Multi-Regime Escape Channels (TRAPPIST-1 e Benchmark)")
    ax1.legend(frameon=False, fontsize=8, loc="lower right")
    ax1.grid(True, which="both", linestyle=":", alpha=0.35)

    # Panel 2: Mass vs XUV dominant escape rate contour map
    m_grid = np.geomspace(0.08, 12.0, 55)
    f_grid = np.geomspace(1e-3, 2e2, 55)
    M, F = np.meshgrid(m_grid, f_grid)
    Z_log_mdot = np.zeros_like(M)

    for i in range(F.shape[0]):
        for j in range(M.shape[1]):
            m_val = float(M[i, j])
            r_val = m_val ** 0.27
            res = compute_escape_rates(
                m_earth=m_val, r_earth=r_val, a_au=0.05, m_star_msun=0.3,
                f_xuv_wm2=float(F[i, j]), f_bol_wm2=1400.0,
                dipole_rel_earth=0.1, steam_or_h_rich=True,
            )
            Z_log_mdot[i, j] = np.log10(max(res["total_h_loss_kg_s"] + res["total_o_loss_kg_s"], 1e-2))

    cf = ax2.contourf(M, F, Z_log_mdot, levels=20, cmap="magma")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Planetary Mass (M_Earth)")
    ax2.set_ylabel("Stellar XUV Flux F_XUV (W/m²)")
    ax2.set_title("Total Escape Rate log10(kg/s) Across Mass–XUV Space")
    fig.colorbar(cf, ax=ax2, label="log10(Mass-Loss Rate [kg/s])")

    # Overlay anchor planets
    anchors = [("Mars", 0.107, 0.002), ("Earth", 1.0, 0.0046), ("Venus", 0.815, 0.009),
               ("TRAPPIST-1 e\n(Early)", 0.692, 4.5), ("LHS 1140 b", 5.6, 0.04)]
    for lbl, mv, fv in anchors:
        ax2.scatter([mv], [fv], color="#38bdf8", edgecolor="#ffffff", s=55, zorder=5)
        ax2.annotate(lbl, (mv, fv), xytext=(5, 4), textcoords="offset points", fontsize=7.5, color="#f8fafc")
    ax2.grid(True, which="both", linestyle=":", alpha=0.25)

    fig.tight_layout()
    out_path = FIG_DIR / "fig5_escape_regimes_map.png"
    fig.savefig(out_path)
    plt.close(fig)
    return str(out_path)


def plot_fig6_geological_evolution(evo_tracks: Dict[str, Dict]) -> str:
    """Fig 6: 4.5-Gyr coupled evolution of XUV, water oceans, abiotic O2, and D/H."""
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.8), dpi=300)
    colors = {
        "Mars": "#ef4444",
        "Venus": "#f97316",
        "Earth": "#22c55e",
        "TRAPPIST-1 e": "#38bdf8",
        "Proxima Cen b": "#c084fc",
    }

    for name, tr in evo_tracks.items():
        c = colors[name]
        t = tr["t_gyr"]
        axes[0, 0].loglog(t, tr["xuv_wm2"], lw=2.1, color=c, label=name)
        axes[0, 1].semilogx(t, tr["oceans"], lw=2.1, color=c, label=name)
        axes[1, 0].semilogx(t, tr["o2_bar"], lw=2.1, color=c, label=name)
        axes[1, 1].loglog(t, tr["dh_vsmow"], lw=2.1, color=c, label=name)

    axes[0, 0].set_title("(a) Host-Star XUV Irradiation Track")
    axes[0, 0].set_ylabel("F_XUV (W/m²)")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower left")

    axes[0, 1].set_title("(b) Surface H2O Inventory Evolution")
    axes[0, 1].set_ylabel("Remaining Water (Earth Oceans)")

    axes[1, 0].set_title("(c) Abiotic O2 Buildup (Post-Crustal Sink)")
    axes[1, 0].set_xlabel("System Age (Gyr)")
    axes[1, 0].set_ylabel("Abiotic O2 Pressure (bar)")

    axes[1, 1].set_title("(d) D/H Isotope Fractionation (Rayleigh Distillation)")
    axes[1, 1].set_xlabel("System Age (Gyr)")
    axes[1, 1].set_ylabel("D/H Enrichment (× VSMOW)")
    axes[1, 1].axhline(6.0, color="#ef4444", ls="--", lw=1.0, alpha=0.65)
    axes[1, 1].text(0.013, 7.2, "MAVEN Mars (~5-8×)", color="#fca5a5", fontsize=7.5)
    axes[1, 1].axhline(120.0, color="#f97316", ls="--", lw=1.0, alpha=0.65)
    axes[1, 1].text(0.013, 145.0, "Pioneer Venus (~100-150×)", color="#fdba74", fontsize=7.5)

    for ax in axes.flat:
        ax.grid(True, which="both", linestyle=":", alpha=0.35)

    fig.tight_layout()
    out_path = FIG_DIR / "fig6_geological_evolution_4p5gyr.png"
    fig.savefig(out_path)
    plt.close(fig)
    return str(out_path)


def plot_fig7_radius_valley(rv: Dict[str, np.ndarray]) -> str:
    """Fig 7: 1,200-planet photoevaporation synthesis reproducing the Fulton Radius Valley."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=300,
                                   gridspec_kw={"width_ratios": [1.45, 1.0]})

    sc = ax1.scatter(
        rv["periods_d"], rv["final_radii_re"],
        c=np.log10(np.maximum(rv["final_f_env"], 1e-4)),
        cmap="plasma", s=14, alpha=0.78, vmin=-4.0, vmax=-1.0
    )
    # Empirical Van Eylen et al. (2018) Radius Valley slope: log10(R) = -0.09*log10(P) + 0.37
    p_line = np.geomspace(1.5, 95.0, 100)
    r_valley = (10.0 ** 0.37) * (p_line ** -0.09)
    ax1.plot(p_line, r_valley, "--", color="#22d3ee", lw=2.2, label="Van Eylen+ (2018) Valley (R ∝ P^-0.09)")
    ax1.set_xscale("log")
    ax1.set_ylim(0.85, 4.2)
    ax1.set_xlabel("Orbital Period (days)")
    ax1.set_ylabel("Final Planet Radius at 5 Gyr (R_Earth)")
    ax1.set_title(f"Photoevaporation Population Synthesis (N={len(rv['periods_d'])}, Stripped={rv['stripped_fraction']*100:.1f}%)")
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.colorbar(sc, ax=ax1, label="log10(Retained H/He Fraction)")
    ax1.grid(True, which="both", linestyle=":", alpha=0.35)

    bins = np.linspace(0.9, 3.8, 30)
    ax2.hist(rv["final_radii_re"], bins=bins, orientation="horizontal", color="#38bdf8", alpha=0.82, edgecolor="#0f172a")
    ax2.axhspan(1.55, 1.95, color="#f43f5e", alpha=0.18, label="Radius Valley (1.55–1.95 R_E)")
    ax2.set_ylim(0.85, 4.2)
    ax2.set_xlabel("Number of Planets")
    ax2.set_title(f"Bimodal Radius Distribution (Valley Ratio={rv['valley_depth_ratio']:.2f})")
    ax2.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax2.grid(True, linestyle=":", alpha=0.35)

    fig.tight_layout()
    out_path = FIG_DIR / "fig7_fulton_radius_valley.png"
    fig.savefig(out_path)
    plt.close(fig)
    return str(out_path)


def plot_fig8_exoplanet_scorecard(cat: Dict) -> str:
    """Fig 8: Cosmic Shoreline of 24 real worlds + JWST observational scorecard."""
    rows = cat["rows"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=300,
                                   gridspec_kw={"width_ratios": [1.25, 1.0]})

    for r in rows:
        v = r["v_esc_kms"]
        fx = max(r["cum_xuv_j_m2"], 1e12)
        obs = r["jwst_obs_class"]
        if obs == "Bare Rock":
            ax1.scatter([v], [fx], marker="x", s=70, lw=2.0, color="#f43f5e", zorder=5)
        elif obs == "Atmosphere":
            ax1.scatter([v], [fx], marker="*", s=110, color="#22c55e", edgecolor="#0f172a", zorder=6)
        else:
            ax1.scatter([v], [fx], marker="o", s=45, color="#38bdf8", alpha=0.85, zorder=4)

        if r["name"] in ("Earth", "Mars", "Venus", "TRAPPIST-1 b", "TRAPPIST-1 e",
                         "GJ 486 b", "LHS 1140 b", "LHS 3844 b", "K2-18 b", "Proxima Cen b"):
            ax1.annotate(r["name"], (v, fx), xytext=(5, 3), textcoords="offset points", fontsize=7.5, color="#e2e8f0")

    # Legend proxies
    ax1.scatter([], [], marker="*", s=95, color="#22c55e", label="Observed Atmosphere (JWST / Solar Sys)")
    ax1.scatter([], [], marker="x", s=65, lw=2.0, color="#f43f5e", label="Observed Bare Rock (JWST / Spitzer)")
    ax1.scatter([], [], marker="o", s=45, color="#38bdf8", label="Temperate / HZ Candidate (TBD)")

    vx = np.geomspace(2.0, 26.0, 100)
    shore = 6.0e15 * ((vx / 11.19) ** 4.0)
    ax1.loglog(vx, shore, "--", color="#fbbf24", lw=1.8, label="Cumulative XUV Shoreline (∝ v_esc^4)")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Planetary Escape Velocity v_esc (km/s)")
    ax1.set_ylabel("Cumulative Lifetime XUV Fluence (J/m²)")
    ax1.set_title(f"Real Exoplanet Cosmic Shoreline (JWST Match: {cat['matched_worlds']}/{cat['scored_worlds']} = {cat['scorecard_accuracy_pct']}%)")
    ax1.legend(frameon=False, fontsize=7.8, loc="lower right")
    ax1.grid(True, which="both", linestyle=":", alpha=0.35)

    # Panel 2: Key JWST targets bar chart of predicted surviving volatile pressure
    key_names = ["TRAPPIST-1 b", "TRAPPIST-1 c", "GJ 486 b", "LHS 3844 b",
                 "TRAPPIST-1 e", "Proxima Cen b", "LHS 1140 b", "55 Cnc e", "K2-18 b"]
    subset = [r for r in rows if r["name"] in key_names]
    names = [r["name"] for r in subset]
    co2_vals = [max(0.005, r["final_co2_bar"]) for r in subset]
    o2_vals = [max(0.0, r["final_o2_bar"]) for r in subset]
    y = np.arange(len(names))

    ax2.barh(y - 0.18, co2_vals, height=0.35, color="#38bdf8", label="Surviving CO2 (bar)")
    ax2.barh(y + 0.18, np.maximum(0.005, o2_vals), height=0.35, color="#c084fc", label="Abiotic O2 (bar)")
    ax2.set_xscale("log")
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"{r['name']} [{r['scorecard_match']}]" for r in subset], fontsize=8)
    ax2.set_xlabel("Predicted Surface Partial Pressure (bar)")
    ax2.set_title("JWST Target Atmospheric Survival Predictions")
    ax2.legend(frameon=False, fontsize=8, loc="lower right")
    ax2.grid(axis="x", which="both", linestyle=":", alpha=0.35)

    fig.tight_layout()
    out_path = FIG_DIR / "fig8_exoplanet_jwst_scorecard.png"
    fig.savefig(out_path)
    plt.close(fig)
    return str(out_path)


def main():
    parser = argparse.ArgumentParser(description="AETHER-Planet Part 1 Evolution & Exoplanet Suite")
    parser.add_argument("--fetch-nasa", action="store_true", help="Expand catalog via live NASA Exoplanet Archive TAP")
    parser.add_argument("--n-pop", type=int, default=1200, help="Number of synthetic planets for Radius Valley")
    args = parser.parse_args()

    _setup_dark_style()
    print("=== AETHER-Planet Part 1: Escape Regimes, 4.5-Gyr Evolution & Exoplanet Suite ===")

    # 1. Geological evolution tracks for 5 key anchor worlds
    target_names = {"Mars", "Venus", "Earth", "TRAPPIST-1 e", "Proxima Cen b"}
    evo_tracks = {}
    for cfg in BENCHMARK_CATALOG:
        if cfg.name in target_names:
            evo_tracks[cfg.name] = evolve_terrestrial_world(cfg, n_steps=160)
            tr = evo_tracks[cfg.name]
            print(
                f"[Evolution] {cfg.name:14s} | H2O={tr['final_oceans']:.3f} oc | "
                f"O2={tr['final_o2_bar']:6.2f} bar | CO2={tr['final_co2_bar']:5.2f} bar | "
                f"D/H={tr['final_dh_vsmow']:6.1f}x | {tr['predicted_class']}"
            )

    # 2. Fulton Radius Valley population synthesis
    rv = simulate_radius_valley(n_planets=args.n_pop)
    print(
        f"[Radius Valley] N={args.n_pop} | Stripped={rv['stripped_fraction']*100:.1f}% | "
        f"SE={rv['n_super_earths']}, Valley={rv['n_valley']}, SN={rv['n_sub_neptunes']} "
        f"(Valley Depth Ratio={rv['valley_depth_ratio']:.2f})"
    )

    # 3. 24-world (or NASA-expanded) Exoplanet Catalog & JWST Scorecard
    cat = run_catalog_benchmark(fetch_nasa=args.fetch_nasa)
    print(
        f"[JWST Scorecard] {cat['matched_worlds']}/{cat['scored_worlds']} observed worlds matched "
        f"({cat['scorecard_accuracy_pct']}%) across {cat['total_worlds']} total catalog planets."
    )

    # 4. Save reproducible CSV & JSON datasets
    scorecard_csv = OUT_DIR / "exoplanet_jwst_scorecard.csv"
    with scorecard_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(cat["rows"][0].keys()))
        writer.writeheader()
        writer.writerows(cat["rows"])

    rv_csv = OUT_DIR / "radius_valley_population.csv"
    with rv_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["period_days", "core_mass_me", "init_f_env", "final_f_env", "init_r_re", "final_r_re"])
        for i in range(len(rv["periods_d"])):
            writer.writerow([
                round(float(rv["periods_d"][i]), 4),
                round(float(rv["core_masses_me"][i]), 4),
                round(float(rv["init_f_env"][i]), 5),
                round(float(rv["final_f_env"][i]), 5),
                round(float(rv["init_radii_re"][i]), 4),
                round(float(rv["final_radii_re"][i]), 4),
            ])

    # 5. Generate 4 publication-grade 300-DPI figures
    figs = [
        plot_fig5_escape_regimes(),
        plot_fig6_geological_evolution(evo_tracks),
        plot_fig7_radius_valley(rv),
        plot_fig8_exoplanet_scorecard(cat),
    ]

    summary = {
        "anchor_evolutions": {
            k: {m: v[m] for m in ("final_oceans", "final_o2_bar", "final_co2_bar",
                                  "final_dh_vsmow", "dominant_regime", "predicted_class")}
            for k, v in evo_tracks.items()
        },
        "radius_valley": {
            k: rv[k] for k in ("stripped_fraction", "valley_depth_ratio",
                               "n_super_earths", "n_valley", "n_sub_neptunes")
        },
        "jwst_scorecard": {
            k: cat[k] for k in ("total_worlds", "scored_worlds", "matched_worlds", "scorecard_accuracy_pct")
        },
        "figures": figs,
    }
    summary_path = OUT_DIR / "geological_evolution_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[Done] Saved CSV/JSON outputs to {OUT_DIR}/")
    print(f"[Done] Saved 4 figures (fig5–fig8) to {FIG_DIR}/")


if __name__ == "__main__":
    main()
