"""
4.5-Gyr coupled star-planet atmospheric evolution ODE integrator
and 1,200-planet Fulton Radius Valley photoevaporation synthesis.
"""

from dataclasses import dataclass
from typing import Dict

import numpy as np

from physics.escape_regimes import (
    AU_M,
    G_CONST,
    GYR_S,
    M_EARTH,
    M_OCEAN_KG,
    M_SUN,
    R_EARTH,
    S_EARTH,
    compute_escape_rates,
    roche_k_tide,
    runaway_greenhouse_threshold_wm2,
    stellar_flux_at_age,
)


@dataclass
class WorldConfig:
    name: str
    m_earth: float
    r_earth: float
    a_au: float
    m_star_msun: float
    l_bol_lsun: float
    age_gyr: float
    dipole_rel_earth: float
    init_oceans: float = 1.5
    init_co2_bar: float = 2.0
    init_h_he_frac: float = 0.0
    jwst_status: str = "Unobserved"
    jwst_obs_class: str = "Unknown"  # "Bare Rock", "Atmosphere", "Unknown"


def mass_to_bar(mass_kg: float, m_earth: float, r_earth: float) -> float:
    """Convert atmospheric gas mass [kg] to surface pressure [bar]."""
    g = G_CONST * (m_earth * M_EARTH) / ((r_earth * R_EARTH) ** 2)
    area = 4.0 * np.pi * ((r_earth * R_EARTH) ** 2)
    return float((mass_kg * g) / (area * 1.0e5))


def bar_to_mass(p_bar: float, m_earth: float, r_earth: float) -> float:
    """Convert surface pressure [bar] to atmospheric gas mass [kg]."""
    g = G_CONST * (m_earth * M_EARTH) / ((r_earth * R_EARTH) ** 2)
    area = 4.0 * np.pi * ((r_earth * R_EARTH) ** 2)
    return float((p_bar * 1.0e5 * area) / g)


def evolve_terrestrial_world(cfg: WorldConfig, n_steps: int = 160) -> Dict:
    """
    Integrate coupled H2O photolysis, abiotic O2 buildup, CO2 outgassing/loss,
    and D/H Rayleigh fractionation from t = 10 Myr to stellar age.
    """
    t_grid = np.geomspace(0.01, max(cfg.age_gyr, 0.2), n_steps)  # Gyr
    runaway_lim = runaway_greenhouse_threshold_wm2(cfg.m_star_msun)

    m_h2o = cfg.init_oceans * M_OCEAN_KG
    m_o2 = 0.0
    m_co2 = bar_to_mass(cfg.init_co2_bar, cfg.m_earth, cfg.r_earth)
    dh_ratio = 1.0  # Relative to Earth VSMOW

    # Mantle oxygen sink capacity (crustal weathering / magma ocean oxidation, ~35 bar scaled by mass)
    o2_sink_remaining = bar_to_mass(35.0 * (cfg.m_earth ** 0.7), cfg.m_earth, cfg.r_earth)

    # Arrays for plotting
    oceans_hist = np.zeros(n_steps)
    o2_bar_hist = np.zeros(n_steps)
    co2_bar_hist = np.zeros(n_steps)
    dh_hist = np.zeros(n_steps)
    xuv_hist = np.zeros(n_steps)
    bol_hist = np.zeros(n_steps)
    mc_hist = np.zeros(n_steps)

    cum_xuv_j_m2 = 0.0
    regime_counts: Dict[str, int] = {}

    for i in range(n_steps):
        t_now = float(t_grid[i])
        flux = stellar_flux_at_age(t_now, cfg.m_star_msun, cfg.l_bol_lsun, cfg.a_au)
        xuv_hist[i] = flux["f_xuv_wm2"]
        bol_hist[i] = flux["f_bol_wm2"]
        oceans_hist[i] = m_h2o / M_OCEAN_KG
        o2_bar_hist[i] = mass_to_bar(m_o2, cfg.m_earth, cfg.r_earth)
        co2_bar_hist[i] = mass_to_bar(m_co2, cfg.m_earth, cfg.r_earth)
        dh_hist[i] = dh_ratio

        if i == n_steps - 1:
            break

        dt_gyr = float(t_grid[i + 1] - t_grid[i])
        dt_s = dt_gyr * GYR_S
        cum_xuv_j_m2 += flux["f_xuv_wm2"] * dt_s

        in_runaway = flux["f_bol_wm2"] > runaway_lim
        eta_use = 0.12 if in_runaway else 0.05

        rates = compute_escape_rates(
            m_earth=cfg.m_earth,
            r_earth=cfg.r_earth,
            a_au=cfg.a_au,
            m_star_msun=cfg.m_star_msun,
            f_xuv_wm2=flux["f_xuv_wm2"],
            f_bol_wm2=flux["f_bol_wm2"],
            dipole_rel_earth=cfg.dipole_rel_earth,
            eta_eff=eta_use,
            x_h=0.66 if in_runaway else 0.05,
            bg_mass_amu=16.0 if in_runaway else 44.0,
            steam_or_h_rich=in_runaway,
        )
        mc_hist[i] = rates["crossover_mass_amu"]
        dom = rates["dominant_regime"]
        regime_counts[dom] = regime_counts.get(dom, 0) + 1

        # 1. H2O photolysis and H escape (1 kg H lost destroys 9 kg H2O, liberates 8 kg O)
        if m_h2o > 1e-6 * M_OCEAN_KG:
            dm_h_max = m_h2o / 9.0
            dm_h_lost = min(dm_h_max, rates["total_h_loss_kg_s"] * dt_s)
            m_h2o_new = max(1e-6 * M_OCEAN_KG, m_h2o - 9.0 * dm_h_lost)

            # Rayleigh distillation of D/H
            if m_h2o_new < m_h2o:
                f_d = rates["d_fractionation_factor"]
                dh_ratio *= (m_h2o / m_h2o_new) ** (1.0 - f_d)
                dh_ratio = min(dh_ratio, 600.0)

            m_h2o = m_h2o_new
            dm_o_liberated = 8.0 * dm_h_lost
        else:
            dm_o_liberated = 0.0

        # 2. Abiotic O2 balance (liberated O - hydrodynamic/non-thermal O loss - crustal sink)
        dm_o_escaped = rates["total_o_loss_kg_s"] * dt_s
        net_o_prod = max(0.0, dm_o_liberated - dm_o_escaped)
        if net_o_prod > 0.0 and o2_sink_remaining > 0.0:
            absorbed = min(net_o_prod * 0.65, o2_sink_remaining)
            o2_sink_remaining -= absorbed
            net_o_prod -= absorbed

        if dm_o_liberated >= dm_o_escaped:
            m_o2 += net_o_prod
        else:
            m_o2 = max(0.0, m_o2 - (dm_o_escaped - dm_o_liberated))

        # 3. Secondary CO2 evolution (mantle-cooling outgassing - escape - weathering)
        tau_mantle = 1.1 + 1.8 * min(cfg.m_earth, 2.0)  # Smaller worlds cool faster (Mars vs Earth)
        outgas_rate_kg_s = 12.0 * (cfg.m_earth ** 0.85) * np.exp(-t_now / tau_mantle)
        # Active carbonate-silicate weathering draws down excess CO2 if liquid water is present
        weathering_loss = 0.0
        if (not in_runaway) and (m_h2o > 0.01 * M_OCEAN_KG) and (cfg.m_earth >= 0.45):
            target_co2 = bar_to_mass(0.05, cfg.m_earth, cfg.r_earth)
            if m_co2 > target_co2:
                weathering_loss = (m_co2 - target_co2) * min(1.0, dt_gyr / 0.35)

        co2_loss = rates["total_co2_loss_kg_s"] * dt_s
        m_co2 = max(0.0, m_co2 + outgas_rate_kg_s * dt_s - co2_loss - weathering_loss)

    final_oceans = float(m_h2o / M_OCEAN_KG)
    final_o2_bar = mass_to_bar(m_o2, cfg.m_earth, cfg.r_earth)
    final_co2_bar = mass_to_bar(m_co2, cfg.m_earth, cfg.r_earth)
    total_p_bar = final_o2_bar + final_co2_bar + (0.01 if final_oceans > 0.05 else 0.0)
    dom_overall = max(regime_counts, key=regime_counts.get) if regime_counts else "Jeans Thermal"

    # Classify end-state for falsifiable JWST scorecard
    if cfg.init_h_he_frac >= 0.01 and cfg.m_earth >= 4.0:
        pred_class = "Volatile / Sub-Neptune"
        has_atm = True
    elif total_p_bar < 0.02 and final_oceans < 0.005:
        pred_class = "Bare Rock"
        has_atm = False
    elif final_oceans < 0.005 and final_o2_bar > 5.0 and final_co2_bar < 5.0:
        pred_class = "Abiotic O2 / Desiccated"
        has_atm = True
    else:
        pred_class = "Secondary Atmosphere"
        has_atm = True

    return {
        "name": cfg.name,
        "t_gyr": t_grid,
        "xuv_wm2": xuv_hist,
        "bol_wm2": bol_hist,
        "oceans": oceans_hist,
        "o2_bar": o2_bar_hist,
        "co2_bar": co2_bar_hist,
        "dh_vsmow": dh_hist,
        "m_crossover": mc_hist,
        "final_oceans": round(final_oceans, 4),
        "final_o2_bar": round(final_o2_bar, 3),
        "final_co2_bar": round(final_co2_bar, 3),
        "total_p_bar": round(total_p_bar, 3),
        "final_dh_vsmow": round(float(dh_ratio), 2),
        "cum_xuv_j_m2": float(cum_xuv_j_m2),
        "dominant_regime": dom_overall,
        "predicted_class": pred_class,
        "predicted_has_atm": has_atm,
    }


def _envelope_radius_re(m_core_me: np.ndarray, f_env: np.ndarray, f_bol_rel: np.ndarray, t_gyr: float) -> np.ndarray:
    """Lopez & Fortney (2014) analytical H/He envelope thickness [R_Earth]."""
    f_safe = np.clip(f_env, 0.0, 0.5)
    active = f_safe > 1e-5
    dr = np.zeros_like(f_safe)
    dr[active] = (
        2.06
        * (m_core_me[active] ** -0.21)
        * ((f_safe[active] / 0.05) ** 0.59)
        * (np.clip(f_bol_rel[active], 0.1, 1e4) ** 0.044)
        * ((max(t_gyr, 0.05) / 5.0) ** -0.18)
    )
    return dr


def simulate_radius_valley(n_planets: int = 1200, seed: int = 2026) -> Dict[str, np.ndarray]:
    """
    Synthesize 1,200 close-in planets around Sun-like stars and evolve their H/He
    envelopes from 10 Myr to 5 Gyr under energy-limited + radiation-limited escape.
    Tests emergence of the observed Kepler/TESS Fulton Radius Valley (1.5 - 2.0 R_Earth).
    """
    rng = np.random.default_rng(seed)

    # Realistic underlying core mass, period, and primordial H/He distributions
    periods_d = 10.0 ** rng.uniform(np.log10(1.5), np.log10(95.0), n_planets)
    a_au = (periods_d / 365.25) ** (2.0 / 3.0)  # M_star = 1 M_sun
    m_core = np.clip(10.0 ** rng.normal(np.log10(4.2), 0.30, n_planets), 0.9, 18.0)
    f_env_0 = 10.0 ** rng.uniform(np.log10(0.008), np.log10(0.08), n_planets)

    # Earth-like silicate/iron core radius scaling (Zeng et al. 2019)
    r_core = m_core ** 0.27
    f_bol_rel = 1.0 / (a_au ** 2)

    f_env = f_env_0.copy()
    t_steps = np.geomspace(0.01, 5.0, 48)
    r_init = r_core + _envelope_radius_re(m_core, f_env_0, f_bol_rel, 0.05)

    for i in range(len(t_steps) - 1):
        t_now = float(t_steps[i])
        dt_s = float((t_steps[i + 1] - t_steps[i]) * GYR_S)

        # G-dwarf XUV evolution
        t_sat = 0.08
        xuv_frac = 1.0e-3 if t_now <= t_sat else 1.0e-3 * ((t_now / t_sat) ** -1.41)
        f_xuv = (S_EARTH * f_bol_rel) * xuv_frac

        m_tot_me = m_core * (1.0 + f_env)
        r_p_re = r_core + _envelope_radius_re(m_core, f_env, f_bol_rel, t_now)
        r_p_m = r_p_re * R_EARTH
        m_p_kg = m_tot_me * M_EARTH

        # Vectorized Erkaev Roche-lobe factor
        r_roche = (a_au * AU_M) * ((m_p_kg / (3.0 * M_SUN)) ** (1.0 / 3.0))
        xi = np.maximum(1.06, r_roche / r_p_m)
        k_tide = np.clip(1.0 - 1.5 / xi + 0.5 / (xi ** 3), 0.08, 1.0)

        # Energy-limited + Radiation/Recombination-limited harmonic cap
        eta = 0.14
        r_xuv = 1.08 * r_p_m
        mdot_el = (eta * np.pi * (r_xuv ** 2) * r_p_m * f_xuv) / (G_CONST * m_p_kg * k_tide)
        f_crit = 12.0
        mdot_crit = (eta * np.pi * (r_xuv ** 2) * r_p_m * f_crit) / (G_CONST * m_p_kg * k_tide)
        mdot_rr = mdot_crit * np.sqrt(np.maximum(f_xuv, 1e-12) / f_crit)
        mdot = 1.0 / ((1.0 / np.maximum(mdot_el, 1e-30)) + (1.0 / np.maximum(mdot_rr, 1e-30)))

        m_env_kg = f_env * m_core * M_EARTH
        m_env_new = np.maximum(0.0, m_env_kg - mdot * dt_s)
        f_env = m_env_new / (m_core * M_EARTH)
        f_env[f_env < 1e-4] = 0.0

    r_final = r_core + _envelope_radius_re(m_core, f_env, f_bol_rel, 5.0)
    stripped_frac = float(np.mean(f_env == 0.0))

    # Measure valley depth: count in valley [1.55, 1.95] vs mean of peaks [1.15, 1.55] and [2.05, 2.75]
    n_se = int(np.sum((r_final >= 1.15) & (r_final < 1.55)))
    n_val = int(np.sum((r_final >= 1.55) & (r_final < 1.95)))
    n_sn = int(np.sum((r_final >= 2.05) & (r_final < 2.75)))
    valley_ratio = float(n_val / max(1.0, 0.5 * (n_se + n_sn)))

    return {
        "periods_d": periods_d,
        "core_masses_me": m_core,
        "init_f_env": f_env_0,
        "final_f_env": f_env,
        "init_radii_re": r_init,
        "final_radii_re": r_final,
        "core_radii_re": r_core,
        "stripped_fraction": round(stripped_frac, 4),
        "valley_depth_ratio": round(valley_ratio, 4),
        "n_super_earths": n_se,
        "n_valley": n_val,
        "n_sub_neptunes": n_sn,
    }
