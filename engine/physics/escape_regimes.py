"""
Multi-regime thermal and non-thermal atmospheric escape physics.
Covers Jeans, energy-limited, radiation/recombination-limited, diffusion-limited,
hydrodynamic drag (crossover mass & D/H fractionation), photochemical, and ion escape.
"""

import math
from typing import Dict

import numpy as np

# SI Physical Constants
G_CONST = 6.67430e-11
K_B = 1.380649e-23
AMU = 1.660539e-27
M_EARTH = 5.9722e24
R_EARTH = 6.371e6
M_SUN = 1.98847e30
L_SUN = 3.828e26
AU_M = 1.495978707e11
YEAR_S = 3.15576e7
GYR_S = 1.0e9 * YEAR_S
F_XUV_EARTH = 4.64e-3        # W/m^2 (4.64 erg/cm^2/s, Ribas et al. 2005)
S_EARTH = 1361.0             # W/m^2
M_OCEAN_KG = 1.35e21         # 1 Earth ocean of H2O [kg]


def stellar_flux_at_age(
    t_gyr: float,
    m_star_msun: float,
    l_bol_lsun: float,
    a_au: float,
) -> Dict[str, float]:
    """
    Coupled bolometric & XUV stellar evolution tracks for G, K, and M stars.
    Includes Faint Young Sun for G/K stars and prolonged pre-main-sequence (PMS)
    super-luminosity + extended XUV saturation for M-dwarfs.
    """
    t = max(t_gyr, 0.005)
    m_s = max(m_star_msun, 0.08)

    # Saturation duration scales steeply for low-mass M-dwarfs (0.08 Gyr for Sun -> ~1.3 Gyr for TRAPPIST-1)
    t_sat = float(np.clip(0.08 * (m_s ** -1.15), 0.05, 1.5))

    # Bolometric luminosity evolution
    if m_s < 0.65:
        # M-dwarf extended PMS contraction phase (Luger & Barnes 2015 scaling)
        t_pms = 0.035 * (m_s ** -1.35)
        pms_amp = (0.65 - m_s) * 14.0
        l_ratio = 1.0 + pms_amp * math.exp(-t / t_pms)
    else:
        # Solar-like Faint Young Sun (~70% luminosity at t=0 -> 100% at 4.5 Gyr)
        l_ratio = 0.72 + 0.28 * min(t / 4.5, 1.6)

    l_bol_now = l_bol_lsun * l_ratio * L_SUN
    f_bol = l_bol_now / (4.0 * math.pi * (a_au * AU_M) ** 2)

    # XUV luminosity ratio L_XUV / L_bol (saturated at 1e-3, power-law decay afterward)
    beta = -1.41 if m_s >= 0.65 else -1.22
    if t <= t_sat:
        xuv_frac = 1.0e-3
    else:
        xuv_frac = 1.0e-3 * ((t / t_sat) ** beta)

    f_xuv = max(1e-8, f_bol * xuv_frac)
    return {
        "f_bol_wm2": f_bol,
        "f_xuv_wm2": f_xuv,
        "xuv_rel_earth": f_xuv / F_XUV_EARTH,
        "pms_factor": l_ratio,
        "t_sat_gyr": t_sat,
    }


def roche_k_tide(m_planet_kg: float, r_planet_m: float, m_star_kg: float, a_m: float) -> float:
    """Erkaev et al. (2007) Roche-lobe tidal mass-loss enhancement factor."""
    r_roche = a_m * ((m_planet_kg / (3.0 * m_star_kg)) ** (1.0 / 3.0))
    xi = max(1.06, r_roche / max(r_planet_m, 1.0))
    k_tide = 1.0 - (1.5 / xi) + (0.5 / (xi ** 3))
    return float(np.clip(k_tide, 0.05, 1.0))


def runaway_greenhouse_threshold_wm2(m_star_msun: float) -> float:
    """Kopparapu et al. (2013) inner habitable-zone runaway limit [W/m^2]."""
    # Cooler M-dwarf spectra penetrate deeper into H2O bands -> lower runaway threshold
    if m_star_msun < 0.5:
        return 0.90 * S_EARTH
    if m_star_msun < 0.8:
        return 0.98 * S_EARTH
    return 1.06 * S_EARTH


def compute_escape_rates(
    m_earth: float,
    r_earth: float,
    a_au: float,
    m_star_msun: float,
    f_xuv_wm2: float,
    f_bol_wm2: float,
    dipole_rel_earth: float = 0.0,
    eta_eff: float = 0.15,
    x_h: float = 0.66,
    bg_mass_amu: float = 16.0,
    steam_or_h_rich: bool = True,
) -> Dict[str, float]:
    """
    Evaluate all thermal and non-thermal escape channels for a planet under
    arbitrary mass, radius, XUV irradiation, and magnetic dipole strength.
    """
    m_p = m_earth * M_EARTH
    r_p = r_earth * R_EARTH
    m_s = m_star_msun * M_SUN
    a_m = a_au * AU_M
    g = G_CONST * m_p / (r_p ** 2)
    v_esc_ms = math.sqrt(2.0 * G_CONST * m_p / r_p)
    v_esc_kms = v_esc_ms / 1000.0
    k_tide = roche_k_tide(m_p, r_p, m_s, a_m)

    # Effective XUV absorption radius & exobase temperature scaling
    r_xuv = r_p * (1.12 if steam_or_h_rich else 1.05)
    t_exo = float(np.clip(260.0 + 720.0 * ((f_xuv_wm2 / F_XUV_EARTH) ** 0.36), 180.0, 9500.0))

    # 1. Jeans Thermal Escape (H and O at exobase)
    n_exo = 2.0e13  # Typical exobase number density [m^-3]
    lam_h = (G_CONST * m_p * AMU) / (K_B * t_exo * r_xuv)
    lam_o = lam_h * 16.0
    v0_h = math.sqrt(2.0 * K_B * t_exo / AMU)
    v0_o = v0_h / 4.0

    phi_jeans_h = (n_exo * x_h * v0_h / (2.0 * math.sqrt(math.pi))) * (1.0 + lam_h) * math.exp(-min(lam_h, 400.0))
    phi_jeans_o = (n_exo * (1.0 - x_h) * v0_o / (2.0 * math.sqrt(math.pi))) * (1.0 + lam_o) * math.exp(-min(lam_o, 400.0))
    mdot_jeans_h = 4.0 * math.pi * (r_xuv ** 2) * AMU * phi_jeans_h
    mdot_jeans_o = 4.0 * math.pi * (r_xuv ** 2) * (16.0 * AMU) * phi_jeans_o

    # 2. Energy-Limited Hydrodynamic Escape (Watson 1981; Erkaev 2007)
    mdot_el = (eta_eff * math.pi * (r_xuv ** 2) * r_p * f_xuv_wm2) / (G_CONST * m_p * k_tide)

    # 3. Radiation/Recombination-Limited Hydrodynamic Cap (Murray-Clay 2009)
    # Transitions from linear F_XUV to F_XUV^(1/2) above F_crit ~ 10 W/m^2 (10^4 erg/cm^2/s)
    f_crit = 10.0
    mdot_el_crit = (eta_eff * math.pi * (r_xuv ** 2) * r_p * f_crit) / (G_CONST * m_p * k_tide)
    mdot_rr = mdot_el_crit * math.sqrt(max(f_xuv_wm2, 1e-12) / f_crit)
    mdot_hydro = 1.0 / ((1.0 / max(mdot_el, 1e-30)) + (1.0 / max(mdot_rr, 1e-30)))

    # 4. Diffusion-Limited Escape (Hunten 1973) for H through heavier background gas
    t_hom = max(200.0, min(650.0, (f_bol_wm2 / (4.0 * 5.670374e-8)) ** 0.25))
    b_12 = 2.0e21 * ((t_hom / 200.0) ** 0.75)  # Binary diffusion parameter [m^-1 s^-1]
    dm_bg = max(1.0, bg_mass_amu - 1.0) * AMU
    phi_diff_h = (b_12 * max(x_h, 1e-4) * dm_bg * g) / (K_B * t_hom)
    mdot_diff_h = 4.0 * math.pi * (r_p ** 2) * AMU * phi_diff_h

    # Active thermal H loss:
    # In runaway steam / H-rich state, hydrodynamic escape dominates when lambda_H < 12;
    # in cold-trapped state, water vapor is trapped below tropopause -> capped by diffusion/cold-trap.
    if steam_or_h_rich:
        mdot_h_thermal = max(mdot_jeans_h, min(mdot_hydro, mdot_diff_h * 8.0))
    else:
        # Stratospheric cold-trap suppresses f_H2O to ~1e-5 -> ~1e-4 * diffusion limit
        mdot_h_thermal = max(mdot_jeans_h, 2.5e-4 * mdot_diff_h)

    # 5. Hydrodynamic Drag & Crossover Mass (Hunten, Pepin & Walker 1987)
    phi_h_active = mdot_h_thermal / (4.0 * math.pi * (r_p ** 2) * AMU)
    m_c_amu = 1.0 + (K_B * t_hom * phi_h_active) / (b_12 * g * max(x_h, 1e-3) * AMU)

    # Heavy oxygen drag whenever crossover mass m_c > 16 amu
    if steam_or_h_rich and m_c_amu > 16.0:
        phi_o_drag = phi_h_active * ((1.0 - x_h) / max(x_h, 1e-3)) * ((m_c_amu - 16.0) / max(m_c_amu - 1.0, 1e-3))
        mdot_o_drag = 4.0 * math.pi * (r_p ** 2) * (16.0 * AMU) * max(0.0, phi_o_drag)
    else:
        mdot_o_drag = 0.0

    # Deuterium fractionation factor f_D (0 = pure H loss, 1 = no fractionation)
    if steam_or_h_rich and m_c_amu > 2.2:
        f_d = float(np.clip((m_c_amu - 2.0) / (m_c_amu - 1.0), 0.15, 0.96))
    else:
        f_d = 0.28  # Mass-dependent Jeans / photochemical fractionation baseline

    # 6. Non-Thermal Channels: Photochemical (O2+ DR), Ion Pickup/Sputtering, Polar Wind
    xuv_rel = f_xuv_wm2 / F_XUV_EARTH
    # Photochemical O escape (e.g., Mars O2+ + e- -> O* + O*, v_excess ~ 6.5 km/s)
    dr_escape_prob = 1.0 / (1.0 + math.exp((v_esc_kms - 6.3) / 0.85))
    mdot_photochem_o = 0.42 * (xuv_rel ** 0.72) * ((r_earth / 0.532) ** 2) * dr_escape_prob

    # Ion pickup & sputtering (reduced equatorially by dipole moment)
    p_sw_rel = (xuv_rel ** 0.85) * ((1.0 / max(a_au, 0.01)) ** 0.35)
    eq_shield = 1.0 / (1.0 + 2.8 * (dipole_rel_earth ** 0.75))
    mdot_ion_pickup = 0.14 * (xuv_rel ** 0.65) * (p_sw_rel ** 0.40) * ((5.03 / v_esc_kms) ** 1.7) * eq_shield

    # Polar wind outflow (increases with weak-to-moderate dipole capture cross-section)
    polar_factor = (dipole_rel_earth ** 0.33) / (1.0 + 0.35 * dipole_rel_earth)
    mdot_polar = 0.18 * (xuv_rel ** 0.68) * ((5.03 / v_esc_kms) ** 1.4) * polar_factor

    mdot_o_total = mdot_jeans_o + mdot_o_drag + mdot_photochem_o + mdot_ion_pickup + mdot_polar
    mdot_co2_nonth = (mdot_ion_pickup + mdot_polar) * 1.35 + (0.04 * mdot_o_drag if m_c_amu > 44.0 else 0.0)

    # Identify dominant physical channel
    channel_map = {
        "Hydrodynamic (EL)": mdot_el if (steam_or_h_rich and mdot_el <= mdot_rr) else 0.0,
        "Hydrodynamic (RR)": mdot_rr if (steam_or_h_rich and mdot_rr < mdot_el) else 0.0,
        "Diffusion-Limited": mdot_diff_h if not steam_or_h_rich else 0.0,
        "Jeans Thermal": mdot_jeans_h,
        "Photochemical": mdot_photochem_o,
        "Ion/Sputtering": mdot_ion_pickup + mdot_polar,
    }
    dominant = max(channel_map, key=channel_map.get)

    return {
        "lambda_h": lam_h,
        "t_exo_k": t_exo,
        "k_tide": k_tide,
        "v_esc_kms": v_esc_kms,
        "jeans_h_kg_s": mdot_jeans_h,
        "energy_limited_kg_s": mdot_el,
        "rad_recomb_limited_kg_s": mdot_rr,
        "hydro_total_kg_s": mdot_hydro,
        "diffusion_limited_h_kg_s": mdot_diff_h,
        "photochemical_o_kg_s": mdot_photochem_o,
        "nonthermal_ion_kg_s": mdot_ion_pickup,
        "polar_wind_kg_s": mdot_polar,
        "total_h_loss_kg_s": mdot_h_thermal,
        "total_o_loss_kg_s": mdot_o_total,
        "total_co2_loss_kg_s": mdot_co2_nonth,
        "crossover_mass_amu": m_c_amu,
        "d_fractionation_factor": f_d,
        "dominant_regime": dominant,
    }


def compute_regime_curves(m_earth: float, r_earth: float, a_au: float, m_star_msun: float) -> Dict[str, np.ndarray]:
    """Sweep F_XUV across 6 orders of magnitude to trace escape regime crossovers."""
    xuv_grid = np.geomspace(1e-4, 5.0e2, 90)  # W/m^2
    out = {k: np.zeros_like(xuv_grid) for k in (
        "xuv_wm2", "jeans", "energy_limited", "rad_recomb", "diffusion", "nonthermal"
    )}
    out["xuv_wm2"] = xuv_grid
    for i, fx in enumerate(xuv_grid):
        res = compute_escape_rates(
            m_earth=m_earth, r_earth=r_earth, a_au=a_au,
            m_star_msun=m_star_msun, f_xuv_wm2=float(fx), f_bol_wm2=1361.0,
            dipole_rel_earth=0.05, steam_or_h_rich=True,
        )
        out["jeans"][i] = res["jeans_h_kg_s"]
        out["energy_limited"][i] = res["energy_limited_kg_s"]
        out["rad_recomb"][i] = res["rad_recomb_limited_kg_s"]
        out["diffusion"][i] = res["diffusion_limited_h_kg_s"]
        out["nonthermal"][i] = res["photochemical_o_kg_s"] + res["nonthermal_ion_kg_s"] + res["polar_wind_kg_s"]
    return out
