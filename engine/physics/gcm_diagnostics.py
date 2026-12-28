"""
Lightweight 3D-GCM-inspired circulation and habitability screening diagnostics.
Computes day-night heat redistribution (Koll & Abbot 2016 scaling), atmospheric
collapse risk, and abiotic biosignature false-positive flags.
"""

from typing import Dict


def evaluate_habitability_diagnostics(
    p_bar: float,
    t_eq_k: float,
    final_o2_bar: float,
    final_oceans: float,
    is_tidally_locked: bool = True,
) -> Dict[str, object]:
    # Koll & Abbot (2016) style redistribution factor f_redist in [0.25, 0.50]
    p_safe = max(p_bar, 1e-4)
    f_redist = 0.25 + 0.25 * (p_safe / (p_safe + 0.45))

    t_day_k = t_eq_k * ((1.0 / (4.0 * max(f_redist, 0.25))) ** 0.25) * 1.15
    t_night_k = t_eq_k * ((f_redist / 0.50) ** 0.25) * (0.45 + 0.50 * (p_safe / (p_safe + 0.3)))

    # Atmospheric collapse check on tidally locked nightside (CO2 freezes around ~125-145 K at ~0.01-1 bar)
    collapse_risk = bool(is_tidally_locked and p_safe < 0.25 and t_night_k < 140.0)

    # Biosignature false-positive screening
    if final_oceans < 0.01 and final_o2_bar > 1.0:
        fp_risk = "High (Desiccated Abiotic O2)"
    elif final_o2_bar > 0.5 and p_safe < 0.5:
        fp_risk = "Moderate (Photochemical O2)"
    else:
        fp_risk = "Low"

    return {
        "heat_redistribution_f": round(f_redist, 3),
        "est_dayside_temp_k": round(t_day_k, 1),
        "est_nightside_temp_k": round(t_night_k, 1),
        "nightside_collapse_risk": collapse_risk,
        "substellar_cloud_stabilized": bool(is_tidally_locked and final_oceans > 0.05 and t_day_k > 265.0),
        "abiotic_o2_false_positive_risk": fp_risk,
        "recommend_full_3d_gcm": bool(final_oceans > 0.02 and not collapse_risk and p_safe >= 0.05),
    }
