"""
Pure-NumPy Metropolis-Hastings Bayesian MCMC retrieval for planetary volatile history.
Infers posterior distributions of (initial H2O inventory, XUV heating efficiency eta)
from noisy present-day D/H isotope enrichment and remaining atmospheric pressure.
"""

import math
from typing import Dict

import numpy as np


def _forward_mars_dh_and_p(init_oceans: float, eta_eff: float) -> tuple:
    """
    Lightweight physical forward model anchored to MAVEN/MOM Mars volatile history:
    higher XUV heating efficiency eta accelerates H escape and elevates D/H enrichment,
    while larger initial water buffers the final remaining pressure.
    """
    # Cumulative H loss scale over 4.5 Gyr [Earth oceans]
    h2o_lost = min(init_oceans * 0.992, 0.28 * (eta_eff / 0.15) ** 0.78)
    remaining_frac = max(0.008, (init_oceans - h2o_lost) / max(init_oceans, 1e-4))
    # Rayleigh distillation with f_D = 0.28
    dh_pred = remaining_frac ** -(1.0 - 0.28)
    # Effective surviving surface volatile pressure [mbar]
    p_mbar_pred = 6.3 + 48.0 * max(0.0, init_oceans - h2o_lost)
    return float(dh_pred), float(p_mbar_pred)


def run_mcmc_retrieval(
    obs_dh_vsmow: float = 6.0,
    sigma_dh: float = 1.2,
    obs_p_mbar: float = 6.3,
    sigma_p_mbar: float = 2.0,
    n_samples: int = 8000,
    burn_in: int = 2000,
    seed: int = 42,
) -> Dict:
    """Run Metropolis-Hastings MCMC over (init_oceans, eta_eff)."""
    rng = np.random.default_rng(seed)

    def log_prior(oceans: float, eta: float) -> float:
        if 0.02 <= oceans <= 1.20 and 0.03 <= eta <= 0.35:
            return 0.0
        return -np.inf

    def log_likelihood(oceans: float, eta: float) -> float:
        dh_p, p_p = _forward_mars_dh_and_p(oceans, eta)
        chi2 = ((dh_p - obs_dh_vsmow) / sigma_dh) ** 2 + ((p_p - obs_p_mbar) / sigma_p_mbar) ** 2
        return -0.5 * chi2

    chain = np.zeros((n_samples, 2))
    cur = np.array([0.22, 0.14])
    cur_lp = log_prior(cur[0], cur[1]) + log_likelihood(cur[0], cur[1])
    accepted = 0
    step_sizes = np.array([0.045, 0.025])

    for i in range(n_samples):
        prop = cur + rng.normal(0.0, step_sizes, size=2)
        lp_new = log_prior(prop[0], prop[1])
        if math.isfinite(lp_new):
            ll_new = log_likelihood(prop[0], prop[1])
            if math.log(rng.random()) < (lp_new + ll_new - cur_lp):
                cur = prop
                cur_lp = lp_new + ll_new
                accepted += 1
        chain[i] = cur

    post = chain[burn_in:]
    return {
        "samples": post,
        "acceptance_rate": round(accepted / n_samples, 3),
        "init_oceans_median": round(float(np.median(post[:, 0])), 4),
        "init_oceans_16_84": [round(float(np.percentile(post[:, 0], 16)), 4),
                              round(float(np.percentile(post[:, 0], 84)), 4)],
        "eta_median": round(float(np.median(post[:, 1])), 4),
        "eta_16_84": [round(float(np.percentile(post[:, 1], 16)), 4),
                      round(float(np.percentile(post[:, 1], 84)), 4)],
    }
