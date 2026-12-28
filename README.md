# AETHER-Planet: Planetary Atmosphere, Magnetosphere & Habitability Digital Twin

**Live Interactive 3D Simulator:** [https://karanveersinghb.github.io/aether-planet/](https://karanveersinghb.github.io/aether-planet/)  
![Physics V&V](https://img.shields.io/badge/Physics%20V%26V-5%2F5%20Passing-22c55e)
![C++17](https://img.shields.io/badge/Core-C%2B%2B17%20%7C%20Python%20%7C%20Three.js-38bdf8)

AETHER-Planet is an open-source, polyglot computational planetary science and exoplanet habitability workbench. It couples a real-time 3D WebGL plasma simulator with a native C++17 Lorentz particle core, multi-regime atmospheric escape physics, a 4.5-Gyr star–planet evolutionary ODE solver, Bayesian inverse retrieval, and formal verification benchmarks.

---

### Core Architecture & Capabilities

* **Interactive 3D Digital Twin (`index.html`, Live on GitHub Pages):**
  * **Real-Time Lorentz Plasma Simulation:** Tracks 560+ charged particles (stellar wind $\text{H}^+$, escaping $\text{O}^+/\text{CO}_2^+$, polar cusp outflow, heavy $\text{SF}_6^+$) comparing **Symplectic Boris** ($\Delta KE \approx 0.000\%$) vs. **4th-Order RK4** integration across 4 magnetic topologies (*Crustal Anomalies*, *Sun–Planet L1 Shield*, *Global Dipole*, and *Orbital Plasma Torus*).
  * **6 Planetary Benchmarks & 1:1 Tidal Locking:** Models **Mars**, **Venus**, **Earth** (Modern/Archean), **Titan**, **TRAPPIST-1 e**, and **Barnard's Star Exo-Mars**, with **True Color**, **Thermal Map** (now featuring interactive **Dust/Cloud Optical Depth $\tau$** and **Terrain Elevation Contrast** controls), and **UV/XUV Flux** surface modes.
  * **Virtual Dual-Spacecraft & Analytics Dock:** Flies **NASA ESCAPADE**-style Blue/Gold twin orbiters through the 3D $\mathbf{B}$-field, alongside live **Cosmic Shoreline**, 1D **T–P profile**, **astrobiology/abiotic $\text{O}_2$ screening**, synthetic **JWST NIRSpec/MIRI spectra**, and CSV/JSON/PNG/URL exports.
* **Native C++17 Plasma Physics (`engine/cpp/`):**
  * `boris_core.cpp`: Auto-compiled `-O3` integrator (with vectorized NumPy fallback) benchmarking ion deflection, magnetopause standoff $r_{mp}$, and polar-cusp loss.
  * `boris_core_v2.cpp`: Sweeps planetary dipole moment $M \in [10^{-3}, 10^1]\,M_\oplus$ under quiet and high-pressure stellar winds to pinpoint the critical turnover dipole $M_{\text{crit}}$ (**The Magnetic Shielding Paradox**).
* **Quantitative Escape, Climate & Exoplanet Engine (`engine/`):**
  * **Multi-Regime Atmospheric Escape (`physics/escape_regimes.py`):** Computes and transitions across **Jeans thermal**, **energy-limited hydrodynamic** (Erkaev Roche-lobe $K_{\text{tide}}$), **radiation/recombination-limited** ($F_{\text{XUV}}^{1/2}$ cap), **diffusion-limited** (Hunten limit), **photochemical** ($\text{O}_2^+$ DR), **ion pickup/sputtering**, and **polar wind** escape—plus **crossover mass ($m_c$)** heavy-atom drag and $D/H$ fractionation.
  * **1D Transonic Parker Wind (`physics/parker_wind.py`):** Solves isothermal steady-state hydrodynamic outflow from the subsonic base through the critical sonic point $r_s = \frac{GM_p}{2c_s^2}$ via bracketed Newton–bisection.
  * **4.5-Gyr Geological Evolution & Radius Valley (`evolution/geological_integrator.py`):** Integrates coupled $\text{H}_2\text{O}$ photolysis, abiotic $\text{O}_2$ buildup, mantle-cooling $\text{CO}_2$ outgassing, and $D/H$ Rayleigh distillation along G/K/M stellar XUV tracks, plus a **1,200-planet photoevaporation synthesis** reproducing the Kepler/TESS **Fulton Radius Valley** ($1.5\text{–}2.0\,R_\oplus$).
  * **24-World Real Exoplanet & JWST Scorecard (`catalog/exoplanet_benchmark.py`):** Evaluates real Solar System and confirmed exoplanet targets (TRAPPIST-1 b–h, GJ 486 b, LHS 1140 b, LHS 3844 b, Proxima Cen b, K2-18 b, etc.) against published JWST rulings, with optional `--fetch-nasa` live expansion via the NASA Exoplanet Archive TAP API.
  * **Inverse Retrieval & Uncertainty Quantification (`inference/mcmc_retrieval.py` & `aether_engine.py`):** Pure-NumPy Metropolis-Hastings **Bayesian MCMC** posterior retrieval of initial water inventory and XUV heating efficiency $\eta$, **RBF-Ridge surrogate inversion** of ESCAPADE dual-orbiter telemetry, and a 2,500-world Monte Carlo **Sobol $S_1$** sensitivity sweep.

---

### Validation & Simulation Outputs (10 Publication Figures)

#### Part 0: Plasma Shielding, Climate & Surrogate Inversion
| 3D Plasma Shielding & Mission Validation | 1D Radiative-Convective T–P Profiles |
| :---: | :---: |
| ![Plasma and Validation](figures/fig1_plasma_validation.png) | ![Climate Profiles](figures/fig2_climate_profiles.png) |

| ESCAPADE Twin-Orbiter Surrogate Inversion | Monte Carlo Cosmic Shoreline & Sobol Sensitivity |
| :---: | :---: |
| ![ESCAPADE Inversion](figures/fig3_escapade_inversion.png) | ![Cosmic Shoreline MC](figures/fig4_cosmic_shoreline_mc.png) |

#### Part 1: Multi-Regime Escape, 4.5-Gyr Evolution & Exoplanet Benchmarks
| Escape Regimes & Mass–XUV Phase Diagram | 4.5-Gyr Evolution, Abiotic $\text{O}_2$ & $D/H$ |
| :---: | :---: |
| ![Escape Regimes](figures/fig5_escape_regimes_map.png) | ![Geological Evolution](figures/fig6_geological_evolution_4p5gyr.png) |

| 1,200-Planet Fulton Radius Valley Synthesis | 24-World Exoplanet Cosmic Shoreline & JWST Scorecard |
| :---: | :---: |
| ![Fulton Radius Valley](figures/fig7_fulton_radius_valley.png) | ![JWST Scorecard](figures/fig8_exoplanet_jwst_scorecard.png) |

#### Part 2: Magnetic Shielding Paradox, Parker Wind & Bayesian MCMC
| The Magnetic Shielding Paradox ($M_{\text{crit}}$) | 1D Transonic Parker Wind & MCMC Posterior |
| :---: | :---: |
| ![Magnetic Shielding Paradox](figures/fig9_magnetic_shielding_paradox.png) | ![Parker Wind and MCMC](figures/fig10_parker_wind_and_mcmc.png) |

---

### Formal Verification & Validation (`tests/test_physics_vv.py`)

All 5 automated physics checks pass:
1. **`test_boris_energy_conservation_pure_b`:** Symplectic Boris preserves kinetic energy to $<10^{-12}$ relative drift over 10,000 steps.
2. **`test_boris_exb_drift_exact`:** Recovers exact $\mathbf{E} \times \mathbf{B} / B^2$ drift velocity.
3. **`test_parker_wind_sonic_point_regularity`:** Smooth subsonic-to-supersonic transition across $M=1$ with residual $<10^{-8}$.
4. **`test_escape_regime_monotonicity`:** Hydrodynamic mass-loss increases monotonically with stellar XUV flux.
5. **`test_mcmc_acceptance_and_bounds`:** Metropolis-Hastings chain maintains healthy acceptance rate and physical posterior bounds.
