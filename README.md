# AETHER-Planet: Planetary Atmosphere, Magnetosphere & Habitability Digital Twin

**Live Interactive 3D Simulator:** (https://karanveersinghb.github.io/aether-planet/)

AETHER-Planet is an open-source computational planetary science and climate workbench modeling atmospheric escape, artificial magnetic shielding, 1D radiative-convective temperature-pressure profiles, and exoplanet biosignature detectability across Solar System and exoplanetary benchmarks.

---

### Core Capabilities

* **Interactive 3D WebGL Digital Twin (`index.html`):** Real-time 3D Lorentz plasma simulation comparing **Symplectic Boris** vs. **4th-Order RK4** integration across 6 planetary benchmarks (**Mars**, **Venus**, **Earth**, **Titan**, **TRAPPIST-1 e**, and **Barnard's Star Exo-Mars**), complete with 1:1 tidal locking, virtual **NASA ESCAPADE** twin-orbiter telemetry, Cosmic Shoreline mapping, and synthetic JWST transmission spectra.
* **Native C++17 Plasma Core (`engine/cpp/boris_core.cpp`):** High-speed 3D particle integrator quantifying ion deflection efficiency, magnetopause standoff distance, and polar cusp outflow across Crustal Anomalies, Sun–Planet L1 Magnetic Shields, Global Dipoles, and Orbital Plasma Tori.
* **Quantitative Climate, Mission Validation & Surrogate Engine (`engine/aether_engine.py`):**
  * **1D Radiative-Convective Solver:** Computes vertical $T(P)$ profiles, dry adiabatic adjustment, Clausius-Clapeyron cold-trap $H_2O$ thresholds, and Martian warming strategies (polar $CO_2$, heavy PFCs, engineered Fe/Al nanorods).
  * **Multi-Mission Validation:** Benchmarks escape rates against normalized **NASA MAVEN**, **ESA ExoMars TGO**, **ISRO MOM**, and **JWST** regimes.
  * **ESCAPADE Dual-Orbiter Inversion & Monte Carlo Sweep:** Trains an RBF-Ridge physics surrogate to invert noisy twin-orbiter telemetry into global escape rate and dipole moment, alongside a 2,500-world Monte Carlo Sobol sensitivity sweep.

---

### Validation & Simulation Outputs

| 3D Plasma Shielding & Mission Validation | 1D Radiative-Convective T–P Profiles |
| :---: | :---: |
| ![Plasma and Validation](figures/fig1_plasma_validation.png) | ![Climate Profiles](figures/fig2_climate_profiles.png) |

| ESCAPADE Twin-Orbiter Surrogate Inversion | Monte Carlo Cosmic Shoreline & Sobol Sensitivity |
| :---: | :---: |
| ![ESCAPADE Inversion](figures/fig3_escapade_inversion.png) | ![Cosmic Shoreline MC](figures/fig4_cosmic_shoreline_mc.png) |
