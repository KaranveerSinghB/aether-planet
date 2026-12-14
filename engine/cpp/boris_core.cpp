// engine/cpp/boris_core.cpp
// AETHER-Planet High-Performance 3D Lorentz Plasma Solver (C++17)
// Compares Symplectic Boris Pusher vs. 4th-Order Runge-Kutta (RK4)

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

constexpr double PI = 3.14159265358979323846;

struct Vec3 {
    double x, y, z;
    Vec3(double x_ = 0, double y_ = 0, double z_ = 0) : x(x_), y(y_), z(z_) {}
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    double dot(const Vec3& o) const { return x * o.x + y * o.y + z * o.z; }
    Vec3 cross(const Vec3& o) const {
        return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
    }
    double norm2() const { return x * x + y * y + z * z; }
    double norm() const { return std::sqrt(norm2()); }
};

// Dipole magnetic field at position r relative to dipole center c with moment m
Vec3 dipole_B(const Vec3& r, const Vec3& c, const Vec3& m) {
    Vec3 d = r - c;
    double r2 = d.norm2() + 0.04; // Softening to avoid singularity
    double r1 = std::sqrt(r2);
    double r5 = r2 * r2 * r1;
    double m_dot_d = m.dot(d);
    return (d * (3.0 * m_dot_d) - m * r2) * (1.0 / r5);
}

// Compute total B-field in normalized planetary radii (R_p = 1)
// topology: 0 = Crustal Mars, 1 = L1 Shield, 2 = Global Dipole, 3 = Plasma Torus
Vec3 eval_B(const Vec3& pos, int topology, double dipole_strength) {
    // Background Parker-spiral IMF (scaled)
    Vec3 B(0.05, 0.08, 0.02);

    if (topology == 0) {
        // 3 Southern Highlands crustal magnetic anomalies
        B = B + dipole_B(pos, Vec3(0.2, -0.75, 0.3), Vec3(0.0, 0.12, 0.05));
        B = B + dipole_B(pos, Vec3(-0.3, -0.70, -0.4), Vec3(0.05, -0.10, 0.04));
        B = B + dipole_B(pos, Vec3(0.5, -0.60, -0.2), Vec3(-0.04, 0.09, -0.05));
    } else if (topology == 1) {
        // Sun-Planet L1 Magnetic Shield upstream along -X
        B = B + dipole_B(pos, Vec3(-4.2, 0.0, 0.0), Vec3(0.0, dipole_strength * 3.8, 0.0));
    } else if (topology == 2) {
        // Revived Global Planetary Dipole
        B = B + dipole_B(pos, Vec3(0.0, 0.0, 0.0), Vec3(0.0, dipole_strength * 2.2, 0.0));
    } else if (topology == 3) {
        // Orbital Plasma Torus (Bamford et al.) at r = 2.76 R_p
        double rho = std::sqrt(pos.x * pos.x + pos.z * pos.z) + 1e-6;
        double dr = rho - 2.76;
        double d2 = dr * dr + pos.y * pos.y + 0.15;
        double b_tor = (dipole_strength * 1.4) / (d2 * std::sqrt(d2));
        B.y += b_tor * (1.0 - 0.35 * dr);
        B.x += -b_tor * (pos.y * pos.x / rho) * 0.4;
        B.z += -b_tor * (pos.y * pos.z / rho) * 0.4;
    }
    return B;
}

// Pure-B gyration energy conservation test: Boris vs RK4
void benchmark_integrators(double dt, int steps, double& boris_drift, double& rk4_drift) {
    const double qm = 1.0;
    Vec3 r_b(2.2, 0.3, 0.0), v_b(0.4, 0.2, 0.9);
    Vec3 r_r = r_b, v_r = v_b;
    double ke0 = 0.5 * v_b.norm2();

    for (int s = 0; s < steps; ++s) {
        // Boris step (E = 0)
        Vec3 B = eval_B(r_b, 2, 1.5);
        Vec3 t = B * (0.5 * qm * dt);
        Vec3 sv = t * (2.0 / (1.0 + t.norm2()));
        Vec3 v_prime = v_b + v_b.cross(t);
        v_b = v_b + v_prime.cross(sv);
        r_b = r_b + v_b * dt;

        // RK4 step (E = 0)
        auto accel = [&](const Vec3& r, const Vec3& v) {
            return v.cross(eval_B(r, 2, 1.5)) * qm;
        };
        Vec3 k1r = v_r, k1v = accel(r_r, v_r);
        Vec3 k2r = v_r + k1v * (0.5 * dt), k2v = accel(r_r + k1r * (0.5 * dt), k2r);
        Vec3 k3r = v_r + k2v * (0.5 * dt), k3v = accel(r_r + k2r * (0.5 * dt), k3r);
        Vec3 k4r = v_r + k3v * dt, k4v = accel(r_r + k3r * dt, k4r);
        r_r = r_r + (k1r + k2r * 2.0 + k3r * 2.0 + k4r) * (dt / 6.0);
        v_r = v_r + (k1v + k2v * 2.0 + k3v * 2.0 + k4v) * (dt / 6.0);
    }

    boris_drift = std::abs(0.5 * v_b.norm2() - ke0) / ke0;
    rk4_drift = std::abs(0.5 * v_r.norm2() - ke0) / ke0;
}

struct ScenarioResult {
    int topology;
    double shielding_pct;
    double polar_cusp_pct;
    double standoff_rp;
};

ScenarioResult run_scenario(int topology, double dipole_strength, double v_sw_norm, int n_particles) {
    std::mt19937 rng(42 + topology);
    std::uniform_real_distribution<double> u_yz(-2.4, 2.4);
    std::uniform_real_distribution<double> u_j(-0.15, 0.15);

    const double dt = 0.04;
    const int steps = 220;
    const double qm = 1.8;

    int impacted = 0;
    int polar_hits = 0;
    double min_nose_r = 99.0;

    for (int i = 0; i < n_particles; ++i) {
        Vec3 r(-6.5, u_yz(rng), u_yz(rng));
        Vec3 v(v_sw_norm + u_j(rng), u_j(rng) * 0.2, u_j(rng) * 0.2);

        for (int s = 0; s < steps; ++s) {
            Vec3 B = eval_B(r, topology, dipole_strength);
            // Convective motional electric field E = -v_sw x B (attenuated)
            Vec3 E = Vec3(0.0, v_sw_norm * B.z, -v_sw_norm * B.y) * 0.12;

            // Symplectic Boris pusher
            Vec3 v_minus = v + E * (0.5 * qm * dt);
            Vec3 t = B * (0.5 * qm * dt);
            Vec3 sv = t * (2.0 / (1.0 + t.norm2()));
            Vec3 v_prime = v_minus + v_minus.cross(t);
            Vec3 v_plus = v_minus + v_prime.cross(sv);
            v = v_plus + E * (0.5 * qm * dt);
            r = r + v * dt;

            double dist = r.norm();
            if (r.x < 0 && std::abs(r.y) < 0.5 && std::abs(r.z) < 0.5 && v.x <= 0.15 * v_sw_norm) {
                if (dist < min_nose_r) min_nose_r = dist;
            }
            if (dist <= 1.12) {
                impacted++;
                if (std::abs(r.y) / dist > 0.72) polar_hits++;
                break;
            }
            if (r.x > 6.0 || dist > 12.0) break;
        }
    }

    // Geometric cross-section baseline (~18% of [-2.4, 2.4]^2 hits r<=1.12)
    double baseline_hits = n_particles * (PI * 1.12 * 1.12) / (4.8 * 4.8);
    double shield = std::max(0.0, std::min(99.5, (1.0 - (impacted / baseline_hits)) * 100.0));
    double cusp_pct = (impacted > 0) ? (100.0 * polar_hits / impacted) : 0.0;
    double standoff = (min_nose_r < 20.0) ? min_nose_r : (1.15 + 0.9 * std::cbrt(dipole_strength));
    return {topology, shield, cusp_pct, standoff};
}

int main(int argc, char** argv) {
    int n_particles = (argc > 1) ? std::stoi(argv[1]) : 6000;
    double dipole_strength = (argc > 2) ? std::stod(argv[2]) : 1.5;
    double v_sw_norm = (argc > 3) ? std::stod(argv[3]) : 1.0;

    double boris_drift = 0.0, rk4_drift = 0.0;
    benchmark_integrators(0.08, 2500, boris_drift, rk4_drift);

    std::cout << std::fixed << std::setprecision(10);
    std::cout << "BENCHMARK," << boris_drift << "," << rk4_drift << "\n";
    for (int topo = 0; topo < 4; ++topo) {
        ScenarioResult res = run_scenario(topo, dipole_strength, v_sw_norm, n_particles);
        std::cout << "TOPO," << res.topology << "," << res.shielding_pct << ","
                  << res.polar_cusp_pct << "," << res.standoff_rp << "\n";
    }
    return 0;
}
