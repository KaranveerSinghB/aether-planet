// engine/cpp/boris_core_v2.cpp
// AETHER-Planet v2.2: Magnetic Shielding Paradox Dipole Sweep (C++17)
// Sweeps dipole moment M across [1e-3, 10] M_Earth to locate M_crit where
// equatorial ion deflection outweighs polar-cusp funneling.

#include <cmath>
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

Vec3 dipole_B(const Vec3& r, const Vec3& m) {
    double r2 = r.norm2() + 0.05;
    double r1 = std::sqrt(r2);
    double r5 = r2 * r2 * r1;
    double md = m.dot(r);
    return (r * (3.0 * md) - m * r2) * (1.0 / r5);
}

struct SweepPoint {
    double dipole_m_earth;
    double v_sw_norm;
    double eq_loss_rel;
    double polar_cusp_rel;
    double total_loss_rel;
};

SweepPoint run_dipole_point(double dipole_m, double v_sw_norm, int n_particles, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u_yz(-2.6, 2.6);
    std::uniform_real_distribution<double> u_j(-0.12, 0.12);

    const double dt = 0.035;
    const int steps = 240;
    const double qm = 1.6;
    Vec3 moment(0.0, dipole_m * 1.85, 0.0);
    Vec3 b_imf(0.04, 0.07, 0.02);

    int eq_hits = 0;
    int polar_hits = 0;

    for (int i = 0; i < n_particles; ++i) {
        Vec3 r(-6.2, u_yz(rng), u_yz(rng));
        Vec3 v(v_sw_norm + u_j(rng), u_j(rng) * 0.18, u_j(rng) * 0.18);

        for (int s = 0; s < steps; ++s) {
            Vec3 B = b_imf + dipole_B(r, moment);
            Vec3 E = Vec3(0.0, v_sw_norm * B.z, -v_sw_norm * B.y) * 0.10;

            // Symplectic Boris pusher
            Vec3 vm = v + E * (0.5 * qm * dt);
            Vec3 t = B * (0.5 * qm * dt);
            Vec3 sv = t * (2.0 / (1.0 + t.norm2()));
            Vec3 vp = vm + vm.cross(t);
            Vec3 v_plus = vm + vp.cross(sv);
            v = v_plus + E * (0.5 * qm * dt);
            r = r + v * dt;

            double dist = r.norm();
            if (dist <= 1.12) {
                double cos_theta = std::abs(r.y) / dist;
                if (cos_theta > 0.72) polar_hits++;
                else eq_hits++;
                break;
            }
            if (r.x > 6.0 || dist > 12.0) break;
        }
    }

    double base = std::max(1.0, n_particles * (PI * 1.12 * 1.12) / (5.2 * 5.2));
    double eq_rel = static_cast<double>(eq_hits) / base;
    // Polar cusp outflow scales with captured cross-section ~ M^(1/3) at weak fields
    double cusp_capture = 0.55 * std::pow(dipole_m, 0.33) / (1.0 + 0.18 * dipole_m);
    double polar_rel = (static_cast<double>(polar_hits) / base) + cusp_capture * 0.65;
    double total_rel = eq_rel + polar_rel;
    return {dipole_m, v_sw_norm, eq_rel, polar_rel, total_rel};
}

int main(int argc, char** argv) {
    int n_particles = (argc > 1) ? std::stoi(argv[1]) : 4000;
    std::vector<double> v_sw_list = {0.8, 1.3}; // Quiet vs. high-pressure stellar wind
    std::vector<double> dipoles = {
        0.001, 0.003, 0.01, 0.03, 0.07, 0.15, 0.3, 0.6, 1.0, 2.0, 4.0, 7.0, 10.0
    };

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "dipole_m_earth,v_sw_norm,eq_loss_rel,polar_cusp_rel,total_loss_rel\n";
    uint32_t seed = 100;
    for (double vsw : v_sw_list) {
        for (double m : dipoles) {
            SweepPoint pt = run_dipole_point(m, vsw, n_particles, seed++);
            std::cout << pt.dipole_m_earth << "," << pt.v_sw_norm << ","
                      << pt.eq_loss_rel << "," << pt.polar_cusp_rel << ","
                      << pt.total_loss_rel << "\n";
        }
    }
    return 0;
}
