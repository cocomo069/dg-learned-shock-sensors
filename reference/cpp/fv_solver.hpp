// fv_solver.hpp -- 1D finite-volume Euler solver core (header-only).
//
// Part of the LearnedShockCapturing.jl independent C++ reference set.
// Shares no code with Trixi.jl.  STL only.
//
// Spatial discretisation
//   * MUSCL reconstruction of PRIMITIVE variables (rho, u, p) with a slope limiter
//     (minmod default, van Leer optional).  Primitive-variable reconstruction is used
//     rather than Toro's conserved-variable form because it is markedly more robust
//     against negative pressure in blast-wave problems; the difference is O(h^2) and
//     therefore below the scheme's own truncation error.
//   * HLLC flux (see euler1d.hpp, Toro Ch. 10.4).
//   * Optional component-wise WENO5 reconstruction (Jiang & Shu 1996) of the primitive
//     variables in place of MUSCL.
//
// Time integration
//   * MUSCL-Hancock: the classic predictor-corrector of Toro Ch. 14.4 -- the
//     reconstructed interface states are evolved by dt/2 with the physical flux
//     difference inside the cell, then a single HLLC flux sweep advances the cell
//     averages.  Second order in space and time, one flux evaluation per step.
//   * SSPRK3: the three-stage strong-stability-preserving Runge-Kutta method of
//     Shu & Osher (1988), used as an alternative to the Hancock predictor and
//     mandatory for WENO5.
//
// Accuracy caveat (documented in README): the WENO5 reconstruction here is
// COMPONENT-WISE on primitive variables, not characteristic-wise.  Characteristic-wise
// decomposition would suppress the small residual oscillations that component-wise WENO
// leaves near strong shocks.  At the 10^4-10^5 cell counts used for the reference
// solutions the remaining difference is far below the discretisation error of any
// solution being compared against it, so component-wise suffices here.
//
// SPDX-License-Identifier: MIT

#ifndef LSC_FV_SOLVER_HPP
#define LSC_FV_SOLVER_HPP

#include "euler1d.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <cmath>
#include <string>
#include <vector>

namespace fv1d {

using euler1d::Cons;
using euler1d::Prim;

enum class Scheme { MusclHancock, MusclSSPRK3, Weno5SSPRK3 };
enum class Limiter { Minmod, VanLeer };
enum class BC { Transmissive, Reflective, Periodic };

inline std::string to_string(Scheme s) {
    switch (s) {
        case Scheme::MusclHancock: return "muscl_hancock";
        case Scheme::MusclSSPRK3: return "muscl_ssprk3";
        case Scheme::Weno5SSPRK3: return "weno5_ssprk3";
    }
    return "unknown";
}
inline std::string to_string(Limiter l) {
    return l == Limiter::Minmod ? "minmod" : "vanleer";
}
inline std::string to_string(BC b) {
    switch (b) {
        case BC::Transmissive: return "transmissive";
        case BC::Reflective: return "reflective";
        case BC::Periodic: return "periodic";
    }
    return "unknown";
}

struct Config {
    long cells = 400;
    double xmin = 0.0;
    double xmax = 1.0;
    double gamma = 1.4;
    double cfl = 0.5;
    double t_end = 0.2;
    Scheme scheme = Scheme::MusclHancock;
    Limiter limiter = Limiter::Minmod;
    BC bc_left = BC::Transmissive;
    BC bc_right = BC::Transmissive;
    /// Number of initial steps run at `startup_cfl_factor * cfl`.  Blast waves benefit
    /// from a gentler start while the initial discontinuity is still under-resolved.
    long startup_steps = 0;
    double startup_cfl_factor = 0.2;
    long max_steps = 100000000L;
};

struct RunStats {
    long steps = 0;
    double t_final = 0.0;
    double wall_time_s = 0.0;
    double dt_min = 0.0;
    double dt_max = 0.0;
    double rho_min = 0.0;
    double rho_max = 0.0;
    double p_min = 0.0;
    double p_max = 0.0;
    double mass_initial = 0.0;
    double mass_final = 0.0;
    double energy_initial = 0.0;
    double energy_final = 0.0;
};

/// Number of ghost cells.  Three are needed by WENO5; MUSCL needs two.  We always
/// allocate three so the scheme can be switched without reallocating.
inline constexpr int kNumGhost = 3;

class Solver {
public:
    explicit Solver(const Config& cfg) : cfg_(cfg) {
        n_ = cfg_.cells;
        dx_ = (cfg_.xmax - cfg_.xmin) / static_cast<double>(n_);
        total_ = n_ + 2 * kNumGhost;
        q_.assign(static_cast<size_t>(total_), Cons{0.0, 0.0, 0.0});
        w_.assign(static_cast<size_t>(total_), Prim{0.0, 0.0, 0.0});
    }

    double dx() const { return dx_; }
    long cells() const { return n_; }

    /// Cell-centre coordinate of interior cell m (0-based).
    double x_center(long m) const {
        return cfg_.xmin + (static_cast<double>(m) + 0.5) * dx_;
    }

    /// Set the initial condition from cell-averaged primitive states (size == cells).
    void set_initial_prim(const std::vector<Prim>& w0) {
        for (long m = 0; m < n_; ++m) {
            q_[static_cast<size_t>(kNumGhost + m)] = euler1d::prim2cons(w0[static_cast<size_t>(m)],
                                                                       cfg_.gamma);
        }
    }

    /// Set the initial condition from cell-averaged CONSERVED states (size == cells).
    /// This is the preferred entry point: for discontinuous data the exact cell average
    /// of the conserved variables is the correct finite-volume projection.
    void set_initial_cons(const std::vector<Cons>& q0) {
        for (long m = 0; m < n_; ++m) {
            q_[static_cast<size_t>(kNumGhost + m)] = q0[static_cast<size_t>(m)];
        }
    }

    /// Interior solution in primitive variables.
    std::vector<Prim> primitives() const {
        std::vector<Prim> out(static_cast<size_t>(n_));
        for (long m = 0; m < n_; ++m) {
            out[static_cast<size_t>(m)] =
                euler1d::cons2prim(q_[static_cast<size_t>(kNumGhost + m)], cfg_.gamma);
        }
        return out;
    }

    /// Integrate to cfg.t_end.  Throws euler1d::PositivityError on failure.
    RunStats run() {
        using clock = std::chrono::steady_clock;
        const auto wall0 = clock::now();

        RunStats st;
        accumulate_conserved(st.mass_initial, st.energy_initial);

        double t = 0.0;
        long step = 0;
        st.dt_min = std::numeric_limits<double>::infinity();
        st.dt_max = 0.0;

        while (t < cfg_.t_end && step < cfg_.max_steps) {
            apply_bc();
            double dt = compute_dt();
            if (step < cfg_.startup_steps) dt *= cfg_.startup_cfl_factor;
            if (t + dt > cfg_.t_end) dt = cfg_.t_end - t;
            if (!(dt > 0.0)) break;

            switch (cfg_.scheme) {
                case Scheme::MusclHancock: step_muscl_hancock(dt, t); break;
                case Scheme::MusclSSPRK3: step_ssprk3(dt, t, /*weno=*/false); break;
                case Scheme::Weno5SSPRK3: step_ssprk3(dt, t, /*weno=*/true); break;
            }

            t += dt;
            ++step;
            st.dt_min = std::min(st.dt_min, dt);
            st.dt_max = std::max(st.dt_max, dt);
        }

        st.steps = step;
        st.t_final = t;
        accumulate_conserved(st.mass_final, st.energy_final);
        compute_extrema(st.rho_min, st.rho_max, st.p_min, st.p_max);
        st.wall_time_s =
            std::chrono::duration<double>(clock::now() - wall0).count();
        if (!std::isfinite(st.dt_min)) st.dt_min = 0.0;
        return st;
    }

private:
    Config cfg_;
    long n_ = 0;
    long total_ = 0;
    double dx_ = 0.0;
    std::vector<Cons> q_;
    std::vector<Prim> w_;

    // ---------------------------------------------------------------- helpers

    void accumulate_conserved(double& mass, double& energy) const {
        mass = 0.0;
        energy = 0.0;
        for (long m = 0; m < n_; ++m) {
            const Cons& u = q_[static_cast<size_t>(kNumGhost + m)];
            mass += u[0] * dx_;
            energy += u[2] * dx_;
        }
    }

    void compute_extrema(double& rmin, double& rmax, double& pmin, double& pmax) const {
        rmin = pmin = std::numeric_limits<double>::infinity();
        rmax = pmax = -std::numeric_limits<double>::infinity();
        for (long m = 0; m < n_; ++m) {
            const Prim w = euler1d::cons2prim(q_[static_cast<size_t>(kNumGhost + m)], cfg_.gamma);
            rmin = std::min(rmin, w[0]);
            rmax = std::max(rmax, w[0]);
            pmin = std::min(pmin, w[2]);
            pmax = std::max(pmax, w[2]);
        }
    }

    void apply_bc() { apply_bc_to(q_); }

    void apply_bc_to(std::vector<Cons>& q) const {
        const long lo = kNumGhost;              // first interior
        const long hi = kNumGhost + n_ - 1;     // last interior
        for (int k = 0; k < kNumGhost; ++k) {
            // ---- left
            switch (cfg_.bc_left) {
                case BC::Transmissive:
                    q[static_cast<size_t>(lo - 1 - k)] = q[static_cast<size_t>(lo)];
                    break;
                case BC::Reflective: {
                    Cons m = q[static_cast<size_t>(lo + k)];
                    m[1] = -m[1];
                    q[static_cast<size_t>(lo - 1 - k)] = m;
                    break;
                }
                case BC::Periodic:
                    q[static_cast<size_t>(lo - 1 - k)] = q[static_cast<size_t>(hi - k)];
                    break;
            }
            // ---- right
            switch (cfg_.bc_right) {
                case BC::Transmissive:
                    q[static_cast<size_t>(hi + 1 + k)] = q[static_cast<size_t>(hi)];
                    break;
                case BC::Reflective: {
                    Cons m = q[static_cast<size_t>(hi - k)];
                    m[1] = -m[1];
                    q[static_cast<size_t>(hi + 1 + k)] = m;
                    break;
                }
                case BC::Periodic:
                    q[static_cast<size_t>(hi + 1 + k)] = q[static_cast<size_t>(lo + k)];
                    break;
            }
        }
    }

    double compute_dt() const {
        double smax = 0.0;
        for (long m = 0; m < n_; ++m) {
            const Prim w = euler1d::cons2prim(q_[static_cast<size_t>(kNumGhost + m)], cfg_.gamma);
            euler1d::assert_positive(q_[static_cast<size_t>(kNumGhost + m)], cfg_.gamma,
                                     "time-step computation", m);
            const double a = euler1d::sound_speed(w[0], w[2], cfg_.gamma);
            smax = std::max(smax, std::fabs(w[1]) + a);
        }
        if (!(smax > 0.0)) return cfg_.t_end;  // quiescent field
        return cfg_.cfl * dx_ / smax;
    }

    static double minmod(double a, double b) {
        if (a * b <= 0.0) return 0.0;
        return (std::fabs(a) < std::fabs(b)) ? a : b;
    }

    static double vanleer(double a, double b) {
        // van Leer's harmonic-mean limiter; reduces to 0 at extrema, second order elsewhere.
        const double denom = std::fabs(a) + std::fabs(b);
        if (denom <= 0.0) return 0.0;
        if (a * b <= 0.0) return 0.0;
        return (a * std::fabs(b) + std::fabs(a) * b) / denom;
    }

    double limit(double a, double b) const {
        return (cfg_.limiter == Limiter::Minmod) ? minmod(a, b) : vanleer(a, b);
    }

    void fill_primitives(const std::vector<Cons>& q) {
        for (long j = 0; j < total_; ++j) {
            w_[static_cast<size_t>(j)] = euler1d::cons2prim(q[static_cast<size_t>(j)], cfg_.gamma);
        }
    }

    /// Jiang & Shu (1996) fifth-order WENO reconstruction of the value at the RIGHT
    /// edge of the cell holding v2, from the stencil (v0,v1,v2,v3,v4).
    /// Reversing the stencil gives the left-edge / right-biased value by symmetry.
    static double weno5(double v0, double v1, double v2, double v3, double v4) {
        constexpr double eps = 1.0e-6;
        const double p0 = (2.0 * v0 - 7.0 * v1 + 11.0 * v2) / 6.0;
        const double p1 = (-v1 + 5.0 * v2 + 2.0 * v3) / 6.0;
        const double p2 = (2.0 * v2 + 5.0 * v3 - v4) / 6.0;

        const double b0 = 13.0 / 12.0 * (v0 - 2.0 * v1 + v2) * (v0 - 2.0 * v1 + v2) +
                          0.25 * (v0 - 4.0 * v1 + 3.0 * v2) * (v0 - 4.0 * v1 + 3.0 * v2);
        const double b1 = 13.0 / 12.0 * (v1 - 2.0 * v2 + v3) * (v1 - 2.0 * v2 + v3) +
                          0.25 * (v1 - v3) * (v1 - v3);
        const double b2 = 13.0 / 12.0 * (v2 - 2.0 * v3 + v4) * (v2 - 2.0 * v3 + v4) +
                          0.25 * (3.0 * v2 - 4.0 * v3 + v4) * (3.0 * v2 - 4.0 * v3 + v4);

        const double a0 = 0.1 / ((eps + b0) * (eps + b0));
        const double a1 = 0.6 / ((eps + b1) * (eps + b1));
        const double a2 = 0.3 / ((eps + b2) * (eps + b2));
        const double s = a0 + a1 + a2;
        return (a0 * p0 + a1 * p1 + a2 * p2) / s;
    }

    /// Reconstruct the two states either side of each of the n_+1 interior interfaces.
    /// Interface k (k = 0..n_) separates cell (kNumGhost-1+k) from cell (kNumGhost+k).
    void reconstruct(bool weno, std::vector<Prim>& face_l, std::vector<Prim>& face_r) {
        const size_t nfaces = static_cast<size_t>(n_ + 1);
        face_l.resize(nfaces);
        face_r.resize(nfaces);

        if (weno) {
            for (long k = 0; k <= n_; ++k) {
                const long j = kNumGhost - 1 + k;  // cell to the left of the interface
                for (int c = 0; c < 3; ++c) {
                    face_l[static_cast<size_t>(k)][c] =
                        weno5(w_[static_cast<size_t>(j - 2)][c], w_[static_cast<size_t>(j - 1)][c],
                              w_[static_cast<size_t>(j)][c], w_[static_cast<size_t>(j + 1)][c],
                              w_[static_cast<size_t>(j + 2)][c]);
                    face_r[static_cast<size_t>(k)][c] =
                        weno5(w_[static_cast<size_t>(j + 3)][c], w_[static_cast<size_t>(j + 2)][c],
                              w_[static_cast<size_t>(j + 1)][c], w_[static_cast<size_t>(j)][c],
                              w_[static_cast<size_t>(j - 1)][c]);
                }
                // Positivity safeguard: fall back to the first-order (cell-average) value
                // if the high-order reconstruction produced a non-physical state.
                fallback_if_bad(face_l[static_cast<size_t>(k)], w_[static_cast<size_t>(j)]);
                fallback_if_bad(face_r[static_cast<size_t>(k)], w_[static_cast<size_t>(j + 1)]);
            }
            return;
        }

        // MUSCL: limited slopes, then edge values, for cells kNumGhost-1 .. kNumGhost+n_.
        const long jlo = kNumGhost - 1;
        const long jhi = kNumGhost + n_;
        std::vector<Prim> wl(static_cast<size_t>(total_)), wr(static_cast<size_t>(total_));
        for (long j = jlo; j <= jhi; ++j) {
            Prim slope{0.0, 0.0, 0.0};
            for (int c = 0; c < 3; ++c) {
                const double dm = w_[static_cast<size_t>(j)][c] - w_[static_cast<size_t>(j - 1)][c];
                const double dp = w_[static_cast<size_t>(j + 1)][c] - w_[static_cast<size_t>(j)][c];
                slope[c] = limit(dm, dp);
            }
            Prim a, b;
            for (int c = 0; c < 3; ++c) {
                a[c] = w_[static_cast<size_t>(j)][c] - 0.5 * slope[c];
                b[c] = w_[static_cast<size_t>(j)][c] + 0.5 * slope[c];
            }
            // If either edge state lost positivity, drop this cell to first order.
            if (!good(a) || !good(b)) {
                a = w_[static_cast<size_t>(j)];
                b = w_[static_cast<size_t>(j)];
            }
            wl[static_cast<size_t>(j)] = a;
            wr[static_cast<size_t>(j)] = b;
        }
        for (long k = 0; k <= n_; ++k) {
            face_l[static_cast<size_t>(k)] = wr[static_cast<size_t>(kNumGhost - 1 + k)];
            face_r[static_cast<size_t>(k)] = wl[static_cast<size_t>(kNumGhost + k)];
        }
    }

    static bool good(const Prim& w) {
        return w[0] > 0.0 && w[2] > 0.0 && std::isfinite(w[0]) && std::isfinite(w[1]) &&
               std::isfinite(w[2]);
    }

    static void fallback_if_bad(Prim& w, const Prim& safe) {
        if (!good(w)) w = safe;
    }

    /// Semi-discrete right-hand side L(q) = -(F_{k+1} - F_k)/dx on the interior cells.
    void rhs(const std::vector<Cons>& q, bool weno, std::vector<Cons>& out) {
        fill_primitives(q);
        std::vector<Prim> face_l, face_r;
        reconstruct(weno, face_l, face_r);

        std::vector<Cons> F(static_cast<size_t>(n_ + 1));
        for (long k = 0; k <= n_; ++k) {
            F[static_cast<size_t>(k)] = euler1d::hllc_flux(face_l[static_cast<size_t>(k)],
                                                           face_r[static_cast<size_t>(k)],
                                                           cfg_.gamma);
        }
        out.assign(static_cast<size_t>(n_), Cons{0.0, 0.0, 0.0});
        for (long m = 0; m < n_; ++m) {
            for (int c = 0; c < 3; ++c) {
                out[static_cast<size_t>(m)][c] =
                    -(F[static_cast<size_t>(m + 1)][c] - F[static_cast<size_t>(m)][c]) / dx_;
            }
        }
    }

    // ------------------------------------------------------------- time steps

    /// MUSCL-Hancock (Toro Ch. 14.4): reconstruct, evolve the edge states by dt/2 using
    /// the physical flux difference within the cell, then one HLLC sweep.
    void step_muscl_hancock(double dt, double t) {
        fill_primitives(q_);

        const long jlo = kNumGhost - 1;
        const long jhi = kNumGhost + n_;
        std::vector<Prim> wl(static_cast<size_t>(total_)), wr(static_cast<size_t>(total_));

        for (long j = jlo; j <= jhi; ++j) {
            const Prim& wc = w_[static_cast<size_t>(j)];
            Prim slope{0.0, 0.0, 0.0};
            for (int c = 0; c < 3; ++c) {
                const double dm = wc[c] - w_[static_cast<size_t>(j - 1)][c];
                const double dp = w_[static_cast<size_t>(j + 1)][c] - wc[c];
                slope[c] = limit(dm, dp);
            }
            Prim a, b;
            for (int c = 0; c < 3; ++c) {
                a[c] = wc[c] - 0.5 * slope[c];
                b[c] = wc[c] + 0.5 * slope[c];
            }
            if (!good(a) || !good(b)) {
                a = wc;
                b = wc;
            }

            // Hancock half-step evolution in conserved variables.
            const Cons QA = euler1d::prim2cons(a, cfg_.gamma);
            const Cons QB = euler1d::prim2cons(b, cfg_.gamma);
            const Cons FA = euler1d::flux_from_prim(a, cfg_.gamma);
            const Cons FB = euler1d::flux_from_prim(b, cfg_.gamma);
            const double h = 0.5 * dt / dx_;
            Cons QAn, QBn;
            for (int c = 0; c < 3; ++c) {
                const double d = h * (FA[c] - FB[c]);
                QAn[c] = QA[c] + d;
                QBn[c] = QB[c] + d;
            }
            Prim an = euler1d::cons2prim(QAn, cfg_.gamma);
            Prim bn = euler1d::cons2prim(QBn, cfg_.gamma);
            // If the predictor destroyed positivity, use the unevolved (or first-order) states.
            if (!good(an) || !good(bn)) {
                an = a;
                bn = b;
                if (!good(an) || !good(bn)) {
                    an = wc;
                    bn = wc;
                }
            }
            wl[static_cast<size_t>(j)] = an;
            wr[static_cast<size_t>(j)] = bn;
        }

        std::vector<Cons> F(static_cast<size_t>(n_ + 1));
        for (long k = 0; k <= n_; ++k) {
            F[static_cast<size_t>(k)] = euler1d::hllc_flux(wr[static_cast<size_t>(kNumGhost - 1 + k)],
                                                           wl[static_cast<size_t>(kNumGhost + k)],
                                                           cfg_.gamma);
        }
        const double lam = dt / dx_;
        for (long m = 0; m < n_; ++m) {
            Cons& u = q_[static_cast<size_t>(kNumGhost + m)];
            for (int c = 0; c < 3; ++c) {
                u[c] -= lam * (F[static_cast<size_t>(m + 1)][c] - F[static_cast<size_t>(m)][c]);
            }
            euler1d::assert_positive(u, cfg_.gamma, "MUSCL-Hancock update", m, t + dt);
        }
    }

    /// Three-stage SSP Runge-Kutta of Shu & Osher (1988), order 3.
    void step_ssprk3(double dt, double t, bool weno) {
        std::vector<Cons> q0 = q_;
        std::vector<Cons> L;

        // stage 1: q1 = q0 + dt L(q0)
        apply_bc_to(q_);
        rhs(q_, weno, L);
        for (long m = 0; m < n_; ++m) {
            for (int c = 0; c < 3; ++c) {
                q_[static_cast<size_t>(kNumGhost + m)][c] =
                    q0[static_cast<size_t>(kNumGhost + m)][c] + dt * L[static_cast<size_t>(m)][c];
            }
            euler1d::assert_positive(q_[static_cast<size_t>(kNumGhost + m)], cfg_.gamma,
                                     "SSPRK3 stage 1", m, t + dt);
        }

        // stage 2: q2 = 3/4 q0 + 1/4 (q1 + dt L(q1))
        apply_bc_to(q_);
        rhs(q_, weno, L);
        for (long m = 0; m < n_; ++m) {
            for (int c = 0; c < 3; ++c) {
                const double q1 = q_[static_cast<size_t>(kNumGhost + m)][c];
                q_[static_cast<size_t>(kNumGhost + m)][c] =
                    0.75 * q0[static_cast<size_t>(kNumGhost + m)][c] +
                    0.25 * (q1 + dt * L[static_cast<size_t>(m)][c]);
            }
            euler1d::assert_positive(q_[static_cast<size_t>(kNumGhost + m)], cfg_.gamma,
                                     "SSPRK3 stage 2", m, t + dt);
        }

        // stage 3: q^{n+1} = 1/3 q0 + 2/3 (q2 + dt L(q2))
        apply_bc_to(q_);
        rhs(q_, weno, L);
        for (long m = 0; m < n_; ++m) {
            for (int c = 0; c < 3; ++c) {
                const double q2 = q_[static_cast<size_t>(kNumGhost + m)][c];
                q_[static_cast<size_t>(kNumGhost + m)][c] =
                    (1.0 / 3.0) * q0[static_cast<size_t>(kNumGhost + m)][c] +
                    (2.0 / 3.0) * (q2 + dt * L[static_cast<size_t>(m)][c]);
            }
            euler1d::assert_positive(q_[static_cast<size_t>(kNumGhost + m)], cfg_.gamma,
                                     "SSPRK3 stage 3", m, t + dt);
        }
    }
};

}  // namespace fv1d

#endif  // LSC_FV_SOLVER_HPP
