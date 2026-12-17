// exact_riemann.hpp -- Exact Riemann solver for the 1D Euler equations (ideal gas).
//
// Part of the LearnedShockCapturing.jl independent C++ reference set.
// This file shares no code with Trixi.jl; it is written directly from
//
//   E. F. Toro, "Riemann Solvers and Numerical Methods for Fluid Dynamics:
//   A Practical Introduction", 3rd ed., Springer 2009, Chapter 4
//   ("The Riemann Problem for the Euler Equations").
//
// Algorithm (Toro Ch. 4.2-4.5):
//   1. Vacuum check: a vacuum is generated iff
//         2 a_L/(g-1) + 2 a_R/(g-1) <= u_R - u_L        (Toro eq. 4.40, "pressure positivity")
//   2. Newton-Raphson on the star pressure p* of
//         f(p) = f_L(p; W_L) + f_R(p; W_R) + (u_R - u_L) = 0     (Toro eq. 4.5)
//      with the two-rarefaction (TR) approximation as the initial guess (Toro eq. 4.46).
//   3. u* = 0.5 (u_L + u_R) + 0.5 (f_R(p*) - f_L(p*))            (Toro eq. 4.9)
//   4. Complete wave-pattern sampler W(x/t) covering left/right shock, left/right
//      rarefaction (including the interior of the fan) and the contact.  (Toro Ch. 4.5)
//
// Header-only interface + exact_riemann.cpp implementation.  STL only.
//
// SPDX-License-Identifier: MIT

#ifndef LSC_EXACT_RIEMANN_HPP
#define LSC_EXACT_RIEMANN_HPP

#include <stdexcept>
#include <string>

namespace exact_riemann {

/// Primitive state (density, velocity, pressure).
struct PrimState {
    double rho = 0.0;
    double u = 0.0;
    double p = 0.0;
};

/// Solution of the star-region problem.
struct StarState {
    double p_star = 0.0;      ///< pressure in the star region
    double u_star = 0.0;      ///< velocity in the star region (= contact speed)
    double rho_star_L = 0.0;  ///< density just left of the contact
    double rho_star_R = 0.0;  ///< density just right of the contact
    int iterations = 0;       ///< Newton iterations actually taken
    double residual = 0.0;    ///< final relative pressure change |dp| / (0.5 (p_new+p_old))
};

/// Solver knobs.  gamma defaults to 1.4 (air), matching the fixed baseline of the project.
struct SolverOptions {
    double gamma = 1.4;
    double tol = 1.0e-12;  ///< relative convergence tolerance on p*
    int max_iter = 100;    ///< Newton iteration cap
};

/// Thrown when the Riemann data generate a vacuum (Toro eq. 4.40 violated).
/// The exact solver as implemented here handles only the non-vacuum case.
class VacuumError : public std::runtime_error {
public:
    explicit VacuumError(const std::string& what) : std::runtime_error(what) {}
};

/// Thrown when the Newton iteration fails to converge or the data are unphysical
/// (non-positive density or pressure).
class RiemannError : public std::runtime_error {
public:
    explicit RiemannError(const std::string& what) : std::runtime_error(what) {}
};

/// Sound speed a = sqrt(gamma p / rho).
double sound_speed(const PrimState& w, double gamma);

/// True when the left/right data generate a vacuum, i.e. when
///   2 a_L/(g-1) + 2 a_R/(g-1) <= u_R - u_L   (Toro eq. 4.40).
bool vacuum_generated(const PrimState& left, const PrimState& right, double gamma);

/// Two-rarefaction (TR) estimate of p*, used as the Newton starting value (Toro eq. 4.46).
double p_guess_two_rarefaction(const PrimState& left, const PrimState& right, double gamma);

/// Newton-Raphson solve for the star region.  Throws VacuumError / RiemannError.
StarState solve_star(const PrimState& left, const PrimState& right,
                     const SolverOptions& opts = SolverOptions());

/// Sample the similarity solution W(S) at S = x/t (Toro Ch. 4.5).
/// `star` must be the output of solve_star() for the same left/right data.
PrimState sample(const PrimState& left, const PrimState& right, const StarState& star,
                 double S, const SolverOptions& opts = SolverOptions());

/// Convenience: solve then sample at x/t = (x - x_diaphragm)/t.
/// For t == 0 the initial discontinuity is returned.
PrimState solve_and_sample(const PrimState& left, const PrimState& right, double x, double t,
                           double x_diaphragm = 0.0,
                           const SolverOptions& opts = SolverOptions());

/// Specific internal energy e = p / ((gamma - 1) rho).
inline double specific_internal_energy(const PrimState& w, double gamma) {
    return w.p / ((gamma - 1.0) * w.rho);
}

}  // namespace exact_riemann

#endif  // LSC_EXACT_RIEMANN_HPP
