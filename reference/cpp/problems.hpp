// problems.hpp -- built-in 1D benchmark initial conditions (header-only).
//
// Part of the LearnedShockCapturing.jl independent C++ reference set.
// Shares no code with Trixi.jl; the Sedov energy deposition is *replicated* from the
// Trixi elixir cited below so that the reference and the DG runs solve the same problem.
//
// SPDX-License-Identifier: MIT

#ifndef LSC_PROBLEMS_HPP
#define LSC_PROBLEMS_HPP

#include "euler1d.hpp"
#include "fv_solver.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace problems {

using euler1d::Cons;
using euler1d::Prim;

enum class Kind { Sod, ModifiedSod, ShuOsher, Sedov1D, Custom };

/// How the initial condition is projected onto the finite-volume cells.
///   Average -- exact cell average of the CONSERVED variables (default; the correct
///              finite-volume projection, and mesh-convergent for discontinuous data).
///   Center  -- point value of the primitive state at the cell centre (what a nodal
///              DG code such as Trixi effectively does at its nodes).
enum class Sampling { Average, Center };

struct Definition {
    Kind kind = Kind::Sod;
    std::string name = "sod";
    double xmin = 0.0;
    double xmax = 1.0;
    double gamma = 1.4;
    double t_end = 0.2;
    fv1d::BC bc_left = fv1d::BC::Transmissive;
    fv1d::BC bc_right = fv1d::BC::Transmissive;

    // Riemann-type data (Sod / modified Sod / Shu-Osher left state).
    double x0 = 0.5;
    Prim left{1.0, 0.0, 1.0};
    Prim right{0.125, 0.0, 0.1};
};

// ---------------------------------------------------------------------------
// Sedov blast wave, 1D -- replicated EXACTLY from Trixi's
//   Trixi.jl/examples/tree_1d_dgsem/elixir_euler_sedov_blast_wave.jl
// which in turn follows example 35.1.4 of the FLASH user guide
//   https://flash.rochester.edu/site/flashcode/user_support/flash4_ug_4p8.pdf
//
// Trixi source (verbatim, for audit):
//     r0 = 0.21875f0          # = 3.5 * smallest dx (domain length 4, max refinement 6)
//     E  = 1
//     p0_inner = 6 * (equations.gamma - 1) * E / (3 * pi * r0)
//     p0_outer = 1.0e-5
//     rho = 1 ; v1 = 0 ; p = r > r0 ? p0_outer : p0_inner
// with `inicenter = 0`, `r = |x|`, domain [-2, 2], PERIODIC boundaries, tspan (0, 12.5).
//
// Note the `3 * pi * r0` denominator: this is the FLASH *three-dimensional* normalisation
// (energy E spread over a sphere of radius r0) carried over unchanged into the 1D setup.
// It is NOT the 1D-consistent value.  We reproduce it exactly as written because the point
// of this reference is to solve the same problem Trixi solves, not a "corrected" one.
// ---------------------------------------------------------------------------
namespace sedov {
inline constexpr double kR0 = 0.21875;      ///< Trixi: 0.21875f0
inline constexpr double kE = 1.0;           ///< Trixi: E = 1
inline constexpr double kPOuter = 1.0e-5;   ///< Trixi: p0_outer = 1.0e-5
/// M_PI is a POSIX extension, not standard C++; spell pi out so the build is portable.
inline constexpr double kPi = 3.14159265358979323846;
inline double p_inner(double gamma) {
    return 6.0 * (gamma - 1.0) * kE / (3.0 * kPi * kR0);
}
}  // namespace sedov

// ---------------------------------------------------------------------------
// Shu-Osher -- Example 8 of Shu & Osher, JCP 83 (1989) 32-78.
// Trixi's Trixi.jl/examples/tree_1d_dgsem/elixir_euler_shu_osher.jl writes the
// left state in exact form; the familiar decimals are the same numbers:
//     rho_L = 27/7          = 3.857142857...   ("3.857143")
//     u_L   = 4 sqrt(35)/9  = 2.629369017...   ("2.629369")
//     p_L   = 31/3          = 10.33333333...   ("10.33333")
// We use the exact forms so the reference and Trixi start from bit-comparable data.
// Right state: rho = 1 + 0.2 sin(5x), u = 0, p = 1, for x > x0 = -4.
// Domain [-5, 5].  t_end = 1.8 is the classical literature value (Trixi's elixir uses 2.0;
// pass --t 2.0 to match it).
// ---------------------------------------------------------------------------
namespace shu_osher {
inline constexpr double kX0 = -4.0;
inline double rho_left() { return 27.0 / 7.0; }
inline double u_left() { return 4.0 * std::sqrt(35.0) / 9.0; }
inline double p_left() { return 31.0 / 3.0; }
inline double rho_right(double x) { return 1.0 + 0.2 * std::sin(5.0 * x); }
/// Exact mean of 1 + 0.2 sin(5x) over [a, b]:  antiderivative x - 0.04 cos(5x).
inline double rho_right_mean(double a, double b) {
    if (b <= a) return rho_right(0.5 * (a + b));
    return 1.0 - 0.04 * (std::cos(5.0 * b) - std::cos(5.0 * a)) / (b - a);
}
}  // namespace shu_osher

inline Definition make_definition(Kind kind, double gamma) {
    Definition d;
    d.kind = kind;
    d.gamma = gamma;
    switch (kind) {
        case Kind::Sod:
            d.name = "sod";
            d.xmin = 0.0; d.xmax = 1.0; d.x0 = 0.5; d.t_end = 0.2;
            d.left = Prim{1.0, 0.0, 1.0};
            d.right = Prim{0.125, 0.0, 0.1};
            d.bc_left = d.bc_right = fv1d::BC::Transmissive;
            break;
        case Kind::ModifiedSod:
            // Toro's Test 1 as used by Trixi's elixir_euler_modified_sod.jl
            // (left sonic rarefaction; entropy-condition probe).
            d.name = "modified_sod";
            d.xmin = 0.0; d.xmax = 1.0; d.x0 = 0.3; d.t_end = 0.2;
            d.left = Prim{1.0, 0.75, 1.0};
            d.right = Prim{0.125, 0.0, 0.1};
            d.bc_left = d.bc_right = fv1d::BC::Transmissive;
            break;
        case Kind::ShuOsher:
            d.name = "shu_osher";
            d.xmin = -5.0; d.xmax = 5.0; d.x0 = shu_osher::kX0; d.t_end = 1.8;
            d.left = Prim{shu_osher::rho_left(), shu_osher::u_left(), shu_osher::p_left()};
            d.right = Prim{1.0, 0.0, 1.0};  // rho overridden by the sine
            d.bc_left = d.bc_right = fv1d::BC::Transmissive;
            break;
        case Kind::Sedov1D:
            d.name = "sedov1d";
            d.xmin = -2.0; d.xmax = 2.0; d.x0 = 0.0; d.t_end = 12.5;
            d.left = Prim{1.0, 0.0, sedov::p_inner(gamma)};
            d.right = Prim{1.0, 0.0, sedov::kPOuter};
            // Trixi's elixir uses periodicity = true.
            d.bc_left = d.bc_right = fv1d::BC::Periodic;
            break;
        case Kind::Custom:
            d.name = "custom";
            break;
    }
    return d;
}

/// Point value of the primitive state (used by Sampling::Center and as a fallback).
inline Prim point_value(const Definition& d, double x) {
    switch (d.kind) {
        case Kind::Sod:
        case Kind::ModifiedSod:
            return (x < d.x0) ? d.left : d.right;
        case Kind::ShuOsher:
            if (x <= d.x0) return d.left;
            return Prim{shu_osher::rho_right(x), 0.0, 1.0};
        case Kind::Sedov1D:
            return (std::fabs(x) > sedov::kR0)
                       ? Prim{1.0, 0.0, sedov::kPOuter}
                       : Prim{1.0, 0.0, sedov::p_inner(d.gamma)};
        case Kind::Custom:
            break;
    }
    return d.left;
}

/// Exact cell average of the CONSERVED state over [xl, xr].
inline Cons cell_average(const Definition& d, double xl, double xr) {
    const double g = d.gamma;
    const double h = xr - xl;

    auto blend = [&](const Cons& a, double la, const Cons& b, double lb) {
        Cons out{};
        for (int c = 0; c < 3; ++c) out[c] = (a[c] * la + b[c] * lb) / (la + lb);
        return out;
    };

    switch (d.kind) {
        case Kind::Sod:
        case Kind::ModifiedSod: {
            const double lL = std::max(0.0, std::min(xr, d.x0) - xl);
            const double lR = h - lL;
            if (lL <= 0.0) return euler1d::prim2cons(d.right, g);
            if (lR <= 0.0) return euler1d::prim2cons(d.left, g);
            return blend(euler1d::prim2cons(d.left, g), lL, euler1d::prim2cons(d.right, g), lR);
        }
        case Kind::ShuOsher: {
            const double lL = std::max(0.0, std::min(xr, d.x0) - xl);
            const double lR = h - lL;
            // Right part: u = 0 and p = 1 are constant, so averaging the conserved
            // variables reduces exactly to averaging rho (rho*u = 0, E = p/(g-1)).
            if (lR <= 0.0) return euler1d::prim2cons(d.left, g);
            const double a = std::max(xl, d.x0);
            const double rho_bar = shu_osher::rho_right_mean(a, xr);
            const Cons right_avg = euler1d::prim2cons(Prim{rho_bar, 0.0, 1.0}, g);
            if (lL <= 0.0) return right_avg;
            return blend(euler1d::prim2cons(d.left, g), lL, right_avg, lR);
        }
        case Kind::Sedov1D: {
            // rho = 1 and u = 0 everywhere, so E = p/(g-1): averaging p is exactly
            // averaging the conserved energy.  Overlap of [xl,xr] with [-r0, r0].
            const double r0 = sedov::kR0;
            const double ov = std::max(0.0, std::min(xr, r0) - std::max(xl, -r0));
            const double lo = h - ov;
            const Cons inner = euler1d::prim2cons(Prim{1.0, 0.0, sedov::p_inner(g)}, g);
            const Cons outer = euler1d::prim2cons(Prim{1.0, 0.0, sedov::kPOuter}, g);
            if (ov <= 0.0) return outer;
            if (lo <= 0.0) return inner;
            return blend(inner, ov, outer, lo);
        }
        case Kind::Custom:
            break;
    }
    return euler1d::prim2cons(point_value(d, 0.5 * (xl + xr)), g);
}

/// Build the initial conserved state on `cells` uniform cells spanning [xmin, xmax].
inline std::vector<Cons> initial_state(const Definition& d, long cells, double xmin, double xmax,
                                       Sampling sampling) {
    std::vector<Cons> q(static_cast<size_t>(cells));
    const double dx = (xmax - xmin) / static_cast<double>(cells);
    for (long m = 0; m < cells; ++m) {
        const double xl = xmin + static_cast<double>(m) * dx;
        const double xr = xl + dx;
        q[static_cast<size_t>(m)] = (sampling == Sampling::Average)
                                        ? cell_average(d, xl, xr)
                                        : euler1d::prim2cons(point_value(d, 0.5 * (xl + xr)),
                                                             d.gamma);
    }
    return q;
}

}  // namespace problems

#endif  // LSC_PROBLEMS_HPP
