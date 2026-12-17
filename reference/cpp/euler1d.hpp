// euler1d.hpp -- 1D compressible Euler primitives, conserved variables and the HLLC flux.
//
// Part of the LearnedShockCapturing.jl independent C++ reference set.
// Shares no code with Trixi.jl.  STL only, header-only.
//
// References:
//   E. F. Toro, "Riemann Solvers and Numerical Methods for Fluid Dynamics", 3rd ed.,
//   Springer 2009 -- Chapter 3 (Euler equations), Chapter 10 (HLLC).
//
// SPDX-License-Identifier: MIT

#ifndef LSC_EULER1D_HPP
#define LSC_EULER1D_HPP

#include <array>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>

namespace euler1d {

/// Conserved variables U = (rho, rho u, E).
using Cons = std::array<double, 3>;
/// Primitive variables W = (rho, u, p).
using Prim = std::array<double, 3>;

/// Thrown when a state loses positivity (negative density or pressure).
class PositivityError : public std::runtime_error {
public:
    explicit PositivityError(const std::string& what) : std::runtime_error(what) {}
};

inline Cons prim2cons(const Prim& w, double gamma) {
    const double rho = w[0], u = w[1], p = w[2];
    return Cons{rho, rho * u, p / (gamma - 1.0) + 0.5 * rho * u * u};
}

inline Prim cons2prim(const Cons& q, double gamma) {
    const double rho = q[0];
    const double u = q[1] / rho;
    const double p = (gamma - 1.0) * (q[2] - 0.5 * q[1] * q[1] / rho);
    return Prim{rho, u, p};
}

inline double pressure(const Cons& q, double gamma) {
    return (gamma - 1.0) * (q[2] - 0.5 * q[1] * q[1] / q[0]);
}

inline double sound_speed(double rho, double p, double gamma) { return std::sqrt(gamma * p / rho); }

/// Physical flux F(U) = (rho u, rho u^2 + p, u (E + p)).
inline Cons flux(const Cons& q, double gamma) {
    const double rho = q[0];
    const double u = q[1] / rho;
    const double p = (gamma - 1.0) * (q[2] - 0.5 * q[1] * q[1] / rho);
    return Cons{q[1], q[1] * u + p, u * (q[2] + p)};
}

/// Same, but when the primitive state is already available (avoids a redundant divide).
inline Cons flux_from_prim(const Prim& w, double gamma) {
    const double rho = w[0], u = w[1], p = w[2];
    const double E = p / (gamma - 1.0) + 0.5 * rho * u * u;
    return Cons{rho * u, rho * u * u + p, u * (E + p)};
}

/// Throw a descriptive PositivityError if rho or p is non-positive / non-finite.
inline void assert_positive(const Cons& q, double gamma, const char* where, long index = -1,
                            double t = -1.0) {
    const double rho = q[0];
    const double p = (gamma - 1.0) * (q[2] - 0.5 * q[1] * q[1] / rho);
    if (!(rho > 0.0) || !(p > 0.0) || !std::isfinite(rho) || !std::isfinite(p)) {
        std::ostringstream os;
        os << "fv1d: loss of positivity in " << where;
        if (index >= 0) os << " at cell " << index;
        if (t >= 0.0) os << ", t = " << t;
        os << ": rho = " << rho << ", p = " << p;
        throw PositivityError(os.str());
    }
}

// ---------------------------------------------------------------------------
// HLLC approximate Riemann solver -- Toro, Ch. 10.4
// ---------------------------------------------------------------------------
//
// Wave-speed estimates use the pressure-based (adaptive) formulation of Toro
// eqs. 10.59-10.60, which is the robust choice for strong shocks (Sedov):
//
//   p_pvrs = 0.5 (p_L + p_R) - 0.5 (u_R - u_L) rho_bar a_bar        (eq. 10.61, PVRS)
//   p_star = max(0, p_pvrs)
//   q_K    = 1                                    if p_star <= p_K
//          = sqrt(1 + (g+1)/(2g) (p_star/p_K - 1)) otherwise         (eq. 10.60)
//   S_L    = u_L - a_L q_L,   S_R = u_R + a_R q_R                    (eq. 10.59)
//
// and the contact speed from Toro eq. 10.37:
//
//   S* = [p_R - p_L + rho_L u_L (S_L - u_L) - rho_R u_R (S_R - u_R)]
//        / [rho_L (S_L - u_L) - rho_R (S_R - u_R)]
//
// with the star states of Toro eq. 10.39.
inline Cons hllc_flux(const Prim& wL, const Prim& wR, double gamma) {
    const double rhoL = wL[0], uL = wL[1], pL = wL[2];
    const double rhoR = wR[0], uR = wR[1], pR = wR[2];

    const double aL = sound_speed(rhoL, pL, gamma);
    const double aR = sound_speed(rhoR, pR, gamma);

    // Pressure estimate in the star region (PVRS, Toro eq. 10.61).
    const double rho_bar = 0.5 * (rhoL + rhoR);
    const double a_bar = 0.5 * (aL + aR);
    const double p_pvrs = 0.5 * (pL + pR) - 0.5 * (uR - uL) * rho_bar * a_bar;
    const double p_star = (p_pvrs > 0.0) ? p_pvrs : 0.0;

    const double g2 = (gamma + 1.0) / (2.0 * gamma);
    const double qL = (p_star <= pL) ? 1.0 : std::sqrt(1.0 + g2 * (p_star / pL - 1.0));
    const double qR = (p_star <= pR) ? 1.0 : std::sqrt(1.0 + g2 * (p_star / pR - 1.0));

    const double SL = uL - aL * qL;
    const double SR = uR + aR * qR;

    const double dL = rhoL * (SL - uL);
    const double dR = rhoR * (SR - uR);
    const double Sstar = (pR - pL + uL * dL - uR * dR) / (dL - dR);

    const Cons QL = prim2cons(wL, gamma);
    const Cons QR = prim2cons(wR, gamma);

    if (SL >= 0.0) {
        return flux_from_prim(wL, gamma);
    }
    if (SR <= 0.0) {
        return flux_from_prim(wR, gamma);
    }

    // Star state, Toro eq. 10.39.
    auto star_state = [&](const Prim& w, const Cons& Q, double S) {
        const double rho = w[0], u = w[1], p = w[2];
        const double coef = rho * (S - u) / (S - Sstar);
        const double E_over_rho = Q[2] / rho;
        Cons Qs;
        Qs[0] = coef;
        Qs[1] = coef * Sstar;
        Qs[2] = coef * (E_over_rho + (Sstar - u) * (Sstar + p / (rho * (S - u))));
        return Qs;
    };

    if (Sstar >= 0.0) {
        const Cons QsL = star_state(wL, QL, SL);
        const Cons FL = flux_from_prim(wL, gamma);
        return Cons{FL[0] + SL * (QsL[0] - QL[0]), FL[1] + SL * (QsL[1] - QL[1]),
                    FL[2] + SL * (QsL[2] - QL[2])};
    } else {
        const Cons QsR = star_state(wR, QR, SR);
        const Cons FR = flux_from_prim(wR, gamma);
        return Cons{FR[0] + SR * (QsR[0] - QR[0]), FR[1] + SR * (QsR[1] - QR[1]),
                    FR[2] + SR * (QsR[2] - QR[2])};
    }
}

}  // namespace euler1d

#endif  // LSC_EULER1D_HPP
