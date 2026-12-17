// validate_sod.cpp -- acceptance test for the C++ 1D Euler reference set.
//
// Part of LearnedShockCapturing.jl.  Shares no code with Trixi.jl.  STL only.
//
// Two independent checks:
//
//   (A) EXACT RIEMANN SOLVER star states.  For each of Toro's five standard Riemann
//       tests the computed star pressure p* and star velocity u* (and the two star
//       densities) are asserted against the published values of
//
//         E. F. Toro, "Riemann Solvers and Numerical Methods for Fluid Dynamics",
//         3rd ed., Springer 2009 -- Table 4.3 (initial data: Table 4.1).
//
//       Tolerance is 1e-4 relative, with an absolute floor equal to half the last
//       printed digit of each tabulated value (the table rounds p* of Test 2 to
//       0.00189 and of Test 5 to 1691.64, so a pure 1e-4 relative test is finer than
//       the table itself for those two entries).
//
//   (B) FINITE-VOLUME SOLVER accuracy.  fv1d is run on Sod (Toro Test 1) at 2000 cells
//       with the default MUSCL-Hancock / minmod / HLLC scheme and the discrete L1 error
//       of the density against the exact solution is required to be < 1e-2.
//
// Exit code 0 iff every check passes; 1 otherwise.  Runs in well under a second, so it
// runs in under a second and is registered as a ctest case in CMakeLists.txt.
//
// SPDX-License-Identifier: MIT

#include "euler1d.hpp"
#include "exact_riemann.hpp"
#include "fv_solver.hpp"
#include "problems.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using exact_riemann::PrimState;
using exact_riemann::SolverOptions;
using exact_riemann::StarState;

constexpr double kGamma = 1.4;
constexpr double kRelTol = 1.0e-4;

int g_failures = 0;

// One tabulated quantity: the published value and the absolute floor implied by the
// number of digits Toro prints (half of the last printed decimal place).
struct Ref {
    double value;
    double abs_floor;
};

struct ToroTest {
    const char* name;
    PrimState left;
    PrimState right;
    Ref p_star;
    Ref u_star;
    Ref rho_star_L;
    Ref rho_star_R;
};

// -----------------------------------------------------------------------------
// Toro (2009), Table 4.1 (initial data) and Table 4.3 (star-region solution),
// gamma = 1.4.  abs_floor = 0.5 * 10^(-printed_decimals) for each tabulated number.
// -----------------------------------------------------------------------------
const ToroTest kTests[] = {
    // Test 1 -- Sod.
    {"Test 1 (Sod)",
     {1.0, 0.0, 1.0}, {0.125, 0.0, 0.1},
     {0.30313, 5e-6}, {0.92745, 5e-6}, {0.42632, 5e-6}, {0.26557, 5e-6}},
    // Test 2 -- the 123 problem (near vacuum, two strong rarefactions).
    {"Test 2 (123 problem)",
     {1.0, -2.0, 0.4}, {1.0, 2.0, 0.4},
     {0.00189, 5e-6}, {0.0, 5e-6}, {0.02185, 5e-6}, {0.02185, 5e-6}},
    // Test 3 -- left half of the Woodward-Colella blast (very strong left-going shock).
    {"Test 3 (left blast)",
     {1.0, 0.0, 1000.0}, {1.0, 0.0, 0.01},
     {460.894, 5e-4}, {19.5975, 5e-5}, {0.57506, 5e-6}, {5.99924, 5e-6}},
    // Test 4 -- right half of the blast.
    {"Test 4 (right blast)",
     {1.0, 0.0, 0.01}, {1.0, 0.0, 100.0},
     {46.0950, 5e-5}, {-6.19633, 5e-6}, {5.99242, 5e-6}, {0.57511, 5e-6}},
    // Test 5 -- collision of the two blast-wave star states (Test 3 + Test 4 states).
    {"Test 5 (collision)",
     {5.99924, 19.5975, 460.894}, {5.99242, -6.19633, 46.0950},
     {1691.64, 5e-3}, {8.68975, 5e-6}, {14.2823, 5e-5}, {31.0426, 5e-5}},
};

bool check(const char* test, const char* field, double got, const Ref& ref) {
    const double tol = std::fmax(kRelTol * std::fabs(ref.value), ref.abs_floor);
    const double err = std::fabs(got - ref.value);
    const bool ok = err <= tol;
    std::printf("    %-8s computed=% .6g  published=% .6g  |err|=%.2e  tol=%.2e  %s\n",
                field, got, ref.value, err, tol, ok ? "ok" : "FAIL");
    if (!ok) {
        ++g_failures;
        std::printf("      >>> %s %s exceeds tolerance\n", test, field);
    }
    return ok;
}

void check_exact_riemann() {
    std::printf("(A) Exact Riemann solver vs Toro (2009) Table 4.3 [rel tol %.0e]\n", kRelTol);
    SolverOptions opts;
    opts.gamma = kGamma;
    for (const ToroTest& t : kTests) {
        std::printf("  %s\n", t.name);
        StarState s;
        try {
            s = exact_riemann::solve_star(t.left, t.right, opts);
        } catch (const std::exception& e) {
            std::printf("    solve_star threw: %s  FAIL\n", e.what());
            ++g_failures;
            continue;
        }
        check(t.name, "p*", s.p_star, t.p_star);
        check(t.name, "u*", s.u_star, t.u_star);
        check(t.name, "rho*L", s.rho_star_L, t.rho_star_L);
        check(t.name, "rho*R", s.rho_star_R, t.rho_star_R);
    }
}

// L1 error of density for fv1d on Sod at `cells`, against the exact Riemann solution
// evaluated at each cell centre.  Returns the discrete L1 integral sum_m |e_m| dx.
double sod_density_l1(long cells, double& out_linf, long& out_steps) {
    problems::Definition def = problems::make_definition(problems::Kind::Sod, kGamma);

    fv1d::Config cfg;
    cfg.cells = cells;
    cfg.xmin = def.xmin;
    cfg.xmax = def.xmax;
    cfg.gamma = kGamma;
    cfg.cfl = 0.5;
    cfg.t_end = def.t_end;                 // 0.2
    cfg.scheme = fv1d::Scheme::MusclHancock;
    cfg.limiter = fv1d::Limiter::Minmod;
    cfg.bc_left = def.bc_left;
    cfg.bc_right = def.bc_right;

    std::vector<euler1d::Cons> q0 =
        problems::initial_state(def, cfg.cells, cfg.xmin, cfg.xmax, problems::Sampling::Average);

    fv1d::Solver solver(cfg);
    solver.set_initial_cons(q0);
    const fv1d::RunStats st = solver.run();
    out_steps = st.steps;

    const std::vector<euler1d::Prim> w = solver.primitives();

    // Exact solution.  Sod's diaphragm is at x0 = 0.5; sample the similarity solution
    // at (x - x0)/t for each cell centre.
    const PrimState L{def.left[0], def.left[1], def.left[2]};
    const PrimState R{def.right[0], def.right[1], def.right[2]};
    SolverOptions opts;
    opts.gamma = kGamma;
    const StarState star = exact_riemann::solve_star(L, R, opts);

    const double dx = solver.dx();
    double l1 = 0.0;
    double linf = 0.0;
    for (long m = 0; m < cells; ++m) {
        const double x = solver.x_center(m);
        const PrimState we = exact_riemann::sample(L, R, star, (x - def.x0) / st.t_final, opts);
        const double e = std::fabs(w[static_cast<size_t>(m)][0] - we.rho);
        l1 += e * dx;
        linf = std::fmax(linf, e);
    }
    out_linf = linf;
    return l1;
}

void check_fv_accuracy() {
    std::printf("\n(B) fv1d Sod accuracy (MUSCL-Hancock / minmod / HLLC)\n");
    const long cells = 2000;
    const double l1_tol = 1.0e-2;
    double linf = 0.0;
    long steps = 0;
    double l1 = 0.0;
    try {
        l1 = sod_density_l1(cells, linf, steps);
    } catch (const std::exception& e) {
        std::printf("    fv1d Sod run threw: %s  FAIL\n", e.what());
        ++g_failures;
        return;
    }
    const bool ok = l1 < l1_tol;
    std::printf("    cells=%ld  steps=%ld  L1(rho)=%.6e  Linf(rho)=%.6e  tol(L1)=%.1e  %s\n",
                cells, steps, l1, linf, l1_tol, ok ? "ok" : "FAIL");
    if (!ok) {
        ++g_failures;
        std::printf("      >>> L1 density error exceeds %.1e\n", l1_tol);
    }
}

}  // namespace

int main() {
    std::printf("=== validate_sod: C++ reference acceptance test ===\n\n");
    check_exact_riemann();
    check_fv_accuracy();
    std::printf("\n=== %s (%d failure%s) ===\n", g_failures == 0 ? "ALL PASSED" : "FAILED",
                g_failures, g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}
