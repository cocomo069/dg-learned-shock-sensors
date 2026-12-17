// fv1d.cpp -- CLI driver for the 1D finite-volume Euler reference solver.
//
// Part of the LearnedShockCapturing.jl independent C++ reference set.
// Shares no code with Trixi.jl.  STL only.
//
// Writes the final solution as CSV `x,rho,u,p` and a run-metadata JSON alongside it.
//
// SPDX-License-Identifier: MIT

#include "euler1d.hpp"
#include "fv_solver.hpp"
#include "problems.hpp"

#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

void usage(const char* prog) {
    std::cerr
        << "1D finite-volume Euler reference solver (MUSCL-Hancock / SSPRK3 / WENO5 + HLLC)\n"
           "\n"
           "usage:\n  "
        << prog
        << " --problem {sod|modified_sod|shu_osher|sedov1d|custom} [options]\n"
           "\n"
           "options:\n"
           "  --problem NAME     benchmark to run                     (default sod)\n"
           "  --cells N          number of finite-volume cells        (default 400)\n"
           "  --cfl C            CFL number                           (default 0.5)\n"
           "  --scheme S         muscl_hancock | muscl_ssprk3 | weno5 (default muscl_hancock)\n"
           "  --limiter L        minmod | vanleer                     (default minmod)\n"
           "  --t T              final time (overrides the problem default)\n"
           "  --gamma G          ratio of specific heats              (default 1.4)\n"
           "  --domain A B       override the domain\n"
           "  --bc B             transmissive | reflective | periodic (both sides)\n"
           "  --bc-left B        left boundary condition\n"
           "  --bc-right B       right boundary condition\n"
           "  --ic-sampling S    average | center                     (default average)\n"
           "  --ic-file FILE     CSV `x,rho,u,p` initial data (implies --problem custom)\n"
           "  --startup-steps N  run the first N steps at 0.2*CFL     (default 0)\n"
           "  --out FILE         solution CSV path        (default stdout)\n"
           "  --meta FILE        metadata JSON path       (default <out>.json, else stderr)\n"
           "  --quiet            suppress the stderr progress summary\n"
           "  --help             this message\n"
           "\n"
           "built-in problems (defaults; all overridable):\n"
           "  sod           [0,1],  x0=0.5, t=0.2,  (1,0,1) | (0.125,0,0.1), transmissive\n"
           "  modified_sod  [0,1],  x0=0.3, t=0.2,  (1,0.75,1) | (0.125,0,0.1), transmissive\n"
           "                (Toro Test 1; matches Trixi elixir_euler_modified_sod.jl)\n"
           "  shu_osher     [-5,5], x0=-4,  t=1.8,  left (27/7, 4sqrt(35)/9, 31/3),\n"
           "                right rho=1+0.2 sin(5x), u=0, p=1, transmissive\n"
           "                (Trixi's elixir uses t=2.0; pass --t 2.0 to match it)\n"
           "  sedov1d       [-2,2], t=12.5, PERIODIC, rho=1, u=0,\n"
           "                p = 6(g-1)E/(3 pi r0) for |x|<=r0 else 1e-5, r0=0.21875, E=1\n"
           "                (replicates Trixi elixir_euler_sedov_blast_wave.jl exactly)\n"
           "\n"
           "example:\n  "
        << prog << " --problem sod --cells 2000 --out sod_2000_muscl_hancock.csv\n";
}

[[noreturn]] void die(const std::string& msg) {
    std::cerr << "fv1d: " << msg << '\n';
    std::exit(2);
}

double to_double(const std::string& s, const char* name) {
    try {
        size_t pos = 0;
        const double v = std::stod(s, &pos);
        if (pos != s.size()) die(std::string("could not parse ") + name + " from \"" + s + "\"");
        return v;
    } catch (const std::exception&) {
        die(std::string("could not parse ") + name + " from \"" + s + "\"");
    }
}

long to_long(const std::string& s, const char* name) {
    try {
        size_t pos = 0;
        const long v = std::stol(s, &pos);
        if (pos != s.size()) die(std::string("could not parse ") + name + " from \"" + s + "\"");
        return v;
    } catch (const std::exception&) {
        die(std::string("could not parse ") + name + " from \"" + s + "\"");
    }
}

fv1d::BC parse_bc(const std::string& s) {
    if (s == "transmissive" || s == "outflow") return fv1d::BC::Transmissive;
    if (s == "reflective" || s == "wall") return fv1d::BC::Reflective;
    if (s == "periodic") return fv1d::BC::Periodic;
    die("unknown boundary condition \"" + s + "\" (transmissive|reflective|periodic)");
}

fv1d::Scheme parse_scheme(const std::string& s) {
    if (s == "muscl_hancock" || s == "hancock") return fv1d::Scheme::MusclHancock;
    if (s == "muscl_ssprk3" || s == "ssprk3") return fv1d::Scheme::MusclSSPRK3;
    if (s == "weno5" || s == "weno5_ssprk3" || s == "weno") return fv1d::Scheme::Weno5SSPRK3;
    die("unknown scheme \"" + s + "\" (muscl_hancock|muscl_ssprk3|weno5)");
}

problems::Kind parse_problem(const std::string& s) {
    if (s == "sod") return problems::Kind::Sod;
    if (s == "modified_sod") return problems::Kind::ModifiedSod;
    if (s == "shu_osher") return problems::Kind::ShuOsher;
    if (s == "sedov1d" || s == "sedov") return problems::Kind::Sedov1D;
    if (s == "custom") return problems::Kind::Custom;
    die("unknown problem \"" + s + "\" (sod|modified_sod|shu_osher|sedov1d|custom)");
}

/// Read a CSV of `x,rho,u,p` (optional header line).  Returns rows in file order.
std::vector<std::array<double, 4>> read_ic_csv(const std::string& path) {
    std::ifstream in(path);
    if (!in) die("cannot open --ic-file \"" + path + "\"");
    std::vector<std::array<double, 4>> rows;
    std::string line;
    long lineno = 0;
    while (std::getline(in, line)) {
        ++lineno;
        if (line.empty()) continue;
        // Skip a header or comment line.
        if (line[0] == '#' || std::isalpha(static_cast<unsigned char>(line[0]))) continue;
        for (char& ch : line) {
            if (ch == ',' || ch == ';' || ch == '\t') ch = ' ';
        }
        std::istringstream ss(line);
        std::array<double, 4> r{};
        if (!(ss >> r[0] >> r[1] >> r[2] >> r[3])) {
            die("malformed row " + std::to_string(lineno) + " in \"" + path +
                "\" (expected x,rho,u,p)");
        }
        rows.push_back(r);
    }
    if (rows.size() < 2) die("--ic-file \"" + path + "\" needs at least two rows");
    return rows;
}

std::string json_escape(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else {
            out += c;
        }
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::string problem_name = "sod";
    std::string out_path, meta_path, ic_file;
    bool quiet = false;
    bool have_t = false, have_domain = false, have_bc_l = false, have_bc_r = false;
    double t_override = 0.0, dom_a = 0.0, dom_b = 0.0;
    fv1d::BC bc_l = fv1d::BC::Transmissive, bc_r = fv1d::BC::Transmissive;
    problems::Sampling sampling = problems::Sampling::Average;

    fv1d::Config cfg;  // carries cells / cfl / scheme / limiter / gamma / startup_steps

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) die(std::string(what) + " needs an argument");
            return argv[++i];
        };
        if (a == "--help" || a == "-h") {
            usage(argv[0]);
            return 0;
        } else if (a == "--problem") {
            problem_name = next("--problem");
        } else if (a == "--cells") {
            cfg.cells = to_long(next("--cells"), "cells");
        } else if (a == "--cfl") {
            cfg.cfl = to_double(next("--cfl"), "cfl");
        } else if (a == "--scheme") {
            cfg.scheme = parse_scheme(next("--scheme"));
        } else if (a == "--limiter") {
            const std::string l = next("--limiter");
            if (l == "minmod") cfg.limiter = fv1d::Limiter::Minmod;
            else if (l == "vanleer" || l == "van_leer") cfg.limiter = fv1d::Limiter::VanLeer;
            else die("unknown limiter \"" + l + "\" (minmod|vanleer)");
        } else if (a == "--t") {
            t_override = to_double(next("--t"), "t");
            have_t = true;
        } else if (a == "--gamma") {
            cfg.gamma = to_double(next("--gamma"), "gamma");
        } else if (a == "--domain") {
            dom_a = to_double(next("--domain"), "domain xmin");
            dom_b = to_double(next("--domain"), "domain xmax");
            have_domain = true;
        } else if (a == "--bc") {
            bc_l = bc_r = parse_bc(next("--bc"));
            have_bc_l = have_bc_r = true;
        } else if (a == "--bc-left") {
            bc_l = parse_bc(next("--bc-left"));
            have_bc_l = true;
        } else if (a == "--bc-right") {
            bc_r = parse_bc(next("--bc-right"));
            have_bc_r = true;
        } else if (a == "--ic-sampling") {
            const std::string s = next("--ic-sampling");
            if (s == "average") sampling = problems::Sampling::Average;
            else if (s == "center" || s == "centre") sampling = problems::Sampling::Center;
            else die("unknown --ic-sampling \"" + s + "\" (average|center)");
        } else if (a == "--ic-file") {
            ic_file = next("--ic-file");
            problem_name = "custom";
        } else if (a == "--startup-steps") {
            cfg.startup_steps = to_long(next("--startup-steps"), "startup-steps");
        } else if (a == "--out") {
            out_path = next("--out");
        } else if (a == "--meta") {
            meta_path = next("--meta");
        } else if (a == "--quiet") {
            quiet = true;
        } else {
            die("unknown option \"" + a + "\" (try --help)");
        }
    }

    const problems::Kind kind = parse_problem(problem_name);
    if (kind == problems::Kind::Custom && ic_file.empty()) {
        die("--problem custom requires --ic-file FILE");
    }
    if (cfg.cells < 4) die("--cells must be >= 4");
    if (!(cfg.cfl > 0.0)) die("--cfl must be > 0");
    if (!(cfg.gamma > 1.0)) die("--gamma must be > 1");

    problems::Definition def = problems::make_definition(kind, cfg.gamma);
    std::vector<euler1d::Cons> q0;

    if (kind == problems::Kind::Custom) {
        const auto rows = read_ic_csv(ic_file);
        const long n = static_cast<long>(rows.size());
        // Treat the x column as cell centres of a uniform mesh.
        const double dx = (rows[1][0] - rows[0][0]);
        if (!(dx > 0.0)) die("--ic-file x column must be increasing and uniformly spaced");
        def.xmin = rows[0][0] - 0.5 * dx;
        def.xmax = rows[static_cast<size_t>(n - 1)][0] + 0.5 * dx;
        cfg.cells = n;
        q0.resize(static_cast<size_t>(n));
        for (long m = 0; m < n; ++m) {
            const auto& r = rows[static_cast<size_t>(m)];
            q0[static_cast<size_t>(m)] =
                euler1d::prim2cons(euler1d::Prim{r[1], r[2], r[3]}, cfg.gamma);
        }
        if (!have_t) die("--problem custom requires --t");
    }

    if (have_domain) {
        def.xmin = dom_a;
        def.xmax = dom_b;
    }
    if (have_t) def.t_end = t_override;
    if (have_bc_l) def.bc_left = bc_l;
    if (have_bc_r) def.bc_right = bc_r;

    if (!(def.xmax > def.xmin)) die("need xmax > xmin");
    if (!(def.t_end >= 0.0)) die("--t must be >= 0");

    cfg.xmin = def.xmin;
    cfg.xmax = def.xmax;
    cfg.t_end = def.t_end;
    cfg.bc_left = def.bc_left;
    cfg.bc_right = def.bc_right;

    if (kind != problems::Kind::Custom) {
        q0 = problems::initial_state(def, cfg.cells, cfg.xmin, cfg.xmax, sampling);
    }

    fv1d::Solver solver(cfg);
    solver.set_initial_cons(q0);

    fv1d::RunStats stats;
    try {
        stats = solver.run();
    } catch (const euler1d::PositivityError& e) {
        std::cerr << e.what() << '\n';
        return 4;
    } catch (const std::exception& e) {
        std::cerr << "fv1d: " << e.what() << '\n';
        return 5;
    }

    if (!quiet) {
        std::cerr << "fv1d: " << def.name << "  cells=" << cfg.cells
                  << "  scheme=" << fv1d::to_string(cfg.scheme) << "/"
                  << fv1d::to_string(cfg.limiter) << "  cfl=" << cfg.cfl
                  << "  t=" << stats.t_final << "  steps=" << stats.steps << "  wall="
                  << std::fixed << std::setprecision(3) << stats.wall_time_s << " s\n"
                  << std::defaultfloat;
    }

    // ---- solution CSV
    const std::vector<euler1d::Prim> w = solver.primitives();
    std::ofstream fout;
    std::ostream* os = &std::cout;
    if (!out_path.empty()) {
        fout.open(out_path);
        if (!fout) die("cannot open \"" + out_path + "\" for writing");
        os = &fout;
    }
    *os << "x,rho,u,p\n";
    os->setf(std::ios::scientific);
    os->precision(16);
    for (long m = 0; m < cfg.cells; ++m) {
        const auto& wi = w[static_cast<size_t>(m)];
        *os << solver.x_center(m) << ',' << wi[0] << ',' << wi[1] << ',' << wi[2] << '\n';
    }
    if (fout.is_open()) fout.close();

    // ---- run metadata JSON
    std::ostringstream js;
    js.setf(std::ios::fmtflags(0), std::ios::floatfield);
    js.precision(17);
    js << "{\n"
       << "  \"problem\": \"" << json_escape(def.name) << "\",\n"
       << "  \"cells\": " << cfg.cells << ",\n"
       << "  \"xmin\": " << cfg.xmin << ",\n"
       << "  \"xmax\": " << cfg.xmax << ",\n"
       << "  \"dx\": " << solver.dx() << ",\n"
       << "  \"gamma\": " << cfg.gamma << ",\n"
       << "  \"cfl\": " << cfg.cfl << ",\n"
       << "  \"scheme\": \"" << fv1d::to_string(cfg.scheme) << "\",\n"
       << "  \"limiter\": \"" << fv1d::to_string(cfg.limiter) << "\",\n"
       << "  \"riemann_solver\": \"hllc\",\n"
       << "  \"reconstruction_variables\": \""
       << (cfg.scheme == fv1d::Scheme::Weno5SSPRK3 ? "primitive_componentwise_weno5"
                                                   : "primitive_muscl")
       << "\",\n"
       << "  \"bc_left\": \"" << fv1d::to_string(cfg.bc_left) << "\",\n"
       << "  \"bc_right\": \"" << fv1d::to_string(cfg.bc_right) << "\",\n"
       << "  \"ic_sampling\": \""
       << (sampling == problems::Sampling::Average ? "cell_average" : "cell_center") << "\",\n"
       << "  \"t_end_requested\": " << cfg.t_end << ",\n"
       << "  \"t_final\": " << stats.t_final << ",\n"
       << "  \"steps\": " << stats.steps << ",\n"
       << "  \"startup_steps\": " << cfg.startup_steps << ",\n"
       << "  \"dt_min\": " << stats.dt_min << ",\n"
       << "  \"dt_max\": " << stats.dt_max << ",\n"
       << "  \"wall_time_s\": " << stats.wall_time_s << ",\n"
       << "  \"rho_min\": " << stats.rho_min << ",\n"
       << "  \"rho_max\": " << stats.rho_max << ",\n"
       << "  \"p_min\": " << stats.p_min << ",\n"
       << "  \"p_max\": " << stats.p_max << ",\n"
       << "  \"mass_initial\": " << stats.mass_initial << ",\n"
       << "  \"mass_final\": " << stats.mass_final << ",\n"
       << "  \"energy_initial\": " << stats.energy_initial << ",\n"
       << "  \"energy_final\": " << stats.energy_final << "\n"
       << "}\n";

    std::string meta_out = meta_path;
    if (meta_out.empty() && !out_path.empty()) {
        const size_t dot = out_path.find_last_of('.');
        meta_out = (dot == std::string::npos) ? out_path + ".json"
                                              : out_path.substr(0, dot) + ".json";
    }
    if (meta_out.empty()) {
        std::cerr << js.str();
    } else {
        std::ofstream mf(meta_out);
        if (!mf) die("cannot open \"" + meta_out + "\" for writing");
        mf << js.str();
    }

    return 0;
}
