# Third-party notices

## Trixi.jl

Several files in this repository are adapted from, or follow closely, the code and examples of
Trixi.jl (https://github.com/trixi-framework/Trixi.jl), which is distributed under the MIT
license reproduced below. The adapted material was read from the Trixi.jl source tree at version
0.17.4-DEV (upstream commit 37ff4ac56f0ef15cf85d3373168dc4be4b2b71bd).

| Files here | Derived from in Trixi.jl |
|---|---|
| `elixirs/sod.jl` | `examples/tree_1d_dgsem/elixir_euler_modified_sod.jl` |
| `elixirs/shu_osher.jl` | `examples/tree_1d_dgsem/elixir_euler_shu_osher.jl` |
| `elixirs/sedov_1d.jl` | `examples/tree_1d_dgsem/elixir_euler_sedov_blast_wave.jl` |
| `elixirs/sedov_2d.jl` | `examples/tree_2d_dgsem/elixir_euler_sedov_blast_wave.jl` and `..._sc_subcell.jl` |
| `elixirs/isentropic_vortex.jl` | `examples/tree_2d_dgsem/elixir_euler_vortex.jl` |
| `elixirs/riemann2d_cfg3.jl` | `examples/tree_2d_dgsem/elixir_euler_riemannproblem_quadrants_amr.jl` (structure, boundary treatment and the node nudging in `compute_coefficients!`; the configuration 3 states are new) |
| `elixirs/kelvin_helmholtz.jl` | `examples/tree_2d_dgsem/elixir_euler_kelvin_helmholtz_instability.jl` |
| `elixirs/double_mach.jl` | `examples/p4est_2d_dgsem/elixir_euler_double_mach_amr.jl` |
| `elixirs/forward_step.jl` | `examples/p4est_2d_dgsem/elixir_euler_forward_step_amr.jl` |
| `elixirs/common.jl` | solver, callback and positivity-limiter setup follows the same stock examples |
| `src/viscosity.jl` | structural copy of the `laplace_diffusion*` and `laplace_diffusion_entropy_variables*` equation files and of the parabolic solver loops in `src/solvers/dgsem_tree/dg_{1,2}d_parabolic.jl` |
| `src/indicators.jl`, `src/features.jl`, `data/labelling.jl` | replicate the modal-energy and smoothing logic of `IndicatorHennemannGassner` (`src/solvers/dgsem_tree/indicators_{1,2}d.jl`) so that the learned indicators share its post-processing |
| `reference/cpp/problems.hpp` | initial data replicated from the Sedov and Shu-Osher examples above |

Each elixir carries a header comment naming its source example and listing every deviation from
it. The benchmark setups themselves come from the literature (Sod; Shu and Osher; Sedov, after
Flash example 35.1.4; Woodward and Colella for the double Mach reflection and the forward step;
Schulz-Rinne, and Kurganov and Tadmor, for the 2D Riemann problem).

The Abaqus meshes used by `double_mach.jl` and `forward_step.jl` are downloaded at run time from the GitHub
gists that the stock Trixi examples reference (the URLs are in those two files). They are not
included here.

### Trixi.jl license

MIT License

Copyright (c) 2020-present The Trixi.jl Authors (see AUTHORS.md in the Trixi.jl repository)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
