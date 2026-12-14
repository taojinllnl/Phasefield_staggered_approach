## Phasefield staggered approach
The staggered approach based on the alternate minimization for phase-field fracture simulations.

### Purpose
This repository is created mainly as a baseline for comparing its convergence behavior with various phase-field monolithic solvers, such as the limited-memory BFGS (L-BFGS) and the L-BFGS-B schemes. The staggered approach has the following features:

1. At each load (pseudo-time) step, the displacement sub-problem (nonlinear) and the phase-field sub-problem are solved alternatively.
2. Several options of convergence criteria are provided, including the single-pass criteria (not practical), the energy-based criteria, and the residual-based criteria.
3. The damage irreversibility is enforced using the history variable (maximum positive strain energy) approach, optionally together with bounds on the phase field.
4. Various phase-field models, including the AT-1 and AT-2 models for brittle fracture (Griffith), as well as several cohesive phase-field models for quasi-brittle fracture, are provided.
5. The techniques of the over-relaxation and the Anderson acceleration are provided to speed up the convergence of the staggered iterations.

The u and d Newton loops are capped at a maximum number of iterations and accepted unconverged when the cap is hit (inexact sub-solves); the outer staggered loop takes care of convergence.

### Recent Updates
1. Solver improvements ported from the hydrogen-assisted staggered solver (Dec. 2026), see "Use of AI" below. The input format changed: all input, including the material data and the time intervals, is now in `parameters.prm` (the `materialDataFile` and `timeDataFile` files are gone), and the code moved from `SourceCode/main.cc` into `main.cc` and `source/`.
2. Add the techniques of the over-relaxation and the Anderson acceleration are provided to speed up the convergence of the staggered iterations. To recover the naive staggered approach, simply set ```Over-relaxation omega = 1.0``` and ```Anderson acceleration depth = 0``` in the ```parameters.prm``` file (Apr. 29th, 2026).
3. Add the option of AT-1 cohesive model (Apr. 10th, 2026).
4. Add the adaptive mesh refinement option, remove some unused items in the parameters.prm file (Feb. 14th, 2026).
5. Add the plane-stress option to the code and input files (Feb. 15th, 2026).
6. Add the option of AT-2 (default), AT-1, and phase-field cohesive zone model (PFCZM). In the parameters.prm file, use the flag "Phase-field model" to choose the phase-field model (Feb. 24th, 2026).

### Use of AI
- Role of the author: the human author wrote the first draft of this solver, including the structure of the staggered scheme, the linear and nonlinear solvers for each sub-problem, the phase-field models (AT-1, AT-2, AT-1 cohesive, PFCZM), quadrature-level updates, the element formulation (stiffness and residual), the implementation of Anderson acceleration, over-relaxation and their switch logic, the convergence criteria, the adaptive mesh refinement, and the example problems.
- Role of Claude Code: the improvements that Claude Code made to the author's hydrogen-assisted staggered solver were ported to this purely mechanical solver (the parts on the hydrogen diffusion left out): robustness of the nonlinear solvers (bound constraints, line search, modified Newton), direct solvers with reused orderings, all input in one parameter file, removing repeated data definitions, splitting the code into several files, code format, unit tests and regression tests, checkpoint/restart, and the log and ParaView output.
- Changes that alter results compared with the first draft: the new defaults of the phase-field bounds (lower bound zero, upper bound one), the residual stiffness k = 1e-9 (older inputs used 0; the upper bound one needs k > 0), the convexified phase-field tangent, the acceleration safeguard (suspend the acceleration after a capped sub-solve), the rejection of Anderson steps that point against the plain staggered increment, the line search of the u-Newton, and the 3D spectral split for plane stress (eps_zz from sigma_zz = 0). To get close to the old behavior, set in the parameter file: `Lower bound = none`, `Upper bound = none` and `Tangent = exact` (Phase-field subproblem), `Line search = false` (Displacement subproblem), `Suspend acceleration after capped sub-solve = false` and `Reject reversing Anderson step = false` (Staggered scheme), `Plane stress split = in-plane` (Problem), and `Residual stiffness = 0` in each material region.

### Features
- Phase-field models: AT1, AT2, AT1-Cohesive and the phase-field regularized cohesive zone model (PFCZM, linear, exponential or Cornelissen softening through the rational degradation function).
- Spectral split of the strain energy; in 2D plane strain or plane stress (in-plane split, or the 3D split with eps_zz from sigma_zz = 0).
- Irreversibility either through the history field of the crack driving force (optionally with the bound d >= 0), or through the bound d >= d_n (previous converged step) with the current driving force; optional upper bound d <= 1. The bounds are enforced by an active-set projected Newton method.
- Convergence criteria of the staggered loop: residual-based, energy-based, single pass.
- Several material regions (by mesh material id), each with its own data.
- Dirichlet loading by the scenario (see below), plus surface normal traction and body force from the input file.
- Mesh refinement: pre-refinement along a known crack path, or adaptive refinement in the crack zone with solution transfer.
- Direct solvers from SuiteSparse (CHOLMOD Cholesky with LU fallback), or CG.
- Checkpoint/restart, ParaView output with a `.pvd` time series, a detailed log with the staggered iteration history.

### Requirements
- [deal.II](https://www.dealii.org/) with threads (TBB) and UMFPACK; MPI, PETSc and Trilinos are not used.
- SuiteSparse headers and libraries (CHOLMOD, UMFPACK), e.g. the package `libsuitesparse-dev`; CMake finds them in the system paths, otherwise pass `-DSUITESPARSE_INCLUDE_DIR`, `-DCHOLMOD_LIBRARY` and `-DUMFPACK_LIBRARY`.
- CMake >= 3.5 and a C++17 compiler.
- Python 3 for the regression tests (and matplotlib for the plot scripts of the examples).

### How to compile
Out-of-source, in a folder `build/` of the repository (in-source builds are stopped by `CMakeLists.txt`). If deal.II is installed in, for instance, `~/dealii-dev/bin/`:
```sh
cmake -S . -B build -DDEAL_II_DIR=~/dealii-dev/bin
cd build
make            # builds build/main and build/run_unit_tests
make release    # or: make debug (switches the build type and rebuilds)
```

### How to run
Run from the folder that holds the input file; all inputs are read relative to the current directory and all outputs are written there:
```sh
cd examples/simple_shear_test/adaptive_refine
../../build/main                   # reads parameters.prm
../../build/main other_input.prm   # or a given input file
```
The dimension is the entry `Problem/Dimension` of the input file (2 or 3); it is no longer a command line argument.

#### Examples
| Folder | Scenario | Description |
|---|---|---|
| `examples/1D_bar_test/<model>` | 1 | Bar 200 x 1 under uniaxial tension (displacement of the right end); AT-1, AT-1-cohesive, AT-2 and PFCZM with linear, exponential and Cornelissen softening. |
| `examples/simple_tension_test` | 2 | Unit square plate (mesh `square_tension_structured.msh`), tension by the displacement of the top edge. |
| `examples/simple_shear_test/<refinement>` | 3 | Unit square plate (mesh `square_shear_structured.msh`), shear by the horizontal displacement of the top edge; `adaptive_refine` (refinement in the crack zone during the run) and `pre_refine` (refinement of the region x > 0.475, y < 0.525 before the run). |
| `examples/L_shape_bending_2D_test/<refinement>` | 4 | L-shaped panel (mesh `L-Shape.msh`), displacement at the point (470, 250); `pre_refine` (refinement of the region 242 < y < 312.5, x < 258 before the run) and `adaptive_refine` (refinement at the corner before the run, then in the crack zone during the run). |

The folders also hold `plot_energy.py` and/or `plot_reaction_force.py`, which plot `Energy.hist` and `Reaction_force.hist` after a run.

### Input file
All input is in one deal.II parameter file (`.prm`). The example files list every entry with a comment and are the full reference; a line `include <file>` reads further entries (e.g. the material regions) from another file. Overview of the subsections:

- **Problem**: dimension, scenario number, plane stress/strain and the plane stress split, the boundary id for the reaction force, the body force (dead load) and a surface normal traction t = value * n on one boundary id (positive = tension, dead load; ramp `linear` (value * t / t_end) or `constant`). A traction boundary that carries a Dirichlet condition on every loaded DoF stops the run.
- **Model**: phase-field model and the list of material region ids.
- **Time**: `Time intervals = end, dt, load rate; end, dt, load rate; ...`. The load rate is the rate of the scenario's prescribed displacement.
- **Finite element system**: polynomial degree and quadrature order.
- **Mesh refinement**: `pre-refine` (global plus local refinements along the crack path of the scenario) or `adaptive-refine` (cells with d above a threshold are refined until h/l is below a limit).
- **Staggered scheme**: maximum iterations per step, convergence criterion (`Residual`, `Energy`, `SinglePass`), residual and increment tolerances of u and d, over-relaxation omega, Anderson depth and the switching between over-relaxation and Anderson acceleration.
- **Displacement subproblem** and **Phase-field subproblem**: Newton iteration cap and tolerance, line search; for d also the lower bound (`none`, `zero`, `previous step`), the upper bound and the tangent (`exact` or `convexified`, the default).
- **Linear solver**: `Direct` or `CG`.
- **Output**: log file name, iteration history in the log, VTU output interval and directory.
- **Checkpoint**: checkpoint interval, number of files kept, directory, and the file to restart from.
- **Material region \<id\>**: one subsection per id in `Model/Material region ids` with the Lamé constants, length scale, gc and ft, the degradation function coefficients (p, a2, a3) and optional entries (viscosity, residual stiffness). All values in consistent units.

### Output
- `Energy.hist`: time, strain energy, crack energy, total energy.
- `Reaction_force.hist`: time and the reaction force components on the boundary `Problem/Reaction force boundary id`.
- The log file (`Output/Log file name`): input echo, the iteration table of every time step (residuals and increments, Anderson/over-relaxation steps), energies per step, a summary and the timer table.
- ParaView files in the VTU output directory (default `vtu`): `Solution-<dim>d-<step>.vtu` every `VTU output interval` steps plus the initial and the last step, `Solution-<dim>d.pvd` (open this one; it lists all files with their time) and `original_mesh.vtu`. Fields: displacement, phase_field, cauchy_stress (3 x 3 also in 2D, cell-wise projection), material_id.

#### Checkpoint and restart
With `Checkpoint/Checkpoint interval = n > 0`, `checkpoint-<step>.bin` is written into the checkpoint directory (default `restart`) every n steps and after the last step. To continue a run, set `Restart from = restart/checkpoint-<step>.bin`; mesh, finite element, quadrature, model and materials must match the checkpoint, while the time intervals after the checkpoint and the solver and output settings may change. The log is appended to, the `.hist` and `.pvd` files are rewritten complete. Only pre-refined meshes are supported.

### Setting up a new problem
Geometry and Dirichlet boundary conditions are code, selected by `Problem/Scenario number`; all other data come from the input file. A new scenario needs a branch in these functions of `source/solver_setup.cc`:

| Function | Content |
|---|---|
| `make_grid()` | create or read the mesh (`make_grid_case_<n>()`), set boundary and material ids, pre-refine along the expected crack path |
| `make_constraints_u()` | displacement boundary conditions; the prescribed increment is `load rate * dt` |
| `make_constraints_d()` | phase-field boundary conditions, if any |

Surface tractions and body forces need no code; set them in the `Problem` subsection on the boundary ids of the mesh.

### Testing
In the build folder:
```sh
make && ctest -j7                      # all tests, about 25 s
REGRESSION_EXACT=1 ctest -j7           # require bitwise identical results
ctest -R unit                          # unit tests only, < 1 s
```
- **Unit tests** (`unit_tests/unit_tests.cc`): finite-difference checks of the spectral projectors, the stress and tangent of the material model (3D, plane strain, both plane stress splits) and the derivatives of the degradation and crack geometric functions.
- **Regression cases** (`regression/<case>/`): short runs compared with stored references (`.hist` within 1e-5 of the column maximum and the iteration counts within 2% by default; bitwise with `REGRESSION_EXACT=1`):
  - `bar_exponential_onset`: 1D bar, exponential softening, up to the onset of localization;
  - `bar_restart`: the same through a checkpoint and restart;
  - `tension_coarse`: tension test on a coarse mesh through the final break;
  - `bar_surface_traction`: transverse traction on the 1D bar; analytic check of the reaction force (statics) and of the external work (Clapeyron).
  - `tension_previous_step`: `tension_coarse` with the lower bound d >= d_n (`previous step`);
  - `bar_at1_previous_step`: AT1 bar with the bound d >= d_n through the break; analytic check that the elastic threshold follows from the bound (no damage below psi_c = 3 gc / (16 l)), that the crack energy of the broken bar is gc within 5% and that it never decreases.

`regression/run_test.py <case>` runs a single case (binary `build/main`, or `--binary <path>`); `regression/run_test.py <case> --update` stores new references after an intended change of results. The runs are kept in `regression_runs/<case>/`.

### Code layout
- `main.cc`: reads the dimension from the input file and runs the solver.
- `source/`
  - `PhaseFieldSplitSolve.h`: the solver class; its members are in `solver_setup.cc` (mesh, DoFs, constraints, scenarios), `solver_assembly.cc` (assembly, energies, loads), `solver_solve.cc` (the u and d solves and line searches), `solver_acceleration.cc` (Anderson acceleration, over-relaxation), `solver_output.cc` (VTU, history, checkpoint, log) and `solver_run.cc` (time loop and staggered iteration);
  - `Parameters.h/.cc`: input file entries;
  - `MaterialModel.h`, `ConstitutiveFunctions.h`, `SpectrumDecomposition.h/.cc`: the constitutive model;
  - `PointHistory.h`, `Postprocessing.h`, `DirectSolver.h/.cc`, `Time.h`, `Selections.h`, `Utilities.h`.
- `examples/`, `regression/`, `unit_tests/`: see above.

### How to cite this work:
Jin T, Li Z, Chen K. A novel phase-field monolithic scheme for brittle crack propagation based on the limited-memory BFGS method with adaptive mesh refinement. Int J Numer Methods Eng. 2024;e7572. doi: 10.1002/nme.7572
```
@Article{2024:jin.li.ea:novel,
  author  = {Jin, Tao and Li, Zhao and Chen, Kuiying},
  title   = {A novel phase-field monolithic scheme for brittle crack propagation based on the limited-memory BFGS method with adaptive mesh refinement},
  journal = {International Journal for Numerical Methods in Engineering},
  year    = 2024,
  volume  = 125,
  number  = 22,
  pages   = {e7572},
  month   = nov,
  issn    = {1097-0207},
  url     = {https://onlinelibrary.wiley.com/doi/10.1002/nme.7572},
  doi     = {10.1002/nme.7572},
  publisher = {Wiley}
}
```
