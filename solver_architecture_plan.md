# Plan: Solver architecture for multiphysics topology optimization

## Goal

Replace the current `FEMSolver` classes with a design where

- a solver implements one type of PDE (operator) and can be instantiated
  several times with different names for its fields and properties (as in
  ElmerFEM, e.g. one Poisson solver used for heat conduction, Darcy flow and
  electrostatics),
- the topology optimization side does not know what a field means: it only
  sees named fields, named material properties and the solver contract
  (forward solve, adjoint, dL/dp),
- material interpolation (design -> properties) is evaluated once per
  iteration outside the solvers,
- objectives/constraints can combine self-adjoint, adjoint and explicit
  parts,
- different couplings (weak, strong, monolithic) work for forward and
  adjoint problems including the cross-coupling terms.

The FE driver of `fem_driver_plan.md` uses the same forward path.

## Current state

- `ProblemSolver` (`topoptlab/problem_solver.py`): abstract protocol with
  `assemble`, `solve`, `adjoint`, `sensitivity`, `input_keys`,
  `output_keys`, ...
- `FEMSolver` (`topoptlab/fem_solvers/fem_solver.py`): term hooks
  (`core_terms`, `source_terms`, `boundary_terms`, `constraint_terms`,
  `auxiliary_terms` and their `_dx` versions) and the pipeline assemble ->
  `assemble_system` -> `apply_constraints` -> `solve_discrete_system`.
- `LinearElasticity`, `HeatEquation` each own mesh, BC, element choice
  (Q1 hard-coded in `setup_discretization`), material parsing, material
  interpolation (`interpol_kw` keyed by fixed strings like
  `"Young's modulus"`), coupling, factorization cache and the solution
  (`self.u` mutated in place).
- `solver_loop`/`adjoint_loop` (`topoptlab/topology_opt/solver_routines.py`):
  weak/strong coupling work, monolithic is `NotImplementedError`
  (`topoptlab/block_assembly.py`).
- `driver.py` only uses the first solver (`_solver0`): `f`, `free`, `KE`,
  `edofMat` for objectives, adjoint seed only for `_solver0.fieldname`,
  sensitivity only from `_solver0`.

Problems:

1. coupling adjoint missing: the dL/dT term of thermal expansion is never
   fed into the heat adjoint (documented as "responsibility of the driver",
   but not done).
2. material interpolation computed in several places (`core_terms`,
   `source_terms`, both `_dx`, and again inside objectives via
   `matinterpol`/`KE`/`Kes`).
3. objective/constraint contract `(obj, rhs_adj, self_adj)` with
   `self_adj` in `{True, False, None}` cannot express mixed responses
   (self-adjoint part + adjoint part + explicit part) and is tied to
   elasticity (`u`, `KE`, `edofMat`, `Kes`, `matinterpol`).
4. hidden state between hooks (`self._fTe` set in `source_terms`, read in
   `source_terms_dx`), term keys are ad hoc strings, dead code at the end
   of `linear_elasticity.py` (`discretization_regular`, `ref_cell`,
   `log_*`).

## Decisions

- Solvers are operator classes (Poisson, linear elasticity, ...), not
  application classes. An instance maps the operator's internal roles to
  global names, e.g.
  `Poisson(field="p", props={"conductivity": "perm"}, bc=darcy_bc)`.
  `HeatEquation` etc. may stay as thin wrappers with default names.
- Solvers own their boundary conditions (different solvers handle the same
  BC differently). A formulation with weakly imposed BCs / surface integrals
  is its own solver class, sharing code via helper functions.
- Load cases are columns of one field (allows combining example BCs).
- Physics terms are general, but declare when they are linear in a property
  (scaling interpolation) so that the fast path (precomputed `Ke0`,
  assembly `p_e*Ke0`, sensitivity `lambda_e^T Ke0 u_e`) can be used.
- Solvers fill/update dicts (fields, properties, derived quantities) which
  are passed to objectives, constraints, export, ... via `**` unpacking.
  Solver-internal data stays private to the instance (or uses
  instance-specific names) to avoid name collisions between instances; only
  fields and properties are global names.
- Adjoint solves stay per response (no batching of all responses into one
  multi-column solve by default; this gets expensive for large meshes with
  iterative solvers). Batching may be an option later.
- The order of operations per iteration stays as now, except that material
  properties are evaluated in one explicit step before the forward solve.

## Architecture

Chain of named quantities per iteration:

    x -filters-> xPhys[k] -interpolation-> props[j] -solvers R_s(u, p)=0-> fields[s] -> responses

1. Property specs:
   `{"name": "E", "xphys": "xPhys", "func": simp, "func_dx": simp_dx,
   "kw": {...}}`. Evaluated once per iteration to `props` (per element
   arrays) and `dprops_dxPhys`. Multimaterial (`(nel, n_mat)`) and several
   xPhys (filter DAG plan) only touch this layer.
2. Terms returned by the solver hooks with explicit row/column field and
   property dependence, e.g.

       {"row": "u", "col": "u", "prop": "E", "scaling": True, "Ke0": KE0}
       {"row": "u", "col": "T", "prop": "E*alpha", "scaling": True, "Ke0": KeET}
       {"row": "u", "col": None, "prop": "rho", "scaling": True, "fe0": fe_grav}

   Non-scaling terms provide `dKe/dp` (or residual, tangent, dR/dp for
   nonlinear problems). From the terms the framework assembles blocks, the
   transposed blocks for the adjoint and the sensitivities
   dL/dp_e = lambda_row^T dK_e/dp u_col (minus lambda^T df_e/dp).
3. Coupling per solver group (weak, strong, monolithic). The adjoint
   right-hand side of a field gets the coupling contributions from the terms
   with that field as column, e.g. -K_uT^T lambda_u for lambda_T.
4. Response contract (replaces `(obj, rhs_adj, self_adj)`):

       {"value": L,
        "explicit": {"xPhys": dL_dxPhys, "props": {"E": dL_dE}},
        "seed":     {"u": dL_du},       # needs adjoint solve
        "adjoint":  {"u": lam_known}}   # known adjoint part, e.g. -u

   All parts optional. Per field: lambda_s = adjoint[s] + solve(seed[s])
   (adjoint is linear in its rhs). Total: explicit + sum_s lambda_s^T
   dR_s/dp -> interpolation `func_dx` -> filter back-propagation.
   Responses get the dicts via `**`; required arguments are checked once at
   setup via `inspect.signature`.
5. Sensitivity always runs column-wise over load cases:
   pairs (u[:, i], lambda[:, i]).

## Target architecture of `FEMSolver` (2026-12-06)

Problem: the current `FEMSolver` was extended one requirement at a time.
`setup_discretization` mixes mesh checks, geometry, per-field DOF layout
and assembly indices; `setup_bc` mixes constraints (Dirichlet), sources
(nodal loads) and boundary terms (Robin, summed into `self.f` and frozen);
`assemble` collects, scatters, adds Robin and splits Dirichlet in one go.
The old hook based class had the right structure (pipeline + semantic term
categories); it is brought back, combined with the operator dicts.

### Chunks set up once

| Chunk | Responsibility | Today in |
|---|---|---|
| mesh / geometry | elements, `l` or coordinates, boundary groups | `create_mesh` (outside) |
| field space (per field) | element type, order, field-local edofMat | `setup_discretization` |
| DOF layout (solver) | blocking of fields, offsets, `join`/`split` | `setup_discretization` |
| constraint structure | Dirichlet partition, later periodic/MPC maps | `setup_bc` |
| assembly structure | sparsity/indices, storage mode ("full"/"lower"); memory optimization plugs in here | `setup_discretization` |

### Pipeline per evaluation (as in the old class)

1. `collect_terms(state, parameters, s)`: evaluate terms (see below).
2. `assemble_system`: scatter element/nodal contributions with the
   assembly structure.
3. `apply_constraints`: Dirichlet split and lifting (incremental under
   ramping), later MPC/periodic.
4. `solve_discrete_system`: driver (linear, Newton, time stepping). Owns
   the load factor / time s and calls 1-3 inside its loop.
5. `derived_quantities`: reactions (`<field>_react`), fluxes, stresses.

`adjoint` and `sensitivity` reuse the same terms (transposed tangent,
d/dprops). Presets (`HeatEquation`, `LinearElasticity`) choose terms and
parse material properties; a preset that needs something special
overrides one stage (e.g. `apply_constraints` for periodic BCs).

### Terms

Data (operator dicts), one list per category (decided). Which categories
exist depends on the physics of the solver: the preset defines them, e.g.
`self.terms = {"core": [...], "source": [...], "boundary": [...],
"constraint": [...]}`. Categories of the old class:

- `core`: domain matrix operators (conduction, stiffness, mass, k(T));
- `source`: domain rhs (volumetric source, nodal loads);
- `boundary`: Neumann/Robin, nodal and over surfaces, linear and
  nonlinear (radiation); see heat_equation_plan.md section 1 "Problem:
  static BCs";
- `constraint`: Dirichlet, periodic, MPC (algebraic, not integrals);
- `auxiliary`: post-processing quantities.

Contract: a term returns residual and tangent contributions plus
d/dprops for (state, props, s). Fast paths:

- `"scaling"`: linear in one property, `p_e * Ke0` (exists);
- `"linear"`: tangent independent of the state, residual = tangent u -
  rhs;
- `"computed"` (name decided): subset of `{"design", "state", "load",
  "time"}`; the solver re-evaluates a term only when one of these changes
  and caches it otherwise. Empty set = computed once (linear Robin, nodal
  loads without ramping). Examples: SIMP conduction `{"design"}`, k(T)
  `{"design", "state"}`, ramped load `{"load"}`.
- `"dt_order"`: order of the time derivative the term multiplies (0
  stiffness/conduction, 1 capacity/damping, 2 mass). Needed by the time
  integrator, see below.

### Stationary, quasistatic, transient

Stage 4 (`solve_discrete_system`) is the only stage that differs; stages
1-3 are reused unchanged.

- **stationary:** one solve. Linear: one linear solve. Nonlinear: Newton,
  optionally with ramping s from 0 to 1 (the intermediate steps have no
  physical meaning).
- **quasistatic:** sequence of load steps s_k (pseudo time). Each step is a
  stationary (Newton) solve starting from the previous state. Unlike
  ramping, every step is a physical state: path-dependent material
  (plasticity, damage) needs history variables in `state`, updated after
  convergence of a step; responses may refer to all steps. Terms with
  `"load"` in `"computed"` are re-evaluated per step.
- **transient:** time integrator (theta method, BDF, generalized alpha).
  `collect_terms` returns the terms separated by `"dt_order"` (as Elmer
  keeps stiffness, damping and mass matrices apart); the integrator
  combines them, e.g. theta method for dt_order 0 and 1:
  (C/Δt + θK) T_{n+1} = (C/Δt - (1-θ)K) T_n + θ f_{n+1} + (1-θ) f_n.
  Terms with `"time"` in `"computed"` are re-evaluated per step,
  nonlinear terms per Newton iteration within a step.
- **adjoint:** stationary as now; quasistatic and transient need the
  adjoint backwards over the steps (states of all steps stored or
  recomputed via checkpointing). Large cost, decide when transient is
  implemented (heat_equation_plan.md block D).


### Refactor steps (each with the full test suite green)

- [x] chunk boundaries: accepted for now, to be checked as the refactor
      proceeds (in particular for transient/quasistatic).
- [x] split `setup_discretization` into field space, DOF layout and
      assembly structure (no behaviour change): dicts + functions in
      `topoptlab/fem_solvers/discretization.py` (`create_field_space`,
      `create_dof_layout`, `join_fields`/`split_fields`,
      `create_assembly_structure`, `assemble_global_matrix`;
      `element_size` removed again, the side lengths come from
      `mesh["l"]` of the uniform mesh).
- [x] split `setup_bc`: constraint structure (`create_constraints`,
      Dirichlet partition) vs. terms (`bc_terms`: nodal loads -> `source`
      "nodal_loads", Robin/springs -> `boundary` "robin" + "robin_ext",
      Dirichlet values -> `constraint` "dirichlet"); Robin no longer summed
      into `self.f` (`self.f` = nodal loads only).
- [x] `assemble` -> `collect_terms` / `assemble_system` /
      `apply_constraints`; `solve` -> `solve_discrete_system` +
      `derived_quantities` (reactions).
- [x] term lists per category (defined by the preset, `FEMSolver(terms=
      {category: [...]})` replaces `operators=`) and `"computed"` caching
      in `collect_terms(changed=...)`; `"kind"` ("element", "nodal",
      "dirichlet") and `"dt_order"` (terms with dt_order != 0 raise in the
      stationary pipeline). Defaults via `operators.canonicalize_term`.
      Tests: `tests/test_fem_solver.py` (`test_bc_terms`,
      `test_computed_caching`, `test_dt_order`, `test_pipeline_stages`).
- [ ] residual/tangent contract for terms; Newton in
      `solve_discrete_system` (heat_equation_plan.md block E).
- [ ] load factor / time s through the pipeline (ramping, transient).

Decided (2026-12-06):

- field space / DOF layout / assembly structure are dicts plus functions
  (like the mesh dict);
- caching flag is called `"computed"`;
- one list of terms per category, categories defined by the physics of the
  solver (preset).

## Phase 0: fixes in the current driver

- [x] load-case bug: `adj` was allocated once and `_solver0.sensitivity`
      was called inside the load-case loop with all columns of `adj`
      (stale columns from previous iterations / constraint loop, earlier
      columns counted several times).
- [x] remove dead code at the end of `fem_solvers/linear_elasticity.py`
      (file rewritten).

## Phase 1: properties out of the solvers

- [x] property spec + evaluation function (props and derivatives) in the
      driver (`topoptlab/topology_opt/properties.py`, called before
      `solver_loop`).
- [x] solvers read `props[...]` instead of calling `matinterpol`
      (HeatEquation, LinearElasticity).
- [x] test: heat plate with HeatEquation in the new driver identical to the
      old main (`tests/test_heat_equation.py::test_driver`).
- [x] MBB 2D/3D, two load cases, force inverter and heat expansion with
      LinearElasticity identical to the old solver
      (`tests/test_linear_elasticity.py::test_driver` against the old main).

## Phase 2: operator solvers with named instances

- [x] operators as dicts (`topoptlab/fem_solvers/operators.py`):
      conduction and source, role -> name mapping for fields and properties.
- [x] generic solver `FEMSolver`
      (`topoptlab/fem_solvers/fem_solver.py`, replaces the old hook based
      `FEMSolver`): assembly, BC, solve,
      adjoint, generic sensitivity (scaling fast path + general `dKe/dp`).
- [x] `HeatEquation` as preset of `FEMSolver` (stationary conduction
      + volumetric source).
- [x] `LinearElasticity` as preset (stiffness, uniform strain, body force,
      thermal expansion by uniform delta_T). Thermal expansion by a
      temperature field needs coupling operators (phase 4).
- [ ] transient (capacity operator + time stepping) and convection for
      `HeatEquation`.
- [ ] boundary operators (heat flux, Robin) need boundary element
      matrices.
- [ ] discretization via fields of the edofMat/generated elements plans
      instead of hard-coded Q1 in `setup_discretization`.
- [x] test: conduction operator as second instance (Darcy p/perm)
      (`tests/test_heat_equation.py::test_instances`).
- [x] old `FEMSolver` removed, generic solver renamed to `FEMSolver`.
- [x] several fields in one `FEMSolver` (monolithic within the solver,
      e. g. velocity/pressure of a fluid solver): `fields=[{"name",
      "ncomp", "order"}]`, global and element DOFs blocked by field,
      operators assembled into the (row, col) block, per field BCs
      (`bc={field: callable}`), `split`/`join` between global vector and
      fields, `mass_operator` (also off-diagonal). Tests:
      `tests/test_fem_solver.py` (two temperature model).
- [x] solvers take the mesh dict of `create_mesh` (`mesh=`) instead of
      nelx/nely/nelz/l/regular_mesh/element_type. Mesh dict has "type"
      ("uniform" or "unstructured"), "regular" derived from the type
      (`REGULAR_MESH_TYPES` in `topology_opt/mesh.py`) and "element_type".
      `setup_discretization` dispatches on the type.
- [ ] further regular mesh types (graded, structured triangles/tets,
      periodic) and unstructured meshes (operators then need element
      coordinates instead of `l`).
- [ ] higher order fields (Taylor-Hood Q2/Q1 for Stokes/Brinkman) need the
      edofMat/generated elements plans; Q1/Q1 needs stabilization.
- [ ] driver/objectives only see the main field (`fieldname`, first
      field); multi-field responses come with the response contract
      (phase 3).
- [ ] saddle point systems (Stokes) are indefinite: "lower" assembly with
      cholmod and CG do not apply, needs LU/MINRES or block
      preconditioners.

## Phase 3: new response contract

- [ ] response contract (value, explicit, seed, adjoint) in driver.
- [ ] port objectives/constraints in `topoptlab/objectives.py` (compliance,
      compliance_squarederror, vol_frac, var_maximization,
      var_squarederror, inverse_homogenization_flux_control, stress_pnorm,
      am_angle, support, two point correlation variants,
      gray_indicator_constraint).
- [ ] test: mixed response (compliance + displacement target + volume
      penalty) against finite differences.

## Phase 4: coupling adjoint

- [ ] cross-coupling terms in the adjoint rhs for weak and strong coupling.
- [ ] monolithic block assembly/solve (`block_assembly.py`).
- [ ] test: thermoelastic (heat expansion) gradients against finite
      differences for weak, strong and monolithic coupling.

## Later: memory of assembly and element matrices

Measured 2026-12-06, 3D MBB, 40x20x20 hex (16k elements, 54k dofs,
24 dofs per element), linear elasticity:

| | full / scipy | lower / cholmod |
|---|---|---|
| `Kes` (kept in `_terms["Kes"]`) | 70 MB | 70 MB |
| `iK`+`jK` (int32, kept permanently) | 70 MB | 37 MB |
| global K (CSC) | 47 MB | - |
| K_ff | 45 MB | ~30 MB (cvxopt) |
| peak in `assemble` | 293 MB | 263 MB |
| cholmod factorization | - | +548 MB |

- Peak: `Kes` + temporary `contr` of the same size
  (`Kes[:, rows, cols] += contr`) + `coo -> tocsc` temporaries (sorting,
  summing duplicates, ~105 MB) + K + slices `K[free][:, free]`.
- Direct solvers: the factorization dominates (~8x `Kes`). The savings
  below matter mostly for iterative solvers (CG + AMG/GMG) in large 3D.
- Objectives need `Kes` (or dKes) after the solve for non-scaling
  elements (anisotropic, rotated, nonlinear); today they rebuild
  `p_e * KE` themselves (scaling only).

Tested prototype (removed again, to be done later):

- [ ] assembly via precomputed pattern: CSC structure of K_ff/K_fd plus an
      int32 map element entry -> position in `data`, computed once
      (`np.unique` of the keys); per assembly
      `data += np.bincount(map, weights=Kes[mask])`. Replaces `iK`/`jK`
      (70 -> 52 MB), no global K, no sorting per iteration.
- [ ] chunked over elements (callback `element_matrices(e0, e1)`): peak
      293 -> 160 MB (chunks of 7k elements) / ~80 MB (chunks of 2000),
      assembly 0.12 s -> 0.07-0.08 s, setup 0.7 s once. Chunking stays
      vectorized, so it is not slower.
- [ ] option `keep_element_matrices` (default False) plus
      `element_matrices(parameters, e0, e1)` to recompute `Kes` on demand
      for objectives (cheap on the scaling path, a second assembly on the
      general path).
- [ ] ✋ `_dterms` (general path) are `Kes`-sized per property: keep them or
      recompute chunkwise in `sensitivity`.
- [ ] objectives use `Kes`/dKes chunkwise (fits the response contract).
- Pitfalls found: scipy turns int32 `indices` into int64 if `indptr` is
  int64 (use one index dtype); K_ff can share `indices`/`indptr` with the
  pattern, then nothing may change its sparsity in place.

## Open questions

- Where do property specs live: argument of `main`, or declared per solver
  instance?
- Interface of solvers with weakly imposed BCs / surface-integral
  formulations.
- Naming convention for derived quantities (stress, flux) so that export and
  responses find them.
- Relation to `topology_optimization.py` (old main): ported or kept as
  reference until the driver covers all examples?
