# HeatEquation as complete reference solver

Working document. Goal: build `HeatEquation`
(`topoptlab/fem_solvers/heat_equation.py`) into a "complete" solver, so we
can see what every solver built on `FEMSolver` has to handle. Context and
earlier decisions: `solver_architecture_plan.md`.

Rule as before: we go through the points together, and nothing is started
without a decision.

## To-do

In the order proposed below. Details, open decisions and tests are in the
numbered sections. Open decisions come before implementation; ✋ = decide
with the user first.

### A. Boundary conditions (section 1)

- [ ] ✋ How a boundary is described (node/edge sets in the mesh dict vs.
      bc callable; BC dict migration).
- [ ] ✋ Boundary operators: own `"type"` in the operator dict?
- [ ] ✋ BC values as design variables later (e.g. controllable heat flux,
      h of Robin, prescribed temperature). Therefore BC values are named
      quantities like material properties (`props`/`props_dx`), not fixed
      numbers. Open:
  - properties per boundary entity (node/face) instead of per element;
  - several groups of design variables (element density + boundary
    values), with their own bounds/filters; see the filter DAG plan;
  - Dirichlet values as design: dL/du_d = ∂obj/∂u_d + λ_fᵀ K_fd needs
    the Dirichlet split (K_fd).
- [ ] Boundary element routines (edge 2D, face 3D): ∫ N N dΓ, ∫ N dΓ.
- [x] Non-zero Dirichlet by lifting in `FEMSolver.assemble`/`solve`;
      adjoint stays homogeneous. `split_dirichlet` (blocks ff/fd/df/dd,
      also for "lower" storage) and `convert_matrix` in
      `fem_solvers/bc_routines.py`; `assemble` returns `{"K": K_ff,
      "K_fd", "f"}`. `apply_bc` kept for the examples/old main for now.
      Tests: `tests/test_bc_routines.py`.
- [x] Reactions r_d = K_df u_f + K_dd u_d - f_d as solver output:
      `FEMSolver(calculate_reactions=...)` (default False, `HeatEquation`
      default True), returned as `"<fieldname>_react"` (`T_react`), zero at
      free dofs. Tests: heat balance, dense residual.
- [x] Nodal Robin `{"robin": {"dofs", "h", "u_ext"}}` (K[i,i] += h_i,
      f[i] += h_i u_ext,i; `u_ext` optional, per load case possible):
      `nodal_robin` in `fem_solvers/bc_routines.py`. Legacy `springs` =
      Robin with u_ext = 0. `FEMSolver` accepts BC callables returning a
      dict (keys "u", "f", "fixed", "free", "robin", "springs") or the old
      tuple. Not yet design-dependent (h, u_ext constant).
      `canonicalize_bc` brings tuple/dict into canonical form once in
      `setup_bc`; all later routines rely on it.
- [ ] Target architecture of `FEMSolver` (pipeline, chunks, term
      categories, `"computed"`): see `solver_architecture_plan.md`. BCs
      are reworked along it.
- [ ] ✋ **Problem: BCs are static.** `setup_bc` evaluates the BCs once at
      construction and freezes them (see section 1, "Problem: static
      BCs"). No ramping, no time-dependent, solution-dependent or
      design-dependent BC values, no change of the Dirichlet set. Needs a
      decision before Neumann/Robin operators and before E.
- [ ] Memory of the assembly: see `solver_architecture_plan.md`,
      "Memory of assembly and element matrices" (later).
- [ ] Neumann operator (prescribed flux q_n).
- [ ] Robin operator (h, T_ext): matrix plus rhs; property for h.
- [ ] `HeatEquation` arguments/`material_kw` keys for flux, heat transfer
      coefficient, external temperature (Elmer names).
- [ ] Tests: Robin plate analytical; FD gradient with Robin and non-zero
      Dirichlet.

### B. Periodic BCs and homogenization (section 2, "Homogenization")

- [ ] ✋ Periodic DOF map: relabel the edofMat (regular only) vs.
      master/slave map (gmsh too).
- [ ] Periodic map in the mesh dict; remap once in
      `setup_discretization`; ndof from the edofMat.
- [ ] Fixing one node (`singlenode`) via the existing bc.
- [ ] Element routine for the unit temperature gradient load (counterpart
      of `lf_strain_aniso_2d`, 2D/3D, anisotropic k).
- [ ] `gradient_operator`, scaled by the same property as
      `conduction_operator`.
- [ ] ✋ Where u0 comes from (solver method vs. rhs operator).
- [ ] u0 for the uniform grid (single-element solve) and irregular meshes
      (u0_e = ε·x_e).
- [ ] ✋ `dKe_bilinear(v_e, w_e)` as a solver method vs. handing out
      element derivatives.
- [ ] Implement `dKe_bilinear` (scaling path and general path).
- [ ] Optional: solve only the masked rhs columns.
- [ ] Tests: laminate conductivity/stiffness against analytical bounds;
      FD gradient of `inverse_homogenization_flux_control` through the new
      driver.
- [ ] ✋ Fix the thermal u0 in the old main as well?

### C. Response contract (plan phase 3)

Needed by B (explicit response), D (time objectives) and the compliance
bug.

- [ ] ✋ Before or after transient?
- [ ] Explicit source derivative hook in `FEMSolver` (dfᵀu for compliance
      with design-dependent load).
- [ ] Contract (value, explicit, seed, adjoint) in the driver; port the
      objectives to `props`/`props_dx`.
- [ ] Test: compliance with `strain_uniform` against FD (currently up to
      70% wrong).

### D. Transient (section 3)

- [ ] ✋ Time loop in the solver or the driver (`solver_loop(ntimesteps)`).
- [ ] ✋ Store all states vs. checkpointing.
- [ ] Capacity operator: `mass_operator` with the dependent property
      `rho_cp` (`"depends"` on rho and c_p).
- [ ] Theta scheme (implicit Euler/Crank-Nicolson), one factorization per
      constant dt.
- [ ] Initial condition T_0.
- [ ] Backward-in-time adjoint and sensitivities summed over the steps
      (`adjoint_loop`).
- [ ] Driver: `ntimesteps` > 1, time objectives (final value, time
      integral).
- [ ] Remove the `NotImplementedError` for `transient`.
- [ ] Tests: mode decay analytical; FD gradient of a time integral.

### E. Nonlinearity (section 4)

- [ ] ✋ k(T) in the material spec or the operator.
- [ ] Operator contract with state: `func(ndim, l, props, state)` →
      residual, Ke, dKe/dT.
- [ ] Newton (and Picard as a fallback) in `FEMSolver.solve`;
      convergence criteria and logging.
- [ ] Adjoint with tangent K_tᵀ, dR/dp at the converged state.
- [ ] Combined with D: Newton per time step.
- [ ] Radiation BC (needs A and E).
- [ ] Tests: FD gradient with k(T) = k0(1+βT); Newton convergence order.

### F. Convection (section 5)

- [ ] ✋ Stabilization (SUPG vs. residual free bubbles), u per element or
      nodal.
- [ ] Wire the advection elements (`elements/advection_2d.py`,
      `advection_3d.py`) into an `advection_operator` (prescribed u).
- [ ] SUPG stabilization.
- [ ] Non-symmetric systems: block `"lower"`/CG, adjoint with Kᵀ
      (check `solve_lin` with transpose).
- [ ] Remove the `NotImplementedError` for `convection`.
- [ ] Tests: 1D convection-diffusion analytical; FD gradient; transpose
      check of the adjoint.

### G. Strong coupling (section 6, plan phase 4)

- [ ] ✋ Owner of the coupling operators (receiving solver vs. coupling
      object); naming of the system keys.
- [ ] Coupling operators between solvers (off-diagonal blocks).
- [ ] Picard (strong) and monolithic solve (`block_assembly.py`).
- [ ] Coupling terms in the adjoint rhs.
- [ ] Coupling right-hand sides: viscous heating τ:ε (remove the
      `NotImplementedError`), Joule heating.
- [ ] `LinearElasticity`: thermal expansion by a T field.
- [ ] Test: thermoelastic FD gradients for weak, strong and monolithic
      coupling.

### H. Irregular mesh (section 7)

- [ ] Fix `read_mesh` (connectivity, dimension, physical groups, unused
      nodes, orientation).
- [ ] Driver: pass `mesh_file` through to `create_mesh`.
- [ ] `setup_discretization` branch `"unstructured"`: edofMat from
      `elnodes`.
- [ ] Operators with element coordinates `xe` instead of `l`, per-element
      reference matrices; isoparametric element routines.
- [ ] BCs from `node_groups`/`el_groups` (ties to A).
- [ ] Only Heaviside/PDE filters on irregular meshes.
- [ ] Test: uniform plate = the same plate from a gmsh file (T and
      gradients).

### I. Smaller points (section 8)

- [ ] Heat flux q = -k∇T as a derived quantity (naming for export and
      objectives).
- [ ] Multi-material (`len(material_kw) != 1`), see the multimaterial
      plan.
- [ ] Higher order (Q2), see the element plans.
- [ ] Phase change/latent heat only if needed.

## State (2026-12-06)

- `FEMSolver` (`topoptlab/fem_solvers/fem_solver.py`):
  - operator dicts (`topoptlab/fem_solvers/operators.py`);
  - several fields per solver, with global and element DOFs blocked by field;
  - mesh dict from `topology_opt/mesh.py:create_mesh` (type "uniform" only);
  - scaling fast path plus general `dKe/dp`;
  - generic adjoint and sensitivity.
- Material properties are interpolated outside the solver
  (`topology_opt/properties.py`). Dependent properties use `"depends"`.
- `HeatEquation`:
  - stationary conduction (isotropic, orthotropic, triclinic) plus a
    volumetric source;
  - parses density and heat capacity for transient/convection, then raises
    `NotImplementedError`.
- BCs: only homogeneous Dirichlet (`fem.py:apply_bc`) and springs.

## Points

Each point lists: what, where in the code, open decisions, test.

### 1. Boundary conditions

Nearly everything else needs these, so they come first.

- **Non-zero Dirichlet T_D.** Lifting: f_free -= K_free,fixed T_D.
  - `apply_bc` currently cuts rows and columns away. The lifting goes into
    `FEMSolver.assemble`/`solve`.
  - The adjoint keeps homogeneous BCs.
- **Neumann (prescribed flux q_n) and Robin (h (T - T_ext)).** These need
  boundary element matrices and vectors (edges in 2D, faces in 3D).
  - Robin adds a matrix (h ∫ N N dΓ) plus a right-hand side
    (h T_ext ∫ N dΓ).
  - Elmer: "Heat Flux", "Heat Transfer Coefficient", "External Temperature".
- **Radiation** (εσ(T⁴ - T_ext⁴)) is nonlinear; it belongs with point 4.
- **Problem: static BCs.** The current setup assumes linear BCs whose
  values neither change during the solve nor depend on the solution.
  - What happens now: `FEMSolver.setup_bc` runs once in `__init__`. It
    calls the bc callables, canonicalizes them and freezes the result:
    - Dirichlet values in `self.u[fixed]`;
    - nodal loads **plus the Robin rhs h·u_ext** summed into `self.f`
      (afterwards they cannot be told apart);
    - the Robin matrix as the constant `self._robin_matrix`;
    - the partition `fixed`/`free` (the factorization cache relies on
      it).
  - Cases this cannot handle:
    - **ramping / load stepping** for nonlinear problems (Newton with
      incremental loads): u_d, f and u_ext would have to be scaled by a
      load factor s per step, so they must be kept apart and evaluated per
      step;
    - **solution-dependent BCs**: radiation εσ(T⁴ - T_ext⁴), h(T),
      follower loads (pressure normal to the deformed surface), contact.
      They contribute to the residual **and** the tangent in every Newton
      iteration, evaluated with the current u;
    - **time-dependent BCs** (transient, block D): T_D(t), q(t), u_ext(t)
      per time step;
    - **design-dependent BCs** (✋ item above): values from
      `props`/`props_dx` per optimization iteration, plus their
      sensitivities;
    - **changing Dirichlet sets** (contact, active sets): `fixed`/`free`
      and with them the factorization would have to be rebuilt.
  - Direction (proposal, not decided):
    - **Residual form.** The solver works on
      R(u; p, s) = Σ_op R_op(u, p) + Σ_bc R_bc(u, p, s) - s f_ext,
      Newton: K_t Δu = -R with K_t = ∂R/∂u. A linear problem is the
      special case of one Newton step.
    - **BC contract** (like the operator dicts): `{"type": "nodal" |
      "boundary", "entities": dofs or boundary group, "func", "kw",
      "props", "linear": bool}` with
      `func(u_b, props, s, **kw) -> (r_b, t_b, {role: dr_b/dp})`:
      - u_b: solution at the BC nodes (nodal) or at the quadrature points
        of the boundary elements (boundary);
      - r_b: residual contribution, t_b: tangent ∂r_b/∂u_b (diagonal for
        nodal BCs, element matrix for boundary BCs);
      - s: load factor (ramping) or time.
      Evaluated in every Newton iteration with the current u.
    - **Examples:**
      - Robin: r = h (u - s u_ext), t = h (linear, constant tangent);
      - radiation: r = εσ (u⁴ - (s u_ext)⁴), t = 4 εσ u³;
      - h(T): r = h(u)(u - u_ext), t = h'(u)(u - u_ext) + h(u);
      - follower load (pressure on deformed surface): r = -s p n(u),
        t = -s p ∂n/∂u → non-symmetric tangent (no Cholesky, adjoint
        needs K_tᵀ);
      - contact as penalty: r = k_p ⟨g(u)⟩₋, t = k_p H(-g) ∂g/∂u
        (non-smooth; as Lagrange multipliers it becomes a saddle point
        problem with an extra multiplier field and a changing active set).
    - **Linear fast path:** `"linear": True` means t_b is constant and
      r_b = t_b u - s r0. t_b is assembled once (as `_robin_matrix` now),
      only r0 is scaled. The current linear case stays as cheap as now.
    - **Dirichlet in Newton:** incremental lifting. In the first iteration
      of a load step Δu_d = s_new u_d - u_d,current (lifting with
      K_fd Δu_d), afterwards Δu_d = 0. Ramping of Dirichlet values comes
      from this.
    - **Picard alternative** (Elmer does this for radiation): rewrite the
      nonlinear BC as Robin with an effective coefficient, e.g.
      h_eff = εσ (u² + u_ext²)(u + u_ext), and iterate. Simpler, but only
      linear convergence; useful as fallback / start for Newton.
    - **Robustness:** strongly nonlinear BCs (T⁴, contact) need ramping
      (s from 0 to 1) and/or line search; the load factor is passed to
      `assemble`.
    - **Adjoint and sensitivities** at the converged state: K_tᵀ λ =
      ∂obj/∂u with the BC tangents included; dL/dp += λᵀ dr_b/dp for
      design-dependent BC values. Non-symmetric tangents (follower loads)
      exclude "lower" assembly and Cholesky.
    - **Static part:** which dofs/entities and which BC type are set up
      once in `setup_bc`; values are no longer summed into `self.f`. The
      partition `fixed`/`free` stays static unless an active-set method
      explicitly changes it (then refactorization).
- **Open decisions:**
  - How is a boundary described? As node/edge sets in the mesh dict
    (`node_groups`/`el_groups` already exist for gmsh), or still the bc
    callable? Ties to the BC dict migration.
  - Do boundary operators get their own `"type"` (e.g. `"boundary_matrix"`)
    in the operator dict?
- **Test:**
  - 1D-like plate with Robin on one side against the analytical solution;
  - FD gradient with Robin and non-zero Dirichlet.

### 2. Periodic BCs (homogenization)

See the section "Homogenization" below.

### 3. Transient

ρc_p ∂T/∂t.

- **Capacity operator:** `mass_operator(row="T", col="T", ...)` scaled by
  the property `"rho_cp"`, which depends on rho and c_p.
- **Time integration:** theta scheme (implicit Euler / Crank-Nicolson);
  BDF2 later.
  - Each step solves (M/dt + θK) T_{n+1} = (M/dt - (1-θ)K) T_n + f.
  - The matrix stays constant for a linear problem, so one factorization is
    enough.
- **Initial condition:** T_0 as an argument or in the bc.
- **Adjoint:** backward in time. We need the states of all steps (storage)
  or checkpointing, and the sensitivities are summed over the steps.
  `adjoint_loop` already runs backward over `ntimesteps`.
- **Driver:**
  - `ntimesteps` is fixed to 1 now;
  - objectives over time (final value, time integral) need the response
    contract (phase 3).
- **Open decisions:**
  - Does the solver hold the time loop, or the driver
    (`solver_loop(ntimesteps)`)?
  - Store everything, or checkpoint?
- **Test:**
  - decay of a mode against the analytical solution;
  - FD gradient of a time integral.

### 4. Nonlinearity

- **Sources of nonlinearity:**
  - k(T) (temperature dependent conductivity);
  - radiation BC;
  - later, source h(T).
- **Solver:** Newton with tangent K_t = K(T) + dK/dT T - df/dT.
  - The adjoint uses K_tᵀ at the converged state.
  - dR/dp is evaluated at the converged state.
  - Picard as a fallback.
- **Operator contract:** the operators need T as input, e.g.
  `func(ndim, l, props, state)`. They must return Ke and the residual
  contribution, plus dKe/dT for the tangent.
  - Natural extension of the general (`scaling=False`) path.
- **Transient + nonlinear** share the Newton loop per time step, so the
  order is transient first, then nonlinear.
- **Open decisions:**
  - Is k(T) a property of the material spec, or of the operator?
  - Convergence criteria and logging.
- **Test:** FD gradient with k(T) = k0 (1 + βT); convergence order of
  Newton.

### 5. Convection

ρc_p u·∇T, with u prescribed (or later from a fluid solver).

- **Operator:** advection, using `topoptlab/elements/advection_2d.py`,
  `advection_3d.py` (never wired in).
- **Not symmetric:**
  - `assembly_mode="lower"`, cholmod and CG are excluded; we need LU or
    GMRES/BiCGStab;
  - the adjoint needs Kᵀ, not K.
- **Stabilization:** SUPG/streamline diffusion for Péclet > 1 (the test
  function is modified as well).
- **u from another solver** is a coupling operator, so this needs point 6.
- **Open decisions:**
  - stabilization parameter (Elmer: "Stabilize = True", residual free
    bubbles as alternative);
  - u per element or nodal?
- **Test:**
  - 1D convection-diffusion against the analytical solution;
  - FD gradient;
  - transpose check of the adjoint.

### 6. Strong coupling (assembly and adjoint)

- **Coupling operators** (row/col of fields of other solvers):
  - assembly into the off-diagonal blocks;
  - the forward Picard (strong) or monolithic solve
    (`block_assembly.py` is a stub).
- **Adjoint:** cross-coupling terms in the adjoint rhs
  (-K_uTᵀ λ_u for λ_T), plan phase 4.
- **Coupling right-hand sides** for the heat equation:
  - viscous heating τ:ε (the flag already exists);
  - Joule heating;
  - for elasticity, thermal expansion by a T field (`NotImplementedError`
    in `LinearElasticity`).
- **Multi-field within one solver already exists.** Between solvers, the
  same block layout can be reused (`split`/`join`).
- **Open decisions:**
  - Who owns a coupling operator, the receiving solver or a coupling
    object?
  - Naming of the system keys (`"K"` per solver vs. `K_uT` blocks).
- **Test:** thermoelastic FD gradients for weak, strong and monolithic
  coupling.

### 7. Irregular mesh

- **Status:** `create_mesh` reads gmsh files (type "unstructured"), but the
  driver always calls it with `mesh_file=None`.
- **Known problems in `read_mesh`** (from the gmsh notes):
  - connectivity discarded;
  - dimension inferred from zero columns;
  - physical groups of lower dimension mapped wrongly;
  - unused nodes not removed;
  - orientation not checked.
- **Discretization:** `edofMat` from `elnodes`, generic
  `create_edofMat(elnodes, nnode_dof)`.
- **Operators:** get element coordinates `xe` (nel, n_nodes, ndim) instead
  of `l` and return (nel, n, n). This needs isoparametric element routines
  (`elements/isoparam_mapping.py`).
- **Filters on irregular meshes:** only Heaviside and PDE filters (gmsh
  decision).
- **Further regular types** (graded, triangles/tets, periodic) as new
  `REGULAR_MESH_TYPES`.
- **Test:** the same plate as uniform vs. as a gmsh file gives identical T
  and gradients.

### 8. Smaller points

- **Multi-material:** `len(material_kw) != 1` raises. Needs xPhys
  (nel, n_mat), see the multimaterial plan.
- **Derived quantities:** heat flux q = -k∇T per element/Gauss point, for
  export and objectives. Naming convention is an open question.
- **Phase change / latent heat** (Elmer): only if needed.
- **Higher order** (Q2): needs the edofMat/generated elements plans.

## Homogenization

Requirements of inverse homogenization (thermal and elastic,
`objectives.py:_homogenized_tensor_flux`,
`objectives.py:inverse_homogenization_flux_control`) on the solver.

### From the code (topopt-ce)

- **Periodic BCs:** today the `edofMat` is relabelled.
  - `elements/bilinear_quadrilateral.py:apply_pbc`,
    `elements/trilinear_hexahedron.py:apply_pbc`;
  - `ndof = edofMat.max()+1`;
  - one node is fixed (`example_bc/lin_elast.py:singlenode`);
  - example: `examples/fem/linear_elasticity/homogenization.py:107-130`.
- **The new `FEMSolver` can't do this:**
  - `setup_discretization` builds the `edofMat` without pbc and computes
    `ndof` from the number of nodes;
  - the bc callable gets the wrong `ndof`.
  - Proposal: `"pbc"` in the mesh dict (or a periodic mesh type) →
    `apply_pbc` in the uniform branch, `ndof` from the `edofMat`.
- **Load cases:**
  - Elasticity: unit strains as `strain_uniform` columns (`strain_operator`
    exists, scales with E).
  - Heat: there is **no unit temperature gradient load case**. Needs
    `gradient_operator`: rhs = -∫∇v·k·g dΩ per column g, scaling with k.
    The element routine is missing (counterpart to
    `elements/linear_elasticity_2d.py:lf_strain_aniso_2d`).
- **Imposed element field u0:**
  - the objectives need u0 (solve on one element, `fixed` nodes as in
    `topology_optimization.py:prepare_phys_problems:206-216`);
  - the new solver doesn't provide it (the old main writes it into
    `obj_kw["u0"]`). It should come from the solver, e.g. a method or entry
    in the system dict per rhs operator.
- **Sensitivity:**
  - the flux objectives return flag None (explicit, one call over all load
    cases) and need `matinterpol_dx` → with the new solver this becomes
    `props_dx`;
  - per element M_e = du_eᵀ KE du_e. For conduction the explicit
    formulation is enough, no adjoint.
- **Known bug in the response contract:** compliance with design-dependent
  load (strain, thermal, gravity).
  - Only the implicit part λᵀ(dK u - df) is computed; the explicit part
    dfᵀu is missing (FD-confirmed).
  - The correct form is ρ'(2 fe·u - uᵀ KE u).
  - Belongs to phase 3 (explicit part of the response).

### From the homogenization session (topopt-a1, 2026-12-06)

**Headline:** no driver (neither `topology_optimization.py` nor
`topology_opt/`) applies periodic BCs. Inverse homogenization only runs
end-to-end in the standalone example
`examples/fem/linear_elasticity/homogenization.py` (PBC :109-126, BC :153,
CH :193-200). The objective itself is done and FD-verified in isolation
(rel. error 2e-6), but has never run in a driver (`warn("Untested")`).

**1. Periodic BCs**
- **How it works now:** DOF relabelling of the `edofMat`.
  - No constraint elimination, no multipliers.
  - `apply_pbc` in `bilinear_quadrilateral.py:50`,
    `trilinear_hexahedron.py:60`, `linear_interval.py:44`.
  - Modifies `edofMat` in place and only works on the structured grid;
    `ndof` shrinks (2D: n_nodaldof·nelx·nely).
- **The solver must provide:**
  - (a) a periodic DOF map from the mesh. A master/slave node map
    generalizes `apply_pbc` to gmsh meshes.
  - (b) one fixed node (`singlenode`, `example_bc/lin_elast.py:876`)
    against rigid translation. Homogeneous Dirichlet is enough.
  - (c) the remapped `edofMat` used consistently in assembly and in
    everything handed to the objectives.
- **Proposal:** node map in the `create_mesh` dict, remapped once. Then
  everything downstream sees the periodic `edofMat`.

**2. Load cases**
- **Elasticity:** one rhs column per unit strain (3 in 2D, 6 in 3D).
  - `strain_operator` already fits.
  - The solution is the fluctuation χ (K χ = F), with no macroscopic part.
    The objective forms du = u0 - χ per element.
- **u0** (per element, affine field per unit strain):
  - single-element solve with rigid body DOFs fixed (2D [0,1,3],
    3D [0,1,2,4,5,8]; the 3D set was fixed this week);
  - `topology_optimization.py:205-216`;
  - on irregular meshes simply u0_e = ε·x_e from node coordinates (differs
    only by a rigid motion, which KE annihilates).
- **Heat:** no gradient load case. Old main even uses `lf_strain` with
  fixed=[0] for scalar fields, so thermal u0/F is **broken**
  (`topology_optimization.py:186-216`). Needs a `gradient_operator`:
  f_e = ∫ ∇Nᵀ k e_i per column.
- **Consistency:** load and core operator must be scaled by the **same**
  property, otherwise point 4 (no adjoint needed) does not hold.

**3. Outputs for the objectives**
- Signature: `_homogenized_tensor_flux(u, u0, edofMat, KE, A, cellVolume,
  mask)`.
  - u: periodic fluctuation (ndof, n_lc).
  - u0: (n_edof, n_lc).
  - edofMat: the periodic one.
  - KE: **unscaled** reference element matrix.
  - A: (nel,) interpolated property.
  - cellVolume = |Y|, voids included (on irregular meshes the sum of all
    element volumes).
- **New architecture:** `props`/`props_dx` replace A/`matinterpol_dx`.
  Today the objective calls `matinterpol(...)[:,0]` itself.
- **Irregular mesh:** unscaled Kes per element, or better the bilinear
  evaluator from 4.
- **CH** is computed by the objective (`results["CH"]`), not by the solver.

**4. Sensitivities**
- **No adjoint:** CH is stationary w.r.t. χ, so the implicit term drops
  out.
  - dCH_ij/dx_e = 1/|Y| du_iᵀ dKe/dx_e du_j.
  - For scalar SIMP: A'_e/|Y| M_e[i,j], with M_e = du_eᵀ KE du_e.
- **Flag None:** an explicit response, one call over all load cases. Not
  the self-adjoint path, because u0 is affine (not a periodic nodal vector)
  and the cross terms i≠j need two different element vectors.
- **Phase 3:** a pure "explicit" response (value + explicit dg/dxPhys, no
  seed/adjoint).
- **Wish for generality** (anisotropic, multi-material, tensor-valued
  props): an element-level bilinear derivative
  `dKe_bilinear(v_e, w_e) -> (nel, n_props)` = v_eᵀ (∂Ke/∂props) w_e, with
  **element** vectors and separate left/right vectors. The objective
  chains with `props_dx` itself.

**5. Known bugs at the interface**
- a) No PBC in the driver.
- b) No thermal gradient load case; u0 for scalar fields is wrong.
- c) Compliance with design-dependent load is missing the explicit term
  (FD: up to 70% error). See above, phase 3; needs an explicit
  source-derivative hook in the solver.
- d) `driver.py`: sensitivity inside the load-case loop, stale `adj`,
  `props_dx` not passed to the objectives.
  - **Status topopt-ce:** the load-case part is **fixed** (sensitivity once
    after the loop, `driver.py:626-634`, `676-683`; confirmed by reverting).
  - `props`/`props_dx` are now in `parameters`, but the objectives don't
    use them yet (phase 3).
- e) Objectives index props with `[:,0]`, so they are single-material only.
- f) `inverse_homogenization_flux_control` has never run in a driver.

**6. Other**
- **Scope of the flux objectives:** only valid for pure ∇·(A∇u)=0.
  Transient, convection, reaction and nonlinearity of `HeatEquation` don't
  matter for homogenization; a reaction term breaks the energy formula.
- **3D:** `apply_pbc3d` exists. The Voigt convention (engineering shear) of
  `lf_strain` and `strain_operator` must match.
- **Mask:** only the load cases in `mask.any(0)` have to be solved. A
  solver that solves only a subset of rhs columns saves work.

### Resulting tasks for the solver

1. Periodic DOF map in the mesh dict (uniform: from `apply_pbc`; gmsh:
   master/slave node map). `FEMSolver.setup_discretization` remaps once,
   with `ndof` from the `edofMat`.
2. `gradient_operator` + element routine (2D/3D, anisotropic k), scaling
   with the same property as `conduction_operator`.
3. Provide u0 per rhs operator:
   - uniform: single-element solve as in the old main;
   - irregular: u0_e = ε·x_e.
4. Element-level bilinear derivative `dKe_bilinear(v_e, w_e)` in
   `FEMSolver` (scaling path: ref·props_dx, general path: `_dterms`).
5. Solve only a subset of rhs columns (mask). Optional.
6. Explicit source derivative for compliance with design-dependent load
   (together with phase 3).
7. Test: homogenized conductivity and stiffness of a laminate against the
   analytical bounds, plus an FD gradient of
   `inverse_homogenization_flux_control` through the new driver.

## Order (proposal)

1. BCs (1) and periodic BCs + gradient load case (2): without these, no
   homogenization and no realistic heat problems.
2. Transient (3).
3. Nonlinear (4) on top of the time-step loop.
4. Convection with stabilization (5).
5. Strong coupling + coupling right-hand sides (6), with phase 4.
6. Irregular mesh (7).

The response contract (phase 3) is needed by 2 (explicit part), 3
(objectives over time) and the compliance bug. It may have to come before 3.

## Open questions for tomorrow

- Boundary description: node/edge sets in the mesh dict or a bc callable?
- Who holds the time loop: solver or driver?
- Periodicity: in the mesh dict (`"pbc"`) or as its own regular mesh type?
- Where does u0 come from: solver method, or a property of the rhs
  operator?
- Response contract before or after transient?
- Periodic DOF map: relabel the `edofMat` (as now, only regular) or a
  general master/slave map from the start (works for gmsh as well)?
- `dKe_bilinear` with element vectors: a solver method, or does the solver
  only hand out the element derivatives and the objective contracts them
  itself?
- Is the old main (`topology_optimization.py`) still fixed for thermal u0
  (bug 5b), or only the new path?
