# Review list: solver rework (2026-12-06)

All changes are uncommitted on `feature/inverse-homogenization`. Line
numbers are as of 2026-12-06. Full test suite: 587 passed. The examples
`mbb_beam2d_solver.py`, `force_inverter2d_solver.py`, `heatexpbench_2d.py`
and `heatplate2d_solver.py` run.

Suggested order: 1 → 2 → 3 → 4 → 5 → 6 → 7. Each section lists the files
with line ranges and what is worth checking.

---

## 1. Generic `FEMSolver`

Replaces the old hook-based `FEMSolver`; `generic_fem.py` is gone.

File: `topoptlab/fem_solvers/fem_solver.py` (591 lines, rewritten).

- [ ] **15-77 class docstring:** pipeline, field blocks, `mesh`, `bc` as a
      callable or dict, `fields`.
- [ ] **79-142 `__init__`:**
  - field defaults (`order` 1);
  - check that operators only reference this solver's fields (coupling to
    other solvers raises `NotImplementedError`);
  - cache of the reference element contributions `_ref`;
  - `_KE0` = reference matrix of the main property (needed by objectives);
  - building `property_specs` from the operators plus `interpol_kw`.
- [ ] **144-196 `adjoint`:** takes a global rhs and returns
      `{"adj_<field>"}` per field.
- [ ] **198-281 `assemble`:**
  - scaling path p_e·K_e0 vs. general path `func(props=...)` → `_dterms`;
  - block insertion `Kes[:, rows, cols]`;
  - rhs with one column for all load cases or one per load case
    (`min(j, ncol-1)`);
  - `"full"`/`"lower"`;
  - system dict is now `{"K", "f"}`, previously `K_TT`/`f_T`.
- [ ] **291-312 `join`**, **576-591 `split`:** global vector ↔ field dict.
      `split` returns views.
- [ ] **314-348 `log_operators`:** fields, operators, interpolation specs
      (including `depends`).
- [ ] **353-414 `sensitivity`:** dL/dprops = λᵀ(dK u - df) per column,
      then chain rule with `props_dx`. Check the row/col blocks.
- [ ] **416-457 `setup_bc`:** bc per field with field-local `ndof`, merged
      with offset (u0, f, fixed, free, springs). n_rhs = maximum over the
      fields (broadcast of single columns).
- [ ] **459-521 `setup_discretization`:**
  - raises for non-regular meshes and types other than `"uniform"`;
  - `nelx`/`l` taken from the mesh dict;
  - `edofMat` blocked by field;
  - `iK`/`jK`, lower indices.
- [ ] **523-574 `solve`:** returns `split(self.u)`; caches `_fact` and
      `_system`.

**Check:** is the error handling in `__init__` (operator check, order)
what you want?

## 2. Operators

File: `topoptlab/fem_solvers/operators.py` (611 lines, new).

- [ ] **1-45 module docstring:** contract of the operator dict
      (`name, type, row, col, func, kw, props, interpol, scaling`,
      `depends`).
- [ ] **64-209 heat:** `conduction_matrix`, `source_vector`
      (mass matrix row sums × h), `conduction_operator` (default SIMP,
      eps 1e-9, penal 3), `source_operator` (default linear).
- [ ] **211-295 `mass_matrix`, `mass_operator`:** new; can sit off the
      diagonal; `kron(M, I)` for vector fields (node major).
- [ ] **297-448 elasticity elements:** `elasticity_matrix`,
      `strain_vector` (1, n, n_lc), `bodyforce_vector`,
      `heatexpansion_vector` (KeT row sums × delta_T, `a` per element
      possible).
- [ ] **450-611 elasticity operators:** `elasticity_operator`,
      `strain_operator` (scales with E), `bodyforce_operator` (rho, linear),
      `heatexpansion_operator`.

**Check:** default interpolations per operator; naming of the roles
(`"conductivity"`, `"stiffness"`, ...).

## 3. Material properties outside the solvers

File: `topoptlab/topology_opt/properties.py` (122 lines, new; you added a
`#` yourself).

- [ ] **6-76 `evaluate_properties`:**
  - order of keywords: spec defaults → flat keywords (only for
    `default_props`) → per-property dict;
  - `"depends"`: dependent properties are evaluated after the independent
    ones and receive `props`/`props_dx`. `func_dx` = total derivative.
- [ ] **78-122 `collect_properties`:** per problem group; skips solvers
      without `property_specs`; a dict `interpol_kw` is broadcast to the
      whole group.

**Check:** `interpol_kw` keys are now global property names (`"E"`,
`"E_alpha"`, `"rho"`, `"k"`, `"h"`), no longer `"Young's modulus"`.

## 4. Presets

### `HeatEquation`

File: `topoptlab/fem_solvers/heat_equation.py` (212 lines, rewritten).

- [ ] **15-76 docstring:** Elmer heat equation model; parameters
      including `material_kw` keys (conductivity, density, heat capacity)
      and `sources_kw`.
- [ ] **78-139 `__init__`:**
  - `mesh` instead of `nelx/nely/nelz/ndim/l/regular_mesh/element_type`;
  - flags first, then `log_material_properties`, **then** the
    `NotImplementedError` for transient/convection/viscous heating;
  - load terms via `sources_kw`: `"volumetric"` (strength of the
    volumetric heat source, replaces the former `volumetric_source` flag and
    `material_kw["heat source"]`) and `"gradient_uniform"` (uniform
    temperature gradient, e. g. homogenization).
- [ ] **141-212 `log_material_properties`:**
  - conductivity (isotropic/orthotropic/triclinic, `arg_names` `["x"]` for
    the tensor; previously `["k"]` → `identity()` crash);
  - scalar properties density/heat capacity via `identity`, stored as
    `self.rho`, `self.c_p`.

### `LinearElasticity`

File: `topoptlab/fem_solvers/linear_elasticity.py` (358 lines, rewritten).

- [ ] **21-105 `stiffness_heatexpcoeff`, `_dx`:** E_alpha = E · α_RH(E)
      from the **already interpolated** E (replaces `simp_heatexpcoeff` in
      `material_interpolation.py`, which is removed again).
- [ ] **107-185 docstring.**
- [ ] **187-277 `__init__`:**
  - operators: elasticity, optional `strain_uniform`, `density_coupled`,
    thermal expansion with `delta_T`;
  - thermal expansion for an isotropic material: `E_alpha` with
    `"depends": {"stiffness": "E"}`, Kmin = eps·Ks (eps at runtime);
  - otherwise the load scales directly with `E` (no `E_alpha`).
- [ ] **279-358 `log_material_properties`:** unchanged apart from
      `arg_names` `["x"]` for `"stiffness tensor"`.

**Behaviour changes to check:**
- `interpolation_mode`, `matinterpol` and `"hashin"` are dropped. The
  general operator path (`scaling=False`) replaces them.
- A T field coupling and `transient` raise `NotImplementedError`.
- Kmin of Rosen-Hashin now uses the runtime eps instead of the
  construction eps (identical in the existing examples).
- E_alpha now follows a user override of the stiffness interpolation
  (e.g. RAMP); before this it was always SIMP.

## 5. Mesh dict

Files: `topoptlab/topology_opt/mesh.py` (128 lines) and
`topoptlab/topology_opt/solver_routines.py`.

- [ ] **mesh.py 12 `REGULAR_MESH_TYPES = ("uniform",)`.**
- [ ] **mesh.py 15-128 `create_mesh`:**
  - new argument `mesh_type`;
  - dict keys `"type"`, `"regular"` (derived), `"element_type"` (now also
    for the uniform grid);
  - file meshes get `"type": "unstructured"`.
- [ ] **mesh.py:** the diff also contains whitespace-only changes (trailing
      blanks removed). Not intended by me; harmless.
- [ ] **solver_routines.py 36-95 `initialize_problems`:** `mesh=mesh_kw`
      instead of `**mesh_kw`.

**Check:** name of the type (`"uniform"`), and whether `"regular"` should
stay as a key next to `"type"`.

## 6. Driver

File: `topoptlab/topology_opt/driver.py`.

- [ ] **43:** import `collect_properties`.
- [ ] **560-565:** `props`/`props_dx` before `solver_loop`.
- [ ] **626-634:** objective sensitivity **once after** the load-case loop
      (load-case bug: previously inside the loop with the full `adj` array,
      so columns were counted several times or were stale). Guarded by
      `self_adj is not None`.
- [ ] **676-683:** the same for constraints.
- [ ] **820-825:** properties in the GCMMA inner loop.

Also in the diff, from the homogenization session, not from me:
`topoptlab/topology_optimization.py` passes `matinterpol_dx` to the
objectives/constraints at 4 places (932, 993, 1186, 1206).

## 7. Tests

- [ ] **`tests/test_fem_solver.py` (new, 218 lines):**
  - 81 `test_split_join`;
  - 98 `test_gradient`: two-temperature model, coupled via
    `mass_operator`, FD;
  - 137 `test_lower_assembly`: coupled, cvxopt vs. scipy;
  - 151 `test_decoupled`: u (2 DOF/node) + T in one solver = two solvers;
  - 192 `test_order`;
  - 202 `test_mesh_type`.
- [ ] **`tests/test_heat_equation.py` (new, 208 lines):**
  - 51 `test_gradient`: iso/ortho/tensor, source from `material_kw`;
  - 86 `test_nonscaling`: general path = scaling path;
  - 123 `test_lower_assembly` (2D/3D);
  - 141 `test_instances`: Darcy p/perm as a second instance;
  - 161 `test_driver`: new driver = old main;
  - 184 `test_material_properties`.
- [ ] **`tests/test_linear_elasticity.py` (new, 164 lines):**
  - 58 `test_gradient`: plain, strain+body force, isotropic thermal,
    isotropic thermal with RAMP, tensor+thermal; h=1e-5;
  - 94 `test_heatexpansion_follows_stiffness`: E_alpha from E for
    SIMP/RAMP;
  - 127 `test_lower_assembly` (2D/3D);
  - 145 `test_driver`: MBB, new driver = old main.

## 8. Documents (read, not review code)

- [ ] `solver_architecture_plan.md`: phases 0-2 updated (multi-field, mesh
      dict, open points).
- [ ] `heat_equation_plan.md`: plan for tomorrow, including the
      homogenization requirements.

## 9. Dirichlet split (added later on 2026-12-06)

- [ ] `topoptlab/fem_solvers/bc_routines.py`: `split_dirichlet` (blocks
      ff/fd/df/dd, "lower" storage), `convert_matrix`; `apply_bc` unchanged.
- [ ] `fem_solver.py`:
  - `assemble` returns `{"K": K_ff, "K_fd", "f"}`, `solve` lifts
    non-zero Dirichlet values (`f_f - K_fd u_d`);
  - `setup_bc`: `fixed`/`free` made unique (mbb_3d lists a dof twice).
- [ ] `bc_routines.py`: `canonicalize_bc` (tuple or dict -> canonical dict:
      float arrays (ndof,n_rhs), sorted unique int dofs, `free` derived if
      missing, springs merged into Robin, checks: unknown keys, shapes,
      fixed/free disjoint and complete, consistent load cases);
      `nodal_robin` (diagonal matrix + rhs, expects canonical input).
- [ ] `fem_solver.py` `setup_bc`: BC callables may return a dict ("u",
      "f", "fixed", "free", optional "robin"/"springs") or the old tuple;
      springs converted to Robin; Robin rhs added to `self.f` once;
      `_springs` replaced by `_robin_matrix`, added to K in `assemble`.
- [ ] `fem_solver.py`/`heat_equation.py`: option `calculate_reactions`
      (blocks df/dd, `solve` returns `"<fieldname>_react"`, part of
      `output_keys`); `HeatEquation` default True. Tests:
      `tests/test_heat_equation.py` `test_reactions_*`.
- [ ] tests: `tests/test_bc_routines.py` (split, reactions, apply_bc
      equivalence, non-zero Dirichlet, nodal Robin unit test, springs =
      Robin, Robin only, Robin + Dirichlet against a dense solve).

## 10. FEMSolver refactor along the target architecture (2026-12-06)

See `solver_architecture_plan.md`, "Target architecture of `FEMSolver`".

- [ ] `topoptlab/fem_solvers/discretization.py` (new): field space, DOF
      layout, assembly structure as dicts + functions.
- [ ] `bc_routines.py`: `create_constraints`, `bc_terms`.
- [ ] `operators.py`: docstring (categories, "kind", "computed",
      "dt_order"), `canonicalize_term`.
- [ ] `fem_solver.py` (rewritten): `terms={category: [...]}` instead of
      `operators=`; `setup_discretization` / `setup_bc` / `setup_terms`;
      pipeline `collect_terms` (caching) -> `assemble_system` ->
      `apply_constraints` -> `solve_discrete_system` ->
      `derived_quantities`; `_ref`/`_evaluated` keyed by (category, index);
      `self.f` holds only the nodal loads now (Robin rhs is a term).
- [ ] presets `HeatEquation`/`LinearElasticity`: terms per category
      ("core", "source").
- [ ] tests migrated to `terms=`; new tests in `tests/test_fem_solver.py`.
