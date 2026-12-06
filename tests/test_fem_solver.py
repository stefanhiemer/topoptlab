from typing import Any

import numpy as np
from numpy.testing import assert_allclose

import pytest

from topoptlab.fem_solvers.fem_solver import FEMSolver
from topoptlab.fem_solvers.heat_equation import HeatEquation
from topoptlab.fem_solvers.linear_elasticity import LinearElasticity
from topoptlab.fem_solvers.operators import conduction_operator, \
                                            elasticity_operator, \
                                            source_operator, \
                                            mass_operator
from topoptlab.stiffness_tensors import isotropic_2d
from topoptlab.topology_opt.properties import evaluate_properties
from topoptlab.topology_opt.mesh import create_mesh
from topoptlab.example_bc.heat_conduction import heatplate_2d
from topoptlab.example_bc.lin_elast import mbb_2d

def twoloads_2d(nelx: int, nely: int, ndof: int,
                **kwargs: Any) -> tuple:
    """
    Heat plate with two load cases: constant source and point source.
    """
    u, f, fixed, free, springs = heatplate_2d(nelx=nelx, nely=nely, ndof=ndof)
    f = np.column_stack((f[:, 0], np.zeros(ndof)))
    f[ndof-1, 1] = -1.
    return np.zeros((ndof, 2)), f, fixed, free, springs

def unloaded_2d(nelx: int, nely: int, ndof: int,
                **kwargs: Any) -> tuple:
    """
    Heat plate without external load (only heated by the exchange with
    another field) and one load case.
    """
    u, f, fixed, free, springs = heatplate_2d(nelx=nelx, nely=nely, ndof=ndof)
    return u, np.zeros_like(f), fixed, free, springs

def solve(solver: FEMSolver,
          xPhys: np.ndarray,
          lin_solver: str = "scipy-direct") -> tuple[dict, dict]:
    """
    Evaluate properties, assemble and solve.
    """
    props, props_dx = evaluate_properties(property_specs=solver.property_specs,
                                          xPhys=xPhys,
                                          default_props=solver.default_interpol_props)
    parameters = {"xPhys": xPhys, "props": props, "props_dx": props_dx}
    system = solver.assemble({}, parameters, {}, {"name": lin_solver}, None)
    state = solver.solve(system, {}, parameters, {}, {"name": lin_solver},
                         {"name": None}, None)
    return {k: v.copy() for k, v in state.items()}, parameters

def two_temperature(nelx: int, nely: int,
                    assembly_mode: str = "full") -> FEMSolver:
    """
    Two temperature model: two heat conducting fields T1 and T2 exchanging
    heat proportional to T1 - T2

        -div(k1 grad T1) + hx (T1 - T2) = f1
        -div(k2 grad T2) + hx (T2 - T1) = f2

    T1 has two load cases, T2 one (broadcasted).
    """
    terms = {"core": [conduction_operator(field="T1", k=np.eye(2), conductivity="k1"),
                      conduction_operator(field="T2", k=2*np.eye(2), conductivity="k2"),
                      mass_operator(row="T1", col="T1", c=1., coefficient="hx"),
                      mass_operator(row="T1", col="T2", c=-1., coefficient="hx"),
                      mass_operator(row="T2", col="T1", c=-1., coefficient="hx"),
                      mass_operator(row="T2", col="T2", c=1., coefficient="hx")],
             "source": [source_operator(field="T2", h=0.5, source="h2")]}
    return FEMSolver(mesh=create_mesh(nelx=nelx, nely=nely, nelz=None),
                     bc={"T1": twoloads_2d, "T2": unloaded_2d},
                     terms=terms,
                     fields=[{"name": "T1", "nnode_dof": 1},
                             {"name": "T2", "nnode_dof": 1}],
                     assembly_mode=assembly_mode,
                     default_interpol_props=["k1", "k2"])

def test_split_join():
    """
    Global numbering is blocked by fields and split / join are inverse.
    """
    solver = two_temperature(nelx=4, nely=3)
    nnodes = 5*4
    assert solver.ndof == 2*nnodes
    assert solver.f.shape == (2*nnodes, 2)
    assert solver.edofMat.shape == (12, 8)
    assert solver.edofMat[:, :4].max() < nnodes
    assert solver.edofMat[:, 4:].min() >= nnodes
    u = np.random.default_rng(0).uniform(size=(solver.ndof, 2))
    fields = solver.split(u)
    assert list(fields) == ["T1", "T2"]
    assert_allclose(solver.join(fields), u)
    assert solver.output_keys == ("T1", "T2")

def test_gradient():
    """
    Check the adjoint sensitivities of L = sum_i l^T [T1_i, T2_i] (two load
    cases) with regard to xPhys against central finite differences for the
    coupled two temperature model.
    """
    nelx, nely = 6, 5
    solver = two_temperature(nelx=nelx, nely=nely)
    rng = np.random.default_rng(0)
    xPhys = rng.uniform(0.2, 1., (nelx*nely, 1))
    l = rng.uniform(-1., 1., (solver.ndof, 1))
    #
    def objective(xPhys):
        state, _ = solve(solver, xPhys)
        return (l * solver.join(state)).sum()
    #
    state, parameters = solve(solver, xPhys)
    # exchange couples the fields
    assert np.abs(state["T2"]).max() > 0.
    adj = solver.adjoint(rhs=-np.tile(l, (1, 2)), state=state,
                         parameters=parameters,
                         lin_solver_kw={"name": "scipy-direct"},
                         preconditioner_kw={"name": None})
    assert list(adj) == ["adj_T1", "adj_T2"]
    dL = solver.sensitivity(state=state, parameters=parameters,
                            adjoint=solver.join({"T1": adj["adj_T1"],
                                                 "T2": adj["adj_T2"]})
                            )["dL_dxPhys"]
    #
    h = 1e-5
    dL_fd = np.zeros(xPhys.shape)
    for i in np.arange(xPhys.shape[0]):
        xp, xm = xPhys.copy(), xPhys.copy()
        xp[i] += h
        xm[i] -= h
        dL_fd[i] = (objective(xp) - objective(xm)) / (2*h)
    #
    assert_allclose(dL, dL_fd, rtol=1e-5, atol=1e-7*np.abs(dL).max())

def test_lower_assembly():
    """
    Assembly of the lower triangle (cvxopt-cholmod) of the coupled system
    gives the same fields as the full assembly (scipy-direct).
    """
    nelx, nely = 6, 5
    xPhys = np.random.default_rng(2).uniform(0.2, 1., (nelx*nely, 1))
    full, _ = solve(two_temperature(nelx, nely, "full"), xPhys,
                    lin_solver="scipy-direct")
    lower, _ = solve(two_temperature(nelx, nely, "lower"), xPhys,
                     lin_solver="cvxopt-cholmod")
    for name in ["T1", "T2"]:
        assert_allclose(full[name], lower[name], rtol=1e-8)

def test_decoupled():
    """
    Two uncoupled fields with different numbers of nodal degrees of freedom
    (displacement and temperature) in one solver give the same fields and
    sensitivities as two separate solvers.
    """
    nelx, nely = 8, 4
    nu = 0.3
    xPhys = np.random.default_rng(1).uniform(0.2, 1., (nelx*nely, 1))
    #
    combined = FEMSolver(mesh=create_mesh(nelx=nelx, nely=nely, nelz=None),
                         bc={"u": mbb_2d, "T": heatplate_2d},
                         terms={"core": [elasticity_operator(field="u",
                                                             c=isotropic_2d(E=1., nu=nu),
                                                             stiffness="E"),
                                         conduction_operator(field="T",
                                                             k=np.eye(2),
                                                             conductivity="k")]},
                         fields=[{"name": "u", "nnode_dof": 2},
                                 {"name": "T", "nnode_dof": 1}],
                         default_interpol_props=["E", "k"])
    elast = LinearElasticity(mesh=create_mesh(nelx=nelx, nely=nely, nelz=None), bc=mbb_2d,
                             material_kw={"Young's modulus": 1.,
                                          "Poisson's ratio": nu})
    heat = HeatEquation(mesh=create_mesh(nelx=nelx, nely=nely, nelz=None), bc=heatplate_2d)
    #
    state, parameters = solve(combined, xPhys)
    state_u, parameters_u = solve(elast, xPhys)
    state_T, parameters_T = solve(heat, xPhys)
    assert_allclose(state["u"], state_u["u"], rtol=1e-10)
    assert_allclose(state["T"], state_T["T"], rtol=1e-10)
    # compliance of both fields
    adj = -combined.join(state)
    dL = combined.sensitivity(state=state, parameters=parameters,
                              adjoint=adj)["dL_dxPhys"]
    dL_u = elast.sensitivity(state=state_u, parameters=parameters_u,
                             adjoint=-state_u["u"])["dL_dxPhys"]
    dL_T = heat.sensitivity(state=state_T, parameters=parameters_T,
                            adjoint=-state_T["T"])["dL_dxPhys"]
    assert_allclose(dL, dL_u + dL_T, rtol=1e-10)

def test_order():
    """
    Higher order fields are not yet implemented.
    """
    with pytest.raises(NotImplementedError):
        FEMSolver(mesh=create_mesh(nelx=2, nely=2, nelz=None), bc=heatplate_2d,
                  terms={"core": [conduction_operator(field="T", k=np.eye(2))]},
                  fields=[{"name": "T", "nnode_dof": 1, "order": 2}],
                  default_interpol_props=["k"])

def test_mesh_type():
    """
    The solver discretizes according to the type of the mesh dictionary:
    regular mesh types other than "uniform" and irregular meshes are not yet
    supported. The mesh dict and the solver agree on regularity.
    """
    mesh = create_mesh(nelx=4, nely=3, nelz=None)
    assert mesh["type"] == "uniform" and mesh["regular"]
    assert mesh["element_type"] == "quadrilateral"
    solver = HeatEquation(mesh=mesh, bc=heatplate_2d)
    assert solver.mesh is mesh and solver.nel == 12
    with pytest.raises(NotImplementedError):
        create_mesh(nelx=4, nely=3, nelz=None, mesh_type="graded")
    for changes in [{"type": "graded"},
                    {"type": "unstructured", "regular": False}]:
        with pytest.raises(NotImplementedError):
            HeatEquation(mesh={**mesh, **changes}, bc=heatplate_2d)

def test_bc_terms():
    """
    Boundary conditions become terms of the categories source (nodal
    loads), boundary (Robin) and constraint (Dirichlet), all constant.
    """
    def bc(nelx, nely, ndof, **kwargs):
        u, f, fixed, free, _ = heatplate_2d(nelx=nelx, nely=nely, ndof=ndof)
        return {"u": u, "f": f, "fixed": fixed,
                "robin": {"dofs": [0, 1], "h": 1., "u_ext": 2.}}
    solver = HeatEquation(mesh=create_mesh(nelx=4, nely=3, nelz=None), bc=bc)
    names = {cat: [t["name"] for t in terms] for cat, terms in solver.terms.items()}
    assert names == {"core": ["conduction"],
                     "source": ["nodal_loads"],
                     "boundary": ["robin", "robin_ext"],
                     "constraint": ["dirichlet"]}
    assert solver.terms["core"][0]["computed"] == {"design"}
    assert all(t["computed"] == set() for cat in ("source", "boundary", "constraint")
               for t in solver.terms[cat])

def test_computed_caching():
    """
    Terms are re-evaluated only if their "computed" set intersects what
    changed; constant terms are evaluated once.
    """
    solver = two_temperature(nelx=4, nely=3)
    _, parameters = solve(solver, np.full((solver.nel, 1), 0.5))
    evaluated = {k: v["values"] for k, v in solver._evaluated.items()}
    parameters_new = {**parameters,
                      "props": {k: 2*v for k, v in parameters["props"].items()}}
    # new properties, but only "load" changed: nothing re-evaluated
    again = solver.collect_terms(parameters=parameters_new,
                                 changed=frozenset({"load"}))
    for key, values in evaluated.items():
        assert again[key]["values"] is values
    # design changed: design dependent terms re-evaluated, constant not
    again = solver.collect_terms(parameters=parameters_new,
                                 changed=frozenset({"design"}))
    for (category, i), values in evaluated.items():
        term = solver.terms[category][i]
        if term["computed"]:
            assert_allclose(again[(category, i)]["values"], 2*values)
        else:
            assert again[(category, i)]["values"] is values

def test_dt_order():
    """
    Terms with time derivatives are not supported yet by the stationary
    pipeline.
    """
    op = {**mass_operator(row="T", col="T", c=1., coefficient="c"),
          "dt_order": 1}
    solver = FEMSolver(mesh=create_mesh(nelx=3, nely=2, nelz=None),
                       bc=heatplate_2d,
                       terms={"core": [conduction_operator(field="T", k=np.eye(2)), op]},
                       fields=[{"name": "T", "nnode_dof": 1}],
                       default_interpol_props=["k"])
    with pytest.raises(NotImplementedError):
        solve(solver, np.full((solver.nel, 1), 0.5))

def test_pipeline_stages():
    """
    assemble = collect_terms + assemble_system + apply_constraints, the
    unconstrained global system satisfies K u = f + r.
    """
    solver = HeatEquation(mesh=create_mesh(nelx=5, nely=4, nelz=None),
                          bc=heatplate_2d, volumetric_source=True,
                          material_kw={"heat conductivity": 1.,
                                       "heat source": 0.2})
    state, parameters = solve(solver, np.full((solver.nel, 1), 0.7))
    evaluated = solver.collect_terms(parameters=parameters)
    system = solver.assemble_system(evaluated=evaluated,
                                    lin_solver_kw={"name": "scipy-direct"})
    assert system["K"].shape == (solver.ndof, solver.ndof)
    assert_allclose(system["K"] @ state["T"] - system["f"], state["T_react"],
                    atol=1e-12)
