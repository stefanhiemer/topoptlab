import numpy as np
from numpy.testing import assert_allclose

import pytest

from topoptlab.fem_solvers.fem_solver import FEMSolver
from topoptlab.fem_solvers.discretization import compare_discretizations
from topoptlab.fem_solvers.heat_equation import HeatEquation
from topoptlab.fem_solvers.operators import conduction_operator
from topoptlab.topology_opt.properties import evaluate_properties
from topoptlab.topology_opt.mesh import create_mesh
from topoptlab.example_bc.heat_conduction import heatplate_2d
from topoptlab.elements.mass_scalar_2d import lm_mass_2d
from topoptlab.material_interpolation import simp, simp_dx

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

def test_order():
    """
    Higher order fields are not yet implemented.
    """
    with pytest.raises(NotImplementedError):
        FEMSolver(mesh=create_mesh(nelx=2, nely=2, nelz=None), bc=heatplate_2d,
                  terms={"core": [conduction_operator(field="T", k=np.eye(2))]},
                  fields=[{"name": "T", "ncomp": 1, "order": 2}],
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

def test_pipeline_stages():
    """
    assemble = collect_terms + assemble_system + apply_constraints, the
    unconstrained global system satisfies K u = f + r.
    """
    solver = HeatEquation(mesh=create_mesh(nelx=5, nely=4, nelz=None),
                          bc=heatplate_2d, sources_kw={"volumetric": 0.2},
                          material_kw={"heat conductivity": 1.})
    state, parameters = solve(solver, np.full((solver.nel, 1), 0.7))
    evaluated = solver.collect_terms(parameters=parameters)
    system = solver.assemble_system(evaluated=evaluated,
                                    lin_solver_kw={"name": "scipy-direct"})
    assert system["K"].shape == (solver.ndof, solver.ndof)
    assert_allclose(system["K"] @ state["T"] - system["f"], state["T_react"],
                    atol=1e-12)

class CubicHeat(FEMSolver):
    """
    Heat conduction with a cubic reaction term (test problem for nonlinear
    terms)

        -div(k grad(T)) + c T^3 = h .
    """
    _create_edofMats = HeatEquation._create_edofMats
    _numbering_options = HeatEquation._numbering_options

    def __init__(self, mesh, bc, c=1., assembly_mode="full", **kwargs):
        self.fieldname = "T"
        # no periodic boundary conditions (used by HeatEquation._create_edofMats)
        self.pbc = (False, False)
        terms = {"core": [conduction_operator(field="T", k=np.eye(2)),
                          {"name": "cubic",
                           "type": "matrix",
                           "row": "T",
                           "col": "T",
                           "func": cubic_reaction,
                           "kw": {"c": c},
                           "props": {"reaction": "c"},
                           "interpol": {"reaction": {"func": simp,
                                                     "func_dx": simp_dx,
                                                     "eps": 0.1,
                                                     "penal": 1.}},
                           "scaling": True,
                           "computed": {"design", "state"}}]}
        super().__init__(mesh=mesh, bc=bc, terms=terms,
                         fields=[{"name": "T", "ncomp": 1}],
                         assembly_mode=assembly_mode,
                         calculate_reactions=True,
                         default_interpol_props=["k"])

def cubic_reaction(ndim, l, state, linearization, c, **kwargs):
    """
    Lumped cubic reaction c T^3: internal force m_i c T_i^3, tangent
    3 m_i c T_i^2 (Newton) or secant m_i c T_i^2 (Picard).
    """
    m = lm_mass_2d(p=1., l=l).sum(axis=1)
    T = state["T"][:, :, 0]
    fe0 = c * m * T**3
    d = c * m * T**2 * (3. if linearization == "newton" else 1.)
    return d[:, :, None] * np.eye(m.shape[0]), fe0

def heatplate_load(nelx, nely, ndof, **kwargs):
    """
    heatplate_2d with a larger heat source (strongly nonlinear regime).
    """
    u, f, fixed, free, springs = heatplate_2d(nelx=nelx, nely=nely, ndof=ndof)
    return u, 50.*f, fixed, free, springs

def solve_nl(solver, xPhys, nonlinear={}, lin_solver="scipy-direct"):
    """
    Evaluate properties, assemble and solve with nonlinear settings.
    """
    props, props_dx = evaluate_properties(property_specs=solver.property_specs,
                                          xPhys=xPhys,
                                          default_props=solver.default_interpol_props)
    parameters = {"xPhys": xPhys, "props": props, "props_dx": props_dx}
    solver_kw = {"nonlinear": {"atol": 1e-12, "rtol": 0., **nonlinear}}
    system = solver.assemble({}, parameters, solver_kw, {"name": lin_solver}, None)
    state = solver.solve(system, {}, parameters, solver_kw, {"name": lin_solver},
                         {"name": None}, None)
    return {k: v.copy() for k, v in state.items()}, parameters

@pytest.mark.parametrize('assembly_mode, lin_solver',
                         [("full", "scipy-direct"),
                          ("lower", "cvxopt-cholmod")])
def test_nonlinear_residual(assembly_mode, lin_solver):
    """
    Newton, Picard followed by Newton and relaxed Picard converge to the
    same solution with vanishing residual at the free dofs (the first Newton
    step from T=0 overshoots strongly, plain Picard oscillates between two
    states for this load); the reactions balance the residual at the
    Dirichlet dofs and the linear problem (c=0) agrees with HeatEquation.
    """
    mesh = create_mesh(nelx=6, nely=5, nelz=None)
    xPhys = np.random.default_rng(0).uniform(0.2, 1., (30, 1))
    solver = CubicHeat(mesh=mesh, bc=heatplate_load,
                       assembly_mode=assembly_mode)
    assert solver.nonlinear
    newton, parameters = solve_nl(solver, xPhys, {"max_iter": 40},
                                  lin_solver=lin_solver)
    evaluated = solver.collect_terms(parameters=parameters,
                                     changed=frozenset({"state"}))
    R = solver.internal_force(evaluated) - solver.f
    assert np.abs(R[solver.free]).max() < 1e-10
    assert_allclose(R[solver.fixed], newton["T_react"][solver.fixed],
                    atol=1e-12)
    assert np.abs(newton["T"]).max() > 0.5
    # picard followed by newton and relaxed picard, fresh starts
    for nonlinear in [{"max_iter": 40, "newton_after_iter": 5},
                      {"max_iter": 100, "newton_after_iter": 10**6,
                       "relax": 0.3}]:
        solver = CubicHeat(mesh=mesh, bc=heatplate_load,
                           assembly_mode=assembly_mode)
        other, _ = solve_nl(solver, xPhys, nonlinear, lin_solver=lin_solver)
        assert_allclose(other["T"], newton["T"], atol=1e-10)
    # linear limit
    linear, _ = solve_nl(CubicHeat(mesh=mesh, bc=heatplate_load, c=0.,
                                   assembly_mode=assembly_mode),
                         xPhys, lin_solver=lin_solver)
    reference, _ = solve(HeatEquation(mesh=mesh, bc=heatplate_load,
                                      assembly_mode=assembly_mode),
                         xPhys, lin_solver=lin_solver)
    assert_allclose(linear["T"], reference["T"], atol=1e-10)

def test_nonlinear_gradient():
    """
    Adjoint sensitivities of L = l^T T for the nonlinear problem against
    central finite differences (design enters conduction and the nonlinear
    reaction).
    """
    mesh = create_mesh(nelx=5, nely=4, nelz=None)
    solver = CubicHeat(mesh=mesh, bc=heatplate_load)
    rng = np.random.default_rng(1)
    xPhys = rng.uniform(0.3, 1., (solver.nel, 1))
    l = rng.uniform(-1., 1., (solver.ndof, 1))
    #
    def objective(xPhys):
        state, _ = solve_nl(solver, xPhys, {"max_iter": 40})
        return (l * state["T"]).sum()
    #
    state, parameters = solve_nl(solver, xPhys, {"max_iter": 40})
    adj = solver.adjoint(rhs=-l, state=state, parameters=parameters,
                         lin_solver_kw={"name": "scipy-direct"},
                         preconditioner_kw={"name": None})["adj_T"]
    dL = solver.sensitivity(state=state, parameters=parameters,
                            adjoint=adj)["dL_dxPhys"]
    h = 1e-6
    dL_fd = np.zeros(xPhys.shape)
    for i in np.arange(xPhys.shape[0]):
        xp, xm = xPhys.copy(), xPhys.copy()
        xp[i] += h
        xm[i] -= h
        dL_fd[i] = (objective(xp) - objective(xm)) / (2*h)
    assert_allclose(dL, dL_fd, rtol=1e-5, atol=1e-8)

def test_compare_indexing():
    """
    Solvers on the same mesh with identical edofMats share the arrays;
    different meshes or different edofMats (periodic boundary conditions)
    are left untouched.
    """
    mesh = create_mesh(nelx=4, nely=3, nelz=None)
    first = HeatEquation(mesh=mesh, bc=heatplate_2d)
    second = HeatEquation(mesh=mesh, bc=heatplate_2d)
    assert second.edofMats["T"] is not first.edofMats["T"]
    second._compare_indexing(first)
    assert second.edofMats["T"] is first.edofMats["T"]
    assert second.edofMat is first.edofMat
    # other mesh object
    third = HeatEquation(mesh=create_mesh(nelx=4, nely=3, nelz=None),
                         bc=heatplate_2d)
    third._compare_indexing(first)
    assert third.edofMats["T"] is not first.edofMats["T"]
    # periodic boundary conditions change the edofMat
    periodic = HeatEquation(mesh=mesh, bc=heatplate_2d, pbc=(True, False))
    periodic._compare_indexing(first)
    assert periodic.edofMats["T"] is not first.edofMats["T"]

def test_compare_discretizations():
    """
    Same mesh and element: identical edofMats for the same number of degrees
    of freedom per node, same node numbering otherwise. Other mesh objects
    or periodic boundary conditions give different edofMats.
    """
    mesh = create_mesh(nelx=4, nely=3, nelz=None)
    heat = HeatEquation(mesh=mesh, bc=heatplate_2d)
    T = heat.discretizations["T"]
    assert T == {"discretization": "fem", "mesh": mesh, "domain": None,
                 "element": ("lagrange", 1, "C0"), "numbering": {},
                 "ncomp": 1}
    assert compare_discretizations(T, T) == "identical"
    # vector field on the same mesh
    u = {**T, "ncomp": 2}
    assert compare_discretizations(T, u) == "nodes"
    # other mesh object with the same entries
    other = {**T, "mesh": create_mesh(nelx=4, nely=3, nelz=None)}
    assert compare_discretizations(T, other) == "none"
    # periodic boundary conditions
    periodic = HeatEquation(mesh=mesh, bc=heatplate_2d, pbc=(True, False))
    assert periodic.discretizations["T"]["numbering"] == \
           {"pbc": (True, False)}
    assert compare_discretizations(T, periodic.discretizations["T"]) == "none"
    # other element
    assert compare_discretizations(T, {**T, "element": ("lagrange", 2, "C0")}) \
           == "none"

@pytest.mark.parametrize('l, expected', [(1, [1., 1.]),
                                         (0.5, [0.5, 0.5]),
                                         ([1, 2], [1., 2.])])
def test_uniform_side_lengths(l, expected):
    """
    The uniform mesh stores the element side lengths as float array of
    length ndim, which the solver passes to the operators.
    """
    mesh = create_mesh(nelx=4, nely=3, nelz=None, l=l)
    assert mesh["l"].dtype == float
    assert_allclose(mesh["l"], expected)
    assert_allclose(mesh["cellVolume"], 12*np.prod(expected))
    assert HeatEquation(mesh=mesh, bc=heatplate_2d).l is mesh["l"]
