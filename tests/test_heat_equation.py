from typing import Any

import numpy as np
from numpy.testing import assert_allclose

import pytest

from topoptlab.fem_solvers.heat_equation import HeatEquation
from topoptlab.fem_solvers.fem_solver import FEMSolver
from topoptlab.topology_opt.properties import evaluate_properties
from topoptlab.topology_opt.mesh import create_mesh
from topoptlab.example_bc.heat_conduction import heatplate_2d, heatplate_3d

def twoloads_2d(nelx: int, nely: int, ndof: int,
                **kwargs: Any) -> tuple:
    """
    Heat plate with two load cases: constant source and point source.
    """
    u, f, fixed, free, springs = heatplate_2d(nelx=nelx, nely=nely, ndof=ndof)
    f = np.column_stack((f[:, 0], np.zeros(ndof)))
    f[ndof-1, 1] = -1.
    return np.zeros((ndof, 2)), f, fixed, free, springs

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

@pytest.mark.parametrize('material_kw, sources_kw',
                         [({"heat conductivity": 1.}, {}),
                          ({"heat conductivity x": 1.,
                            "heat conductivity y": 3.},
                           {"volumetric": 0.5}),
                          ({"heat conductivity tensor": np.array([[2., 0.5],
                                                                  [0.5, 1.]])},
                           {"volumetric": 1.}),
                          ({"heat conductivity tensor": np.array([[2., 0.5],
                                                                  [0.5, 1.]])},
                           {"gradient_uniform": np.eye(2)}),
                          ({"heat conductivity": 1.},
                           {"volumetric": 1., "gradient_uniform": np.eye(2)})])

def test_gradient(material_kw, sources_kw):
    """
    Check the adjoint sensitivities of L = sum_i l^T T_i (two load cases)
    with regard to xPhys against central finite differences.
    """
    nelx, nely = 6, 5
    solver = HeatEquation(mesh=create_mesh(nelx=nelx, nely=nely, nelz=None), bc=twoloads_2d,
                          material_kw=material_kw,
                          sources_kw=sources_kw).discretize()
    rng = np.random.default_rng(0)
    xPhys = rng.uniform(0.2, 1., (nelx*nely, 1))
    l = rng.uniform(-1., 1., (solver.ndof, 1))
    #
    def objective(xPhys):
        state, _ = solve(solver, xPhys)
        return (l * state["T"]).sum()
    #
    state, parameters = solve(solver, xPhys)
    adj = solver.adjoint(rhs=-np.tile(l, (1, 2)), state=state,
                         parameters=parameters,
                         lin_solver_kw={"name": "scipy-direct"},
                         preconditioner_kw={"name": None})["adj_T"]
    dL = solver.sensitivity(state=state, parameters=parameters,
                            adjoint=adj)["dL_dxPhys"]
    #
    h = 1e-6
    dL_fd = np.zeros(xPhys.shape)
    for i in np.arange(xPhys.shape[0]):
        xp, xm = xPhys.copy(), xPhys.copy()
        xp[i] += h
        xm[i] -= h
        dL_fd[i] = (objective(xp) - objective(xm)) / (2*h)
    #
    assert_allclose(dL, dL_fd, rtol=1e-5, atol=1e-8)

def noloads_2d(nelx: int, nely: int, ndof: int,
               **kwargs: Any) -> tuple:
    """
    Heat plate without loads and two load cases.
    """
    u, f, fixed, free, springs = heatplate_2d(nelx=nelx, nely=nely, ndof=ndof)
    return np.zeros((ndof, 2)), np.zeros((ndof, 2)), fixed, free, springs

def test_gradient_uniform():
    """
    The load of a uniform gradient is the assembly of lf_gradflux_aniso_2d
    (one column per load case) scaled by the interpolated conductivity.
    """
    from topoptlab.elements.poisson_2d import lf_gradflux_aniso_2d
    from topoptlab.material_interpolation import simp
    nelx, nely = 4, 3
    k = np.array([[2., 0.5], [0.3, 1.]])
    grad = np.array([[1., 0.], [0., 1.]])
    solver = HeatEquation(mesh=create_mesh(nelx=nelx, nely=nely, nelz=None),
                          bc=noloads_2d,
                          material_kw={"heat conductivity tensor": k},
                          sources_kw={"gradient_uniform": grad}).discretize()
    xPhys = np.random.default_rng(0).uniform(0.2, 1., (nelx*nely, 1))
    props, props_dx = evaluate_properties(property_specs=solver.property_specs,
                                          xPhys=xPhys,
                                          default_props=solver.default_interpol_props)
    system = solver.assemble({}, {"xPhys": xPhys, "props": props,
                                  "props_dx": props_dx},
                             {}, {"name": "scipy-direct"}, None)
    # reference by hand
    scale = simp(xPhys=xPhys[:, 0], eps=1e-9, penal=3.)
    f_ref = np.zeros((solver.ndof, 2))
    for j in range(2):
        fe = lf_gradflux_aniso_2d(grad=grad[:, j], k=k, l=np.ones(2))[:, 0]
        np.add.at(f_ref[:, j], solver.edofMat.flatten(),
                  (scale[:, None]*fe[None, :]).flatten())
    assert_allclose(system["f"], f_ref, atol=1e-14)

@pytest.mark.parametrize('ndim, bc',
                         [(2, heatplate_2d),
                          (3, heatplate_3d)])

def test_lower_assembly(ndim, bc):
    """
    Assembly of the lower triangle (cvxopt-cholmod) gives the same field as
    the full assembly (scipy-direct).
    """
    nelx, nely, nelz = 6, 5, 4
    nelz = nelz if ndim == 3 else None
    nel = int(np.prod([nelx, nely, nelz][:ndim]))
    xPhys = np.random.default_rng(2).uniform(0.2, 1., (nel, 1))
    fields = []
    for mode, lin_solver in [("full", "scipy-direct"),
                             ("lower", "cvxopt-cholmod")]:
        solver = HeatEquation(mesh=create_mesh(nelx=nelx, nely=nely, nelz=nelz),
                              bc=bc, assembly_mode=mode).discretize()
        state, _ = solve(solver, xPhys, lin_solver=lin_solver)
        fields.append(state["T"])
    assert_allclose(fields[0], fields[1], rtol=1e-8)

def test_driver():
    """
    Heat plate with the HeatEquation solver in the new driver gives the same
    design as the old main with lk_poisson_2d.
    """
    from topoptlab.topology_opt.driver import main as main_new
    from topoptlab.topology_optimization import main as main_old
    from topoptlab.elements.poisson_2d import lk_poisson_2d
    #
    output_kw = {"file": None, "display": False, "export": False,
                 "write_log": False, "profile": False, "verbosity": 0,
                 "output_movie": False}
    common = {"nelx": 10, "nely": 10, "volfrac": 0.4, "rmin": 1.2, "ft": 1,
              "filter_mode": "matrix", "optimizer": "oc", "nouteriter": 10,
              "bcs": heatplate_2d,
              "matinterpol_kw": {"eps": 1e-3, "penal": 3.}}
    _, _, xPhys_new, obj_new = main_new(problems=[HeatEquation],
                                        output_kw=output_kw, **common)
    _, _, xPhys_old, obj_old = main_old(lk=lk_poisson_2d,
                                        output_kw=output_kw, **common)
    assert_allclose(xPhys_new, xPhys_old, atol=1e-9)
    assert_allclose(obj_new, obj_old, rtol=1e-9)

def test_material_properties():
    """
    Density and heat capacity are parsed for transient / convection before
    the not yet implemented terms raise, the heat source is read from
    sources_kw and missing properties of active terms are reported.
    """
    material_kw = {"heat conductivity": 2., "density": 3.,
                   "heat capacity": 4.}
    solver = HeatEquation(mesh=create_mesh(nelx=4, nely=3, nelz=None), bc=heatplate_2d,
                          material_kw=material_kw,
                          sources_kw={"volumetric": 0.5}).discretize()
    assert solver.terms["source"][0]["kw"]["h"] == 0.5
    assert not hasattr(solver, "rho")
    for flag in ["transient", "convection"]:
        with pytest.raises(NotImplementedError):
            HeatEquation(mesh=create_mesh(nelx=4, nely=3, nelz=None), bc=heatplate_2d,
                         material_kw=material_kw, **{flag: True}).discretize()
    # missing property of an active term
    with pytest.raises(ValueError):
        HeatEquation(mesh=create_mesh(nelx=4, nely=3, nelz=None), bc=heatplate_2d,
                     material_kw={"heat conductivity": 2.}, transient=True).discretize()

@pytest.mark.parametrize("ndim, bc, assembly_mode, lin_solver",
                         [(2, twoloads_2d, "full", "scipy-direct"),
                          (2, twoloads_2d, "lower", "cvxopt-cholmod"),
                          (3, heatplate_3d, "full", "scipy-direct")])
def test_reactions_balance(ndim, bc, assembly_mode, lin_solver):
    """
    Heat balance: the rows of the conduction matrix sum to zero, so the
    loads at the Dirichlet nodes cancel all supplied heat (nodal loads and
    volumetric source), sum(r) = -sum(f), for each load case. The loads are
    zero at the free nodes.
    """
    mesh = create_mesh(nelx=5, nely=4, nelz=3 if ndim == 3 else None)
    solver = HeatEquation(mesh=mesh, bc=bc,
                          material_kw={"heat conductivity": 2.},
                          sources_kw={"volumetric": 0.3},
                          assembly_mode=assembly_mode).discretize()
    xPhys = np.random.default_rng(0).uniform(0.2, 1., (solver.nel, 1))
    props, props_dx = evaluate_properties(property_specs=solver.property_specs,
                                          xPhys=xPhys,
                                          default_props=solver.default_interpol_props)
    parameters = {"xPhys": xPhys, "props": props, "props_dx": props_dx}
    system = solver.assemble({}, parameters, {}, {"name": lin_solver}, None)
    state = solver.solve(system, {}, parameters, {}, {"name": lin_solver},
                         {"name": None}, None)
    loads = state["T_react"]
    assert "T_react" in solver.output_keys
    assert loads.shape == state["T"].shape
    assert_allclose(loads[solver.free], 0.)
    assert_allclose(loads.sum(axis=0), -system["f"].sum(axis=0))
    assert np.abs(loads).max() > 0.

def test_reactions_reference():
    """
    Loads with non-zero Dirichlet values and nodal Robin against the dense
    residual K u - f at the Dirichlet nodes.
    """
    def mixed(nelx, nely, ndof, **kwargs):
        u, f, fixed, free, _ = heatplate_2d(nelx=nelx, nely=nely, ndof=ndof)
        u = np.zeros((ndof, 1))
        u[fixed] = np.linspace(0., 1., fixed.size)[:, None]
        return {"u": u, "f": f, "fixed": fixed,
                "robin": {"dofs": np.arange(0, ndof, 4), "h": 0.5,
                          "u_ext": 2.}}
    solver = HeatEquation(mesh=create_mesh(nelx=6, nely=4, nelz=None),
                          bc=mixed).discretize()
    xPhys = np.random.default_rng(1).uniform(0.2, 1., (solver.nel, 1))
    state, _ = solve(solver, xPhys)
    #
    K = np.zeros((solver.ndof, solver.ndof))
    for e in range(solver.nel):
        K[np.ix_(solver.edofMat[e], solver.edofMat[e])] += solver._terms["Kes"][e]
    # Robin added by hand: K[i,i] += h, f[i] += h u_ext
    robin = np.arange(0, solver.ndof, 4)
    K[robin, robin] += 0.5
    f = solver.f.copy()
    f[robin] += 0.5 * 2.
    r = K @ state["T"] - f
    assert_allclose(state["T_react"][solver.fixed], r[solver.fixed],
                    atol=1e-12)
    assert_allclose(r[solver.free], 0., atol=1e-12)

def test_reactions_off():
    solver = HeatEquation(mesh=create_mesh(nelx=4, nely=3, nelz=None),
                          bc=heatplate_2d, calculate_reactions=False).discretize()
    state, _ = solve(solver, np.full((solver.nel, 1), 0.5))
    assert "T_react" not in state
    assert solver.output_keys == ("T",)

def _homogenize(solver: FEMSolver,
                xPhys: np.ndarray,
                CH0: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Solve the periodic unit cell with uniform gradient loads and evaluate the
    inverse homogenization objective.
    """
    from topoptlab.objectives import inverse_homogenization_flux_control
    from topoptlab.material_interpolation import simp, simp_dx
    state, _ = solve(solver, xPhys)
    # imposed element field u0 = x_e @ grad of the unit gradients
    xe = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])/2
    results = {}
    obj, dobj, _ = inverse_homogenization_flux_control(
                        u=state["T"], u0=xe@np.eye(2),
                        edofMat=solver.edofMat, KE=solver._KE0,
                        cellVolume=float(solver.nel), xPhys=xPhys,
                        matinterpol=simp, matinterpol_dx=simp_dx,
                        matinterpol_kw={"eps": 1e-9, "penal": 3.},
                        CH0=CH0, results=results, obj=0.)
    return obj, dobj, results["CH"]

@pytest.mark.filterwarnings("ignore:Untested")
def test_homogenization():
    """
    Periodic unit cell with uniform gradient loads: a homogeneous cell
    reproduces the conductivity tensor, a laminate the harmonic mean across
    and the arithmetic mean along the layers, and the sensitivities of the
    inverse homogenization objective match finite differences.
    """
    from topoptlab.example_bc.heat_conduction import singlenode
    from topoptlab.material_interpolation import simp
    nelx, nely = 6, 4
    k = np.array([[2., 0.5], [0.5, 1.]])
    mesh = create_mesh(nelx=nelx, nely=nely, nelz=None)
    sources_kw = {"gradient_uniform": np.eye(2)}
    # homogeneous anisotropic cell
    solver = HeatEquation(mesh=mesh, bc=singlenode, pbc=True,
                          material_kw={"heat conductivity tensor": k},
                          sources_kw=sources_kw).discretize()
    assert solver.ndof == solver.nel
    _, _, CH = _homogenize(solver, np.ones((solver.nel, 1)), np.eye(2))
    assert_allclose(CH, k, atol=1e-12)
    # laminate with layers normal to x
    solver = HeatEquation(mesh=mesh, bc=singlenode, pbc=True,
                          sources_kw=sources_kw).discretize()
    elx = np.repeat(np.arange(nelx), nely)
    xPhys = np.where(elx % 2 == 0, 1., 0.5)[:, None]
    _, _, CH = _homogenize(solver, xPhys, np.eye(2))
    a = simp(xPhys=np.array([[1.], [0.5]]), eps=1e-9, penal=3.)[:, 0]
    assert_allclose(CH, np.diag([2/(1/a).sum(), a.mean()]), atol=1e-12)
    # sensitivities of the objective through the solve
    xPhys = np.random.default_rng(0).uniform(0.2, 1., (solver.nel, 1))
    CH0 = np.array([[0.3, np.nan], [0.05, 0.2]])
    _, dobj, _ = _homogenize(solver, xPhys, CH0)
    h = 1e-6
    dobj_fd = np.zeros(solver.nel)
    for i in np.arange(solver.nel):
        xp, xm = xPhys.copy(), xPhys.copy()
        xp[i] += h
        xm[i] -= h
        dobj_fd[i] = (_homogenize(solver, xp, CH0)[0] - \
                      _homogenize(solver, xm, CH0)[0]) / (2*h)
    assert_allclose(dobj, dobj_fd, rtol=1e-5, atol=1e-10)
