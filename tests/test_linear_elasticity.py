from typing import Any

import numpy as np
from numpy.testing import assert_allclose

import pytest

from topoptlab.fem_solvers.fem_solver import FEMSolver
from topoptlab.fem_solvers.linear_elasticity import LinearElasticity
from topoptlab.topology_opt.properties import evaluate_properties
from topoptlab.topology_opt.mesh import create_mesh
from topoptlab.material_interpolation import simp, ramp, ramp_dx, \
                                             heatexpcoeff_binary_iso
from topoptlab.example_bc.lin_elast import mbb_2d, mbb_3d, \
                                           cantilever_2d_twoloads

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

@pytest.mark.parametrize('material_kw, solver_kw',
                         [({"Young's modulus": 1., "Poisson's ratio": 0.3},
                           {}),
                          ({"Young's modulus": 1., "Poisson's ratio": 0.3},
                           {"body_forces_kw": {"strain_uniform": np.array([[1e-2, 0.],
                                                                           [0., 1e-2],
                                                                           [0., 5e-3]]),
                                               "density_coupled": np.array([0., -1e-2])}}),
                          ({"Young's modulus": 1., "Poisson's ratio": 0.3},
                           {"thermal_expansion": True,
                            "thermal_expansion_kw": {"thermal expansion tensor": np.eye(2)*1e-2,
                                                     "delta_T": 1.}}),
                          ({"Young's modulus": 1., "Poisson's ratio": 0.3},
                           {"thermal_expansion": True,
                            "thermal_expansion_kw": {"thermal expansion tensor": np.eye(2)*1e-2,
                                                     "delta_T": 1.},
                            "interpol_kw": {"E": {"func": ramp,
                                                  "func_dx": ramp_dx,
                                                  "penal": 3.}}}),
                          ({"stiffness tensor": np.array([[2., 0.5, 0.],
                                                          [0.5, 1., 0.],
                                                          [0., 0., 0.4]])},
                           {"thermal_expansion": True,
                            "thermal_expansion_kw": {"thermal expansion tensor": np.eye(2)*1e-2,
                                                     "delta_T": 1.}})])

def test_gradient(material_kw, solver_kw):
    """
    Check the adjoint sensitivities of L = sum_i l^T u_i (two load cases)
    with regard to xPhys against central finite differences for stiffness,
    uniform strain, body force and thermal expansion loads.
    """
    nelx, nely = 6, 5
    solver = LinearElasticity(mesh=create_mesh(nelx=nelx, nely=nely, nelz=None),
                              bc=cantilever_2d_twoloads,
                              material_kw=material_kw, **solver_kw).discretize()
    rng = np.random.default_rng(0)
    xPhys = rng.uniform(0.2, 1., (nelx*nely, 1))
    l = rng.uniform(-1., 1., (solver.ndof, 1))
    #
    def objective(xPhys):
        state, _ = solve(solver, xPhys)
        return (l * state["u"]).sum()
    #
    state, parameters = solve(solver, xPhys)
    adj = solver.adjoint(rhs=-np.tile(l, (1, 2)), state=state,
                         parameters=parameters,
                         lin_solver_kw={"name": "scipy-direct"},
                         preconditioner_kw={"name": None})["adj_u"]
    dL = solver.sensitivity(state=state, parameters=parameters,
                            adjoint=adj)["dL_dxPhys"]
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

def test_heatexpansion_follows_stiffness():
    """
    The Rosen-Hashin scaled thermal expansion property E_alpha is computed
    from the interpolated stiffness E, so it follows a user override of the
    stiffness interpolation.
    """
    nelx, nely = 6, 5
    xPhys = np.random.default_rng(1).uniform(0.2, 1., (nelx*nely, 1))
    E, nu = 1., 0.3
    Ks = E / (3.0 * (1.0 - 2.0 * nu))
    for func in [simp, ramp]:
        solver = LinearElasticity(mesh=create_mesh(nelx=nelx, nely=nely, nelz=None),
                                  bc=cantilever_2d_twoloads,
                                  material_kw={"Young's modulus": E,
                                               "Poisson's ratio": nu},
                                  thermal_expansion=True,
                                  thermal_expansion_kw={"thermal expansion tensor": np.eye(2)*1e-2,
                                                        "delta_T": 1.},
                                  interpol_kw={"E": {"func": func}}).discretize()
        props, _ = evaluate_properties(property_specs=solver.property_specs,
                                       xPhys=xPhys,
                                       default_props=solver.default_interpol_props)
        scale_C = func(xPhys=xPhys, eps=1e-9, penal=3.)
        assert_allclose(props["E"], scale_C)
        scale_a = heatexpcoeff_binary_iso(xPhys=xPhys, K=scale_C*Ks,
                                          Kmin=1e-9*Ks, Kmax=Ks,
                                          amin=0., amax=1.)
        assert_allclose(props["E_alpha"], scale_C*scale_a)

@pytest.mark.parametrize('ndim, bc',
                         [(2, mbb_2d),
                          (3, mbb_3d)])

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
        solver = LinearElasticity(mesh=create_mesh(nelx=nelx, nely=nely, nelz=nelz),
                                  bc=bc, assembly_mode=mode).discretize()
        state, _ = solve(solver, xPhys, lin_solver=lin_solver)
        fields.append(state["u"])
    assert_allclose(fields[0], fields[1], rtol=1e-8)

def test_driver():
    """
    MBB beam with the LinearElasticity solver in the new driver gives the
    same design as the old main.
    """
    from topoptlab.topology_opt.driver import main as main_new
    from topoptlab.topology_optimization import main as main_old
    #
    output_kw = {"file": None, "display": False, "export": False,
                 "write_log": False, "profile": False, "verbosity": 0,
                 "output_movie": False}
    common = {"nelx": 12, "nely": 4, "volfrac": 0.5, "rmin": 1.5, "ft": 1,
              "filter_mode": "matrix", "optimizer": "oc", "nouteriter": 10,
              "bcs": mbb_2d,
              "matinterpol_kw": {"eps": 1e-9, "penal": 3.}}
    _, _, xPhys_new, obj_new = main_new(problems=[LinearElasticity],
                                        output_kw=output_kw, **common)
    _, _, xPhys_old, obj_old = main_old(output_kw=output_kw, **common)
    assert_allclose(xPhys_new, xPhys_old, atol=1e-9)
    assert_allclose(obj_new, obj_old, rtol=1e-9)

def test_homogenization_solid():
    """
    Periodic unit cell under unit strains (pbc, strain_uniform, singlenode):
    the homogenized stiffness tensor of the solid cell is the stiffness
    tensor of the material, that of a random design lies below the Voigt
    bound.
    """
    from topoptlab.example_bc.lin_elast import singlenode
    from topoptlab.objectives import _homogenized_tensor_flux
    mesh = create_mesh(nelx=6, nely=5, nelz=None)
    solver = LinearElasticity(mesh=mesh, bc=singlenode, pbc=True,
                              body_forces_kw={"strain_uniform": np.eye(3)}).discretize()
    # imposed element displacements of eps_xx, eps_yy, gamma_xy
    xe = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])/2
    x, y, zero = xe[:, 0], xe[:, 1], np.zeros(4)
    u0 = np.column_stack([np.column_stack([x, zero]).ravel(),
                          np.column_stack([zero, y]).ravel(),
                          np.column_stack([y/2, x/2]).ravel()])
    rng = np.random.default_rng(0)
    for xPhys in [np.ones((30, 1)), rng.uniform(0.1, 1., (30, 1))]:
        state, parameters = solve(solver, xPhys)
        A = parameters["props"]["E"].ravel()
        CH = _homogenized_tensor_flux(u=state["u"], u0=u0,
                                      edofMat=solver.edofMat,
                                      KE=solver._KE0, A=A,
                                      cellVolume=mesh["cellVolume"],
                                      mask=np.ones((3, 3), dtype=bool))[0]
        if np.all(xPhys == 1.):
            assert_allclose(CH, solver.C[0], atol=1e-12)
        else:
            assert np.all(np.linalg.eigvalsh(A.mean()*solver.C[0] - CH) > 0)
