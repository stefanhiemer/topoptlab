import numpy as np
from numpy.testing import assert_allclose
from scipy.sparse import csc_array, random_array, tril

import pytest

from topoptlab.fem_solvers.bc_routines import apply_bc, convert_matrix, \
                                              split_dirichlet, nodal_robin, \
                                              canonicalize_bc
from topoptlab.fem_solvers.fem_solver import FEMSolver
from topoptlab.fem_solvers.linear_elasticity import LinearElasticity
from topoptlab.topology_opt.mesh import create_mesh
from topoptlab.topology_opt.properties import evaluate_properties
from topoptlab.example_bc.lin_elast import forceinverter_2d

def _system(n: int = 30, nfixed: int = 8, seed: int = 0) -> tuple:
    rng = np.random.default_rng(seed)
    A = random_array((n, n), density=0.2, rng=rng).toarray()
    A = A + A.T + n*np.eye(n)
    fixed = np.sort(rng.choice(n, nfixed, replace=False))
    free = np.setdiff1d(np.arange(n), fixed)
    return A, free, fixed, rng

@pytest.mark.parametrize("storage", ["full", "lower"])
def test_split_dirichlet(storage: str) -> None:
    A, free, fixed, _ = _system()
    K = csc_array(A) if storage == "full" else csc_array(tril(csc_array(A)))
    blocks = split_dirichlet(K=K, free=free, fixed=fixed,
                             blocks=("ff", "fd", "df", "dd"),
                             storage=storage)
    inds = {"f": free, "d": fixed}
    for b in ("fd", "df", "dd"):
        assert_allclose(blocks[b].toarray(),
                        A[np.ix_(inds[b[0]], inds[b[1]])])
    ff = A[np.ix_(free, free)]
    assert_allclose(blocks["ff"].toarray(),
                    ff if storage == "full" else np.tril(ff))

def test_reactions() -> None:
    A, free, fixed, rng = _system()
    blocks = split_dirichlet(K=csc_array(A), free=free, fixed=fixed,
                             blocks=("ff", "fd", "df", "dd"))
    u_d, f = rng.random(fixed.shape[0]), rng.random(A.shape[0])
    u = np.zeros(A.shape[0])
    u[fixed] = u_d
    u[free] = np.linalg.solve(blocks["ff"].toarray(),
                              f[free] - blocks["fd"] @ u_d)
    r_d = blocks["df"] @ u[free] + blocks["dd"] @ u_d - f[fixed]
    assert_allclose((A @ u - f)[free], 0., atol=1e-12)
    assert_allclose((A @ u - f)[fixed], r_d)

@pytest.mark.parametrize("solver", ["scipy-direct", "cvxopt-cholmod"])
def test_apply_bc(solver: str) -> None:
    """
    split_dirichlet + convert_matrix give the same matrix as apply_bc.
    """
    from cvxopt import matrix
    A, free, fixed, _ = _system()
    K = csc_array(A)
    old = apply_bc(K=K, solver=solver, free=free, fixed=fixed)
    new = convert_matrix(K=split_dirichlet(K=K, free=free,
                                           fixed=fixed)["ff"],
                         solver=solver)
    if "cvxopt" in solver:
        old, new = np.array(matrix(old)), np.array(matrix(new))
    else:
        old, new = old.toarray(), new.toarray()
    assert_allclose(old, new)

def test_nodal_robin() -> None:
    """
    Diagonal entries and rhs, dofs listed twice are summed.
    """
    dofs = np.array([0, 3, 3])
    h = np.array([1., 2., 3.])
    u_ext = np.array([[1., 2.], [0.5, 1.], [1., 0.]])
    R, r = nodal_robin(dofs=dofs, h=h, u_ext=u_ext, ndof=5)
    assert_allclose(R.toarray(), np.diag([1., 0., 0., 5., 0.]))
    assert_allclose(r, [[1., 2.], [0., 0.], [0., 0.], [4., 2.], [0., 0.]])

def test_canonicalize_bc() -> None:
    """
    Defaults, legacy tuple, springs merged into Robin, broadcasting of load
    cases.
    """
    ndof = 6
    b = canonicalize_bc({"fixed": [4, 1, 1]}, ndof=ndof)
    assert_allclose(b["fixed"], [1, 4])
    assert_allclose(b["free"], [0, 2, 3, 5])
    assert b["u"].shape == b["f"].shape == (ndof, 1)
    assert b["robin"] is None
    # legacy tuple with springs = dict with robin without u_ext
    f = np.zeros((ndof, 2))
    f[0] = [1., -1.]
    tup = canonicalize_bc((np.zeros((ndof, 1)), f, np.array([5]),
                           np.arange(5), [np.array([0, 3]), np.array([.1, .2])]),
                          ndof=ndof)
    dic = canonicalize_bc({"f": f, "fixed": [5],
                           "robin": {"dofs": [0, 3], "h": [.1, .2]}},
                          ndof=ndof)
    for key in ("u", "f", "fixed", "free"):
        assert_allclose(tup[key], dic[key])
    for key in ("dofs", "h", "u_ext"):
        assert_allclose(tup["robin"][key], dic["robin"][key])
    assert tup["u"].shape == (ndof, 2)
    assert tup["robin"]["u_ext"].shape == (2, 2)
    assert_allclose(tup["robin"]["u_ext"], 0.)
    # scalar h, 1D u_ext, springs and robin together
    b = canonicalize_bc({"robin": {"dofs": [1, 2], "h": 3., "u_ext": [1., 2.]},
                         "springs": [[0], [5.]]}, ndof=ndof)
    assert_allclose(b["robin"]["dofs"], [0, 1, 2])
    assert_allclose(b["robin"]["h"], [5., 3., 3.])
    assert_allclose(b["robin"]["u_ext"], [[0.], [1.], [2.]])

@pytest.mark.parametrize("bc",
                         [{"fixd": [0]},
                          {"fixed": [0], "free": [0, 1, 2, 3, 4, 5]},
                          {"fixed": [0], "free": [1, 2]},
                          {"u": np.zeros((5, 1))},
                          {"f": np.zeros((6, 2)), "u": np.zeros((6, 3))}])
def test_canonicalize_bc_errors(bc) -> None:
    with pytest.raises(ValueError):
        canonicalize_bc(bc, ndof=6)

def _solve(solver: FEMSolver, xPhys: np.ndarray,
           lin_solver: str = "scipy-direct") -> dict:
    props, props_dx = evaluate_properties(
                        property_specs=solver.property_specs,
                        xPhys=xPhys,
                        default_props=solver.default_interpol_props)
    parameters = {"xPhys": xPhys, "props": props, "props_dx": props_dx}
    system = solver.assemble({}, parameters, {}, {"name": lin_solver}, None)
    return solver.solve(system, {}, parameters, {}, {"name": lin_solver},
                        {"name": None}, None)

def test_springs_as_robin() -> None:
    """
    Legacy springs in the tuple give the same displacements as "robin"
    without u_ext in the dict.
    """
    def as_dict(nelx, nely, ndof, **kwargs):
        u, f, fixed, free, springs = forceinverter_2d(nelx=nelx, nely=nely,
                                                      ndof=ndof)
        return {"u": u, "f": f, "fixed": fixed, "free": free,
                "robin": {"dofs": springs[0], "h": springs[1]}}
    material_kw = {"Young's modulus": 1., "Poisson's ratio": 0.3}
    xPhys = np.random.default_rng(0).uniform(0.1, 1., (8*5, 1))
    states = [_solve(LinearElasticity(mesh=create_mesh(nelx=8, nely=5,
                                                       nelz=None),
                                      bc=bc, material_kw=material_kw).discretize(),
                     xPhys)["u"] for bc in (forceinverter_2d, as_dict)]
    assert_allclose(states[0], states[1])
    assert np.abs(states[0]).max() > 0.

