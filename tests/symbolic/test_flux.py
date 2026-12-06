from sympy import simplify, symbols, Matrix

import pytest

from topoptlab.symbolic.cell import base_cell
from topoptlab.symbolic.parametric_map import jacobian
from topoptlab.symbolic.matrix_utils import generate_constMatrix
from topoptlab.symbolic.operators import aniso_laplacian
from topoptlab.symbolic.flux import gradfluxes

from symfem.functions import VectorFunction

@pytest.mark.parametrize('ndim,order', [(1,1), (2,1), (3,1), (2,2)])

def test_laplacian_consistency(ndim, order):
    # for g = B @ phi_e the integrand of the nodal fluxes must equal the
    # integrand of the anisotropic Laplacian times phi_e
    vertices, nd_inds, ref, basis = base_cell(ndim=ndim,
                                              element_type="Lagrange",
                                              order=order)
    K = generate_constMatrix(ncol=ndim, nrow=ndim, name="k", symmetric=True)
    #
    Jinv = jacobian(ndim=ndim, element_type="Lagrange", order=order,
                    return_J=False, return_inv=True, return_det=False)
    B = (VectorFunction(basis).grad(ndim)@Jinv.transpose()).transpose()
    phi = generate_constMatrix(ncol=1, nrow=len(basis), name="phi")
    grad = (B@phi).as_sympy()
    #
    f = gradfluxes(ndim=ndim, K=K, order=order,
                   return_integrand=True).as_sympy()
    g = symbols(" ".join([f"grad{i}" for i in range(1,ndim+1)]))
    g = g if isinstance(g, tuple) else (g,)
    f = f.subs({g[i]: grad[i] for i in range(ndim)})
    #
    L = aniso_laplacian(ndim=ndim, K=K, order=order,
                        return_integrand=True).as_sympy()
    assert simplify(f - L*phi.as_sympy()).is_zero_matrix
    return

@pytest.mark.parametrize('ndim', [1, 2])

def test_equilibrium(ndim):
    # nodal fluxes of a uniform gradient sum up to zero
    f = gradfluxes(ndim=ndim).as_sympy()
    assert f.shape == (2**ndim, 1)
    assert simplify(sum(f)) == 0
    return
