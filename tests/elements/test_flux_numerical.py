from numpy import array, einsum
from numpy.random import default_rng
from numpy.testing import assert_allclose

import pytest

from topoptlab.elements.flux import gradient_matrix, heat_flux
from topoptlab.elements.bilinear_quadrilateral import shape_functions_dxi as \
                                                      shape_functions_dxi_bilin
from topoptlab.elements.trilinear_hexahedron import shape_functions_dxi as \
                                                    shape_functions_dxi_trilin

# distorted elements: a linear field must be reproduced exactly
xe_2d = array([[[-1,-1],[1,-1],[1,1],[-1,1]],
               [[-2,-2.1],[2.1,-2],[2,2],[-2,2.3]]])
xe_3d = array([[[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],
               [[-2.1,-2,-2],[2.1,-2,-2],[2,2.1,-2],[-2,2,-2],
                [-2,-2,2],[2,-2,2.1],[2,2,2],[-2,2.1,2]]])

@pytest.mark.parametrize('xe,xi,eta,zeta,shape_functions_dxi',
                         [(xe_2d, 0.3, -0.4, None, shape_functions_dxi_bilin),
                          (xe_3d, 0.3, -0.4, 0.2, shape_functions_dxi_trilin)])

def test_linear_field(xe, xi, eta, zeta, shape_functions_dxi):
    #
    rng = default_rng(0)
    ndim = xe.shape[-1]
    a = rng.normal(size=ndim)
    # linear temperature field T = a.x + 1 at the nodes
    T = einsum("enj,j->en", xe, a) + 1.
    B = gradient_matrix(xi=xi, eta=eta, zeta=zeta, xe=xe,
                        shape_functions_dxi=shape_functions_dxi)
    assert B.shape == (xe.shape[0], ndim, xe.shape[1])
    gradT = einsum("eij,ej->ei", B, T)
    assert_allclose(gradT, a[None, :].repeat(xe.shape[0], axis=0))
    # heat flux
    K = rng.normal(size=(ndim, ndim))
    K = K@K.T
    assert_allclose(heat_flux(B=B, T=T, K=K), -(K@a)[None, :].repeat(xe.shape[0],
                                                                     axis=0))
    return
