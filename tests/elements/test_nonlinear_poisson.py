import numpy as np
from numpy.testing import assert_allclose

import pytest

from topoptlab.elements.poisson import _lk_poisson, _lk_nonlinear_poisson

def linear_conductivity(phi, k0, a):
    """
    Anisotropic conductivity depending linearly on the field

        k(phi) = k0 (1 + a phi) .
    """
    k = (1. + a*phi)[:,:,None,None] * k0[None,None,:,:]
    dk = np.broadcast_to(a * k0[None,None,:,:], k.shape)
    return k, dk

def element(ndim, rng):
    """
    Two distorted elements of dimension ndim, random field and anisotropic
    reference conductivity.
    """
    ref = {1: np.array([[-1.],[1.]]),
           2: np.array([[-1,-1],[1,-1],[1,1],[-1,1]], dtype=float),
           3: np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                        [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], dtype=float)}[ndim]
    xe = ref[None] + 0.1*rng.uniform(-1, 1, (2,) + ref.shape)
    Te = rng.uniform(-1, 1, (2, ref.shape[0]))
    A = rng.uniform(-0.5, 0.5, (ndim, ndim))
    k0 = np.eye(ndim) + A @ A.T
    return xe, Te, k0

@pytest.mark.parametrize('ndim', [1, 2, 3])
def test_linear_limit(ndim):
    """
    Constant conductivity: Newton and Picard give the linear element matrix
    and fe = Ke Te.
    """
    xe, Te, k0 = element(ndim, np.random.default_rng(0))
    Ke_lin = _lk_poisson(xe=xe, k=k0)
    for linearization in ["newton", "picard"]:
        Ke, fe = _lk_nonlinear_poisson(xe=xe, Te=Te,
                                       conductivity_model=linear_conductivity,
                                       conductivity_constants={"k0": k0, "a": 0.},
                                       linearization=linearization)
        assert_allclose(Ke, Ke_lin, atol=1e-12)
        assert_allclose(fe, np.einsum("eab,eb->ea", Ke_lin, Te), atol=1e-12)

@pytest.mark.parametrize('ndim', [1, 2, 3])
def test_tangent(ndim):
    """
    Newton matrix is the derivative of the internal force (central finite
    differences), the Picard matrix is the secant: Ke Te = fe.
    """
    xe, Te, k0 = element(ndim, np.random.default_rng(1))
    kw = {"xe": xe, "conductivity_model": linear_conductivity,
          "conductivity_constants": {"k0": k0, "a": 0.7}}
    Ke, fe = _lk_nonlinear_poisson(Te=Te, linearization="newton", **kw)
    h = 1e-6
    Ke_fd = np.zeros(Ke.shape)
    for b in np.arange(Te.shape[1]):
        Tp, Tm = Te.copy(), Te.copy()
        Tp[:, b] += h
        Tm[:, b] -= h
        Ke_fd[:, :, b] = (_lk_nonlinear_poisson(Te=Tp, **kw)[1] - \
                          _lk_nonlinear_poisson(Te=Tm, **kw)[1]) / (2*h)
    assert_allclose(Ke, Ke_fd, atol=1e-8)
    assert not np.allclose(Ke, Ke.transpose(0, 2, 1))
    Ks, fs = _lk_nonlinear_poisson(Te=Te, linearization="picard", **kw)
    assert_allclose(fs, fe)
    assert_allclose(np.einsum("eab,eb->ea", Ks, Te), fe, atol=1e-12)
