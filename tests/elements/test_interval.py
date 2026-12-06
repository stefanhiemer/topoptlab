from numpy import array, ones
from numpy.testing import assert_allclose

import pytest

from topoptlab.elements.linear_interval import shape_functions_dxi, jacobian,\
                                               invjacobian, bmatrix
from topoptlab.elements.poisson import _lk_poisson, _lf_gradflux
from topoptlab.elements.poisson_1d import lk_poisson_1d, lf_gradflux_1d
from topoptlab.elements.linear_elasticity import _lk_linear_elast, _lf_strain
from topoptlab.elements.mass_scalar import _lm_mass as _lm_mass_scalar
from topoptlab.elements.mass_vector import _lm_mass as _lm_mass_vector
from topoptlab.elements.bodyforce import _lf_bodyforce
from topoptlab.elements.monomial_scalar import _lm_monomial
from topoptlab.elements.advection import _lk_advection
from topoptlab.elements.advection_1d import lk_advection_1d
from topoptlab.elements.intertia import lk_intertia
from topoptlab.elements.inertia_1d import lk_inertia_1d, lf_convective_1d
from topoptlab.elements.nonlinear_elasticity import _lk_nonlinear_elast
from topoptlab.elements.bar_1d import lk_bar_1d
from topoptlab.elements.linear_elasticity_1d import lk_linear_elast_1d, lf_strain_1d
from topoptlab.elements.mass_scalar_1d import lm_mass_1d as lm_mass_scalar_1d
from topoptlab.elements.mass_vector_1d import lm_mass_1d as lm_mass_vector_1d
from topoptlab.elements.monomial_scalar_1d import lm_cubic_1d
from topoptlab.elements.bodyforce_1d import lf_bodyforce_1d
from topoptlab.elements.screenedpoisson_1d import lk_screened_poisson_1d
from topoptlab.elements.heatexpansion_1d import fk_heatexp_1d
from topoptlab.elements.linear_interval import shape_functions
from topoptlab.fem import get_integrpoints
from topoptlab.elements.check_tangents import check_tangent_fd
from topoptlab.material_models.stvenant import stvenant_matmodel
from topoptlab.material_models.neohooke import neohookean_matmodel

# two elements of length 3 and 2
xe = array([[[1.],[4.]],
            [[0.],[2.]]])
l = array([3.,2.])
# cross section areas
A = array([0.5,2.])

def test_mapping():
    xi = array([-0.5,0.5])
    assert shape_functions_dxi(xi).shape == (2,2,1)
    assert shape_functions_dxi(0.).shape == (1,2,1)
    #
    J = jacobian(xi, xe=xe, all_elems=True)
    assert J.shape == (4,1,1)
    assert_allclose(J[:,0,0], [1.5,1.5,1.,1.])
    #
    Jinv, detJ = invjacobian(xi, xe=xe, all_elems=True, return_det=True)
    assert Jinv.shape == (4,1,1)
    assert_allclose(Jinv[:,0,0]*detJ, 1.)
    #
    B, detJ = bmatrix(xi=xi, xe=xe, all_elems=True, return_detJ=True)
    assert B.shape == (4,1,2)
    assert_allclose(B[:,0,1], 1/array([3.,3.,2.,2.]))
    assert_allclose(B.sum(axis=-1), 0.)
    return

@pytest.mark.parametrize('k', [1., 2.5])
def test_poisson_elast(k):
    ref = array([lk_bar_1d(E=k, A=_A, l=_l)[0] for _A,_l in zip(A,l)])
    assert_allclose(_lk_poisson(xe=xe, k=array([[k]]), t=A), ref)
    assert_allclose(_lk_linear_elast(xe=xe, c=array([[k]]), t=A), ref)
    # uniform strain
    assert_allclose(_lf_strain(xe=xe, eps=array([0.1]), c=array([[k]]), t=A)[:,:,0],
                    array([[-1.,1.],[-1.,1.]])*k*0.1*A[:,None])
    return

@pytest.mark.parametrize('k', [1., 2.5])
def test_poisson_1d(k):
    # analytical vs numerical stiffness matrix
    assert_allclose(lk_poisson_1d(k=k, A=A, l=l),
                    _lk_poisson(xe=xe, k=array([[k]]), t=A))
    # analytical vs numerical nodal fluxes of uniform gradient
    assert_allclose(lf_gradflux_1d(grad=0.1, k=k, A=A),
                    _lf_gradflux(xe=xe, grad=array([0.1]), k=array([[k]]),
                                 t=A))
    # nodal fluxes equal Ke @ phi_e for the linear field phi = 0.1*x
    assert_allclose(lf_gradflux_1d(grad=0.1, k=k, A=A),
                    lk_poisson_1d(k=k, A=A, l=l)@(0.1*xe))
    return

def test_mass_bodyforce():
    ref = array([_l/6*array([[2.,1.],[1.,2.]]) for _l in l])
    assert_allclose(_lm_mass_scalar(xe=xe, t=A), A[:,None,None]*ref)
    assert_allclose(_lm_mass_vector(xe=xe, t=A), A[:,None,None]*ref)
    assert_allclose(_lm_monomial(xe=xe, u=ones((2,2)), n=0), ref)
    assert_allclose(_lf_bodyforce(xe=xe, b=array([2.]), t=A)[:,:,0],
                    array([[_A*_l,_A*_l] for _A,_l in zip(A,l)]))
    # scalar thickness
    assert_allclose(_lm_mass_scalar(xe=xe, t=0.5), 0.5*ref)
    return

@pytest.mark.parametrize('p', [1., 2.5])
def test_analytical_1d(p):
    # mass matrices
    assert_allclose(lm_mass_scalar_1d(p=p, A=A, l=l),
                    p*_lm_mass_scalar(xe=xe, t=A))
    assert_allclose(lm_mass_vector_1d(p=p, A=A, l=l),
                    p*_lm_mass_vector(xe=xe, t=A))
    # cubic monomial
    u = array([[0.3,-1.2],[2.,0.5]])
    assert_allclose(lm_cubic_1d(u=u, p=p, A=A, l=l),
                    A[:,None,None]*_lm_monomial(xe=xe, u=u, n=3, p=p))
    # body force
    assert_allclose(lf_bodyforce_1d(b=p, A=A, l=l),
                    _lf_bodyforce(xe=xe, b=array([p]), t=A))
    # linear elasticity
    assert_allclose(lk_linear_elast_1d(E=p, A=A, l=l),
                    _lk_linear_elast(xe=xe, c=array([[p]]), t=A))
    assert_allclose(lf_strain_1d(eps=0.1, E=p, A=A),
                    _lf_strain(xe=xe, eps=array([0.1]), c=array([[p]]), t=A))
    # screened poisson
    assert_allclose(lk_screened_poisson_1d(k=p, A=A, l=l),
                    _lk_poisson(xe=xe, k=array([[p]]), t=A) + \
                    _lm_mass_scalar(xe=xe, t=A))
    return

@pytest.mark.parametrize('E, a', [(1., 0.1), (2.5, 0.3)])
def test_heatexp_1d(E, a):
    # reference by quadrature of int B^T E a N dx
    x, w = get_integrpoints(ndim=1, nq=2, method="gauss-legendre")
    B, detJ = bmatrix(xi=x[:,0], xe=xe, all_elems=True, return_detJ=True)
    B = B.reshape(2, w.shape[0], 1, 2)
    detJ = detJ.reshape(2, w.shape[0])
    N = shape_functions(xi=x[:,0])[None,:,None,:]
    ref = (w[None,:,None,None]*B.transpose(0,1,3,2)*E*a*N*\
           detJ[:,:,None,None]).sum(axis=1)*A[:,None,None]
    assert_allclose(fk_heatexp_1d(E=E, a=a, A=A), ref)
    # uniform temperature change equals uniform thermal strain a*DeltaT
    assert_allclose(fk_heatexp_1d(E=E, a=a, DeltaT=array([2.,2.]), A=A),
                    lf_strain_1d(eps=2*a, E=E, A=A))
    return

@pytest.mark.parametrize('v', [array([1.,2.]), array([-0.5,3.])])
def test_advection_inertia(v):
    for i in range(xe.shape[0]):
        assert_allclose(_lk_advection(xe=xe[i], ve=v[None]),
                        lk_advection_1d(v=v[:,None], l=l[i:i+1]))
        K, f = lk_intertia(xe=xe[i], ve=v[None])
        assert_allclose(K, lk_inertia_1d(v=v[:,None], l=l[i:i+1]))
        assert_allclose(f.ravel(), lf_convective_1d(v=v[:,None], l=l[i:i+1]).ravel())
    return

@pytest.mark.parametrize('material_model, material_constants',
                         [(stvenant_matmodel, {"c": array([[2.]])}),
                          (neohookean_matmodel, {"h": ones((2,1)),
                                                 "mu": ones((2,1))})])
def test_nonlinear(material_model, material_constants):
    errs = check_tangent_fd(Ke_fe = _lk_nonlinear_elast,
                            Ke_fe_args = {"xe": xe,
                                          "material_model": material_model,
                                          "material_constants": material_constants,
                                          "t": A},
                            u = array([[0.,0.3],[0.1,-0.2]]),
                            verbose=False)
    assert errs.max() < 1e-7
    # cross section scales tangent and internal force
    u = array([[0.,0.3],[0.1,-0.2]])
    K1, f1 = _lk_nonlinear_elast(xe=xe, ue=u, material_model=material_model,
                                 material_constants=material_constants)
    KA, fA = _lk_nonlinear_elast(xe=xe, ue=u, material_model=material_model,
                                 material_constants=material_constants, t=A)
    assert_allclose(KA, A[:,None,None]*K1)
    assert_allclose(fA, A[:,None]*f1)
    return
