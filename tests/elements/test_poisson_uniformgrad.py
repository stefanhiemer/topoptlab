from numpy import array,stack,eye,tan,pi
from numpy.testing import assert_almost_equal

import pytest

from topoptlab.elements.poisson import _lf_gradflux, _lk_poisson
from topoptlab.elements.poisson_2d import lf_gradflux_2d, lf_gradflux_aniso_2d
from topoptlab.elements.poisson_3d import lf_gradflux_3d, lf_gradflux_aniso_3d

xe2d = array([[-1,-1],[1,-1],[1,1],[-1,1]])
xe3d = array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
              [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])

@pytest.mark.parametrize('grad, ks, nel, l, g',
                         [(array([1.,0.]),[1.],1,2.,0.),
                          (array([1.,2.]),[1.,2.],2,1.5,0.2),
                          (array([-1.,0.5]),[1.,2.],2,3.,-0.1)])

def test_isotrop_2d(grad,ks,nel,l,g):
    # affine deform box
    R = eye(2)
    R[0,1] = tan(g)
    S = eye(2)*l/2
    xe = stack([xe2d]*nel)@(R@S).T
    #
    fes = stack([lf_gradflux_2d(grad=grad,k=k,l=array([l,l]),g=array([g])) \
                 for k in ks])
    #
    ks = array(ks)[:,None,None]*eye(2)[None,:,:]
    assert_almost_equal(_lf_gradflux(xe=xe,grad=grad,k=ks),
                        fes)
    return

@pytest.mark.parametrize('grad, ks, nel, l, g',
                         [(array([1.,0.]),array([[1,2],[0.5,1]]),1,2.,0.),
                          (array([1.,1.]),stack([array([[1,2],[2,1]]),
                                                 array([[2,3],[1,2]])]),
                           2,1.2,0.2),
                          (array([0.3,-2.]),stack([array([[1,2],[2,1]]),
                                                   array([[2,3],[1,2]])]),
                           2,2.4,-0.5)])

def test_anisotrop_2d(grad,ks,nel,l,g):
    # affine deform box
    R = eye(2)
    R[0,1] = tan(g)
    S = eye(2)*l/2
    xe = stack([xe2d]*nel)@(R@S).T
    #
    if len(ks.shape) == 2:
        fes = lf_gradflux_aniso_2d(grad=grad,k=ks,
                                   l=array([l,l]),g=array([g]))[None,:,:]
    else:
        fes = stack([lf_gradflux_aniso_2d(grad=grad,k=k,
                                          l=array([l,l]),g=array([g])) \
                     for k in ks])
    #
    assert_almost_equal(_lf_gradflux(xe=xe,grad=grad,k=ks),
                        fes)
    return

@pytest.mark.parametrize('grad, ks, nel, l, g',
                         [(array([1.,0.,0.]),[1.],1,1.2,0.),
                          (array([1.,2.,-1.]),[1.5,2.],2,1.2,0.1),
                          (array([0.,0.,1.]),[1.3,2.],2,2.,-0.2)])

def test_isotrop_3d(grad,ks,nel,l,g):
    # affine deform box
    R = eye(3)
    R[0,1] = tan(g)
    R[0,2] = tan(g)
    S = eye(3)*l/2
    xe = stack([xe3d]*nel)@(R@S).T
    #
    fes = stack([lf_gradflux_3d(grad=grad,k=k,
                                l=array([l,l,l]),g=array([g,g])) \
                 for k in ks])
    #
    ks = array(ks)[:,None,None]*eye(3)[None,:,:]
    assert_almost_equal(_lf_gradflux(xe=xe,grad=grad,k=ks),
                        fes)
    return

@pytest.mark.parametrize('grad, ks, nel, l, g',
                         [(array([1.,0.,0.]),array([[1,2,0],[2,1,0],[0,0,1]]),
                           1,1.2,1.),
                          (array([1.,2.,3.]),
                           stack([array([[1,2,0],[2,1,0],[0,0,1]]),
                                  array([[1,2,3],[0.5,1,0],[1,0,1]])]),
                           2,2.,pi/4),
                          (array([-1.,0.,2.]),
                           stack([array([[1,2,0],[2,1,0],[0,0,1]]),
                                  array([[1,2,3],[0.5,1,0],[1,0,1]])]),
                           2,1.5,pi/3)])

def test_anisotrop_3d(grad,ks,nel,l,g):
    # affine deform box
    R = eye(3)
    R[0,1] = tan(g)
    R[0,2] = tan(g)
    S = eye(3)*l/2
    xe = stack([xe3d]*nel)@(R@S).T
    #
    if len(ks.shape) == 2:
        fes = lf_gradflux_aniso_3d(grad=grad,k=ks,
                                   l=array([l,l,l]),g=array([g,g]))[None,:,:]
    else:
        fes = stack([lf_gradflux_aniso_3d(grad=grad,k=k,
                                          l=array([l,l,l]),g=array([g,g])) \
                     for k in ks])
    #
    assert_almost_equal(_lf_gradflux(xe=xe,grad=grad,k=ks),
                        fes)
    return

@pytest.mark.parametrize('xe',
                         [(array([[[-1,-1],[1,-1],[1,1],[-1,1]],
                                  [[-2,-2.1],[2.1,-2],[2,2],[-2,2]]])),
                          array([[[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                                  [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],
                                 [[-2.1,-2,-2],[2.1,-2,-2],[2,2.1,-2],[-2,2,-2],
                                  [-2,-2,2],[2,-2,2.1],[2,2,2],[-2,2.1,2]]])])

def test_linear_field(xe):
    # a uniform gradient equals the nodal values of a linear field, so
    # the nodal fluxes must equal Ke @ phi_e
    nel, n_nodes, ndim = xe.shape
    k = stack([ eye(ndim)*(i+1) for i in range(nel)] )
    grad = array([1., -2., 0.5])[:ndim]
    phi = xe@grad
    #
    Ke = _lk_poisson(xe=xe,k=k)
    assert_almost_equal(_lf_gradflux(xe=xe,grad=grad,k=k),
                        Ke@phi[:,:,None])
    return
