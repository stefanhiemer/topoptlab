from numpy import array,eye,tan,pi
from numpy.random import default_rng
from numpy.testing import assert_almost_equal

import pytest

from topoptlab.elements.intertia import lk_intertia
from topoptlab.elements.inertia_2d import lk_inertia_2d, lf_convective_2d

@pytest.mark.parametrize('nel, l, g',
                         [(1, 2., 0.),
                          (2, 1.3, 0.4),
                          (3, 0.7, -0.3)])

def test_inertia_2d(nel,l,g):
    # affine deform box
    R = eye(2)
    R[0,1] = tan(g)
    S = eye(2)*l/2
    xe = array([[-1,-1],[1,-1],[1,1],[-1,1]])@(R@S).T
    xe = array([xe]*nel)
    # nodal velocities, shape (nels,8)
    v = default_rng(0).normal(size=(nel,8))
    #
    Ke, fe = lk_intertia(xe=xe, ve=v)
    assert_almost_equal(lk_inertia_2d(v=v.T, l=array([l,l]), g=array([g])),
                        Ke)
    assert_almost_equal(lf_convective_2d(v=v.T, l=array([l,l]),
                                         g=array([g]))[:,:,0],
                        fe.reshape(nel,8))
    return

from topoptlab.elements.inertia_3d import lk_inertia_3d, lf_convective_3d

@pytest.mark.parametrize('nel, l, g',
                         [(1, 2., 0.),
                          (2, 1.2, pi/4),
                          (3, 0.8, -0.3)])

def test_inertia_3d(nel,l,g):
    # affine deform box
    R = eye(3)
    R[0,1] = tan(g)
    R[0,2] = tan(g)
    S = eye(3)*l/2
    xe = array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])@(R@S).T
    xe = array([xe]*nel)
    # nodal velocities, shape (nels,24)
    v = default_rng(1).normal(size=(nel,24))
    #
    Ke, fe = lk_intertia(xe=xe, ve=v)
    assert_almost_equal(lk_inertia_3d(v=v.T, l=array([l,l,l]),
                                      g=array([g,g])),
                        Ke)
    assert_almost_equal(lf_convective_3d(v=v.T, l=array([l,l,l]),
                                         g=array([g,g]))[:,:,0],
                        fe.reshape(nel,24))
    return
