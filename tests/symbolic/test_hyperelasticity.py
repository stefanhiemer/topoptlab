from symfem.functions import MatrixFunction

import pytest

from topoptlab.symbolic.hyperelasticity import calculate_2pk
from topoptlab.symbolic.matrix_utils import generate_constMatrix, eye
from topoptlab.symbolic.stvenant import stvenant_engdensity, stress_2pk, \
                                        stress_1pk, stvenant_cauchy
from topoptlab.symbolic.neohookean import neohookean_engdensity
from topoptlab.symbolic.tensor_invariants import main_invariants

@pytest.mark.parametrize('ndim',
                         [(1) ])

def test_stvenant_engdensity(ndim):
    #
    eng=stvenant_engdensity(ndim=ndim)
    #
    assert calculate_2pk(eng_density=eng,E=None,ndim=ndim)==stress_2pk(E=None,c=None,ndim=ndim)
    return

@pytest.mark.parametrize('ndim', [1, 2, 3])

def test_stvenant_infer_ndim(ndim):
    """
    The number of spatial dimensions is taken from F (or c), not from the
    default of the ndim argument.
    """
    nvoigt = int(ndim*(ndim+1)/2)
    F = generate_constMatrix(ncol=ndim, nrow=ndim, name="F")
    c = generate_constMatrix(ncol=nvoigt, nrow=nvoigt, name="c",
                             symmetric=True)
    stvenant_engdensity(F=F)
    stvenant_engdensity(c=c, ndim=None)
    assert stress_2pk(F=F).shape == (nvoigt, 1)
    assert stress_1pk(F=F).shape == (ndim, ndim)
    assert stvenant_cauchy(F=F, c=c).shape == (ndim, ndim)
    return

@pytest.mark.parametrize('ndim', [1, 2, 3])

def test_neohookean_reference(ndim):
    """
    Energy density of the Neo-Hookean material vanishes in the reference
    configuration.
    """
    assert neohookean_engdensity(F=eye(ndim)).as_sympy().simplify() == 0
    return

@pytest.mark.parametrize('A, sol',
                         [([[2, 0], [0, 3]], (5, 13)),
                          ([[2, 0, 0], [0, 3, 0], [0, 0, 4]], (9, 29, 99))])

def test_main_invariants(A, sol):
    """
    Main invariants J_k = tr(A^k).
    """
    assert tuple(J.as_sympy() if hasattr(J, "as_sympy") else J \
                 for J in main_invariants(MatrixFunction(A))) == sol
    return
