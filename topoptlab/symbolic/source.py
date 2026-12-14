# SPDX-License-Identifier: GPL-3.0-or-later

from symfem.symbols import x,t
from symfem.functions import ScalarFunction, MatrixFunction

from topoptlab.symbolic.cell import base_cell
from topoptlab.symbolic.shapefunction_matrix import shape_function_matrix
from topoptlab.symbolic.parametric_map import jacobian
from topoptlab.symbolic.matrix_utils import simplify_matrix, \
                                            generate_constMatrix, \
                                            integrate

def source(ndim : int,
           volume_source : None | ScalarFunction = None,
           element_type : str = "Lagrange",
           order : int = 1,
           return_integrand : bool = False,
           backend : str = "sympy") -> MatrixFunction:
    """
    Symbolically compute the element vector of a volumetric source h of a
    scalar field (e. g. a heat source)

        f_e = int N^T h dOmega

    where N are the shape functions.

    Parameters
    ----------
    ndim : int
        number of spatial dimensions. Must be between 1 and 3.
    volume_source : None or symfem.functions.ScalarFunction
        source strength h of shape (1,1). May depend on the spatial
        coordinates x, which are the coordinates of the reference element.
        If None, a constant source is generated from the symbol b1.
    element_type : str
        type of element.
    order : int
        order of element.
    return_integrand : bool
        if True, return the integrand (including the determinant of the
        jacobian) without integrating it over the element.
    backend : str
        integration backend, either "sympy" or "symint". See
        topoptlab.symbolic.scalar_utils.integrate_expression.

    Returns
    -------
    fe : symfem.functions.MatrixFunction
        symbolic source vector of shape (n_nodes,1).

    """
    #
    vertices, nd_inds, ref, basis  = base_cell(ndim=ndim,
                                               element_type=element_type,
                                               order=order)
    #
    if volume_source is None:
        volume_source = generate_constMatrix(ncol=1,nrow=1,name="b")
    #
    N = shape_function_matrix(basis=basis, nedof=1, mode="col")
    # get shape functions as a column vector/matrix and multiply with
    # determinant of jacobian of isoparametric mapping
    Jdet = jacobian(ndim=ndim, element_type=element_type, order=order,
                    return_J=False, return_inv=False, return_det=True)
    integrand = N@volume_source*Jdet
    if return_integrand:
        return integrand
    return simplify_matrix(integrate(M=integrand,
                                     domain=ref,
                                     variables=x,
                                     dummy_vars=t, 
                                     parallel=None, 
                                     symmetry=False,
                                     backend=backend))