# SPDX-License-Identifier: GPL-3.0-or-later
from symfem.symbols import x,t
from symfem.functions import VectorFunction, MatrixFunction

from topoptlab.symbolic.cell import base_cell
from topoptlab.symbolic.parametric_map import jacobian
from topoptlab.symbolic.matrix_utils import simplify_matrix, \
                                            generate_constMatrix, \
                                            integrate

def gradfluxes(ndim: int,
               K: None | MatrixFunction = None,
               g: None | MatrixFunction = None,
               element_type: str = "Lagrange",
               order: int = 1,
               return_integrand: bool = False,
               backend: str = "sympy") -> MatrixFunction:
    """
    Symbolically compute the nodal fluxes due to a uniform gradient g of a
    scalar field phi (e. g. temperature) for an anisotropic Laplacian operator
    (see topoptlab.symbolic.operators.aniso_laplacian)

        q_e = int B^T @ K @ g dOmega

    where B is the gradient matrix (nabla phi = B @ phi_e) and K the
    (anisotropic) conductivity tensor.

    Parameters
    ----------
    ndim : int
        number of spatial dimensions. Must be between 1 and 3.
    K : None or symfem.functions.MatrixFunction
        conductivity tensor of shape (ndim,ndim). If None, generated as
        symmetric matrix of symbols k11, k12, ...
    g : None or symfem.functions.MatrixFunction
        gradient of shape (ndim,1). May depend on the spatial coordinates. If
        None, a uniform gradient is assumed and generated from symbols
        grad1, grad2, ...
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
        symbolic nodal fluxes of shape (n_nodes,1).
    """
    #
    vertices, nd_inds, ref, basis = base_cell(ndim=ndim,
                                              element_type=element_type,
                                              order=order)
    # anisotropic heat conductivity or equivalent material property
    if K is None:
        K = generate_constMatrix(ncol=ndim, nrow=ndim,
                                 name="k",
                                 symmetric=True)
    # uniform gradient
    if g is None:
        g = generate_constMatrix(ncol=1, nrow=ndim, name="grad")
    #
    Jinv, Jdet = jacobian(ndim=ndim,
                          element_type=element_type,
                          order=order,
                          return_J=False,
                          return_inv=True,
                          return_det=True)
    # gradient of shape functions in physical coordinates (n_nodes,ndim)
    gradN = VectorFunction(basis).grad(ndim)@Jinv.transpose()
    #
    integrand = gradN@K@g * Jdet
    if return_integrand:
        return integrand
    return simplify_matrix(integrate(M=integrand,
                                     domain=ref,
                                     variables=x,
                                     dummy_vars=t,
                                     parallel=None,
                                     symmetry=False,
                                     backend=backend))
