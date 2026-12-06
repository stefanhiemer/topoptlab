# SPDX-License-Identifier: GPL-3.0-or-later

from symfem.symbols import x,t
from symfem.functions import MatrixFunction

from topoptlab.symbolic.cell import base_cell
from topoptlab.symbolic.parametric_map import jacobian
from topoptlab.symbolic.matrix_utils import simplify_matrix, \
                                            generate_constMatrix, \
                                            integrate
from topoptlab.symbolic.strain_measures import small_strain_matrix

def stiffness_matrix(ndim : int,
                     c : None | MatrixFunction,
                     element_type : str ="Lagrange",
                     order : int = 1,
                     return_integrand : bool = False,
                     backend : str = "sympy") -> MatrixFunction:
    """
    Symbolically compute the stiffness matrix for linear elasticity.

    Parameters
    ----------
    ndim : int
        number of spatial dimensions. Must be between 1 and 3.
    c : None or symfem.functions.MatrixFunction
        stiffness tensor . if None, generic stiffness tensor is assumed.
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
    stiffness_matrix : symfem.functions.MatrixFunction
        symbolic stiffness matrix.

    """
    #
    vertices, nd_inds, ref, basis = base_cell(ndim=ndim,
                                              element_type=element_type,
                                              order=order)
    # anisotropic stiffness tensor or equivalent in Voigt notation 
    if c is None:
        c = generate_constMatrix(ncol=int((ndim**2 + ndim) /2),
                                 nrow=int((ndim**2 + ndim) /2),
                                 name="c")
    #
    b = small_strain_matrix(ndim=ndim,
                            nd_inds=nd_inds,
                            basis=basis,
                            isoparam_kws={"element_type": element_type,
                                          "order": order})
    # create full integral and multiply with determinant
    Jdet = jacobian(ndim=ndim, element_type=element_type, order=order,
                    return_J=False, return_inv=False, return_det=True)
    integrand = b.transpose()@c@b * Jdet
    if return_integrand:
        return integrand
    return simplify_matrix(integrate(M=integrand,
                                     domain=ref,
                                     variables=x,
                                     dummy_vars=t, 
                                     parallel=None, 
                                     symmetry=True,
                                     backend=backend), 
                           symmetry=True) #simplify_matrix( integrand.integral(ref,x,t) )

def strainforces(ndim : int,
                 c : None | MatrixFunction,
                 eps : None | MatrixFunction = None,
                 plane_stress : bool = False,
                 element_type : str = "Lagrange",
                 order : int = 1,
                 return_integrand : bool = False,
                 backend : str = "sympy") -> MatrixFunction:
    """
    Symbolically compute the nodal forces due to a uniform strain for a 
    linear elastic material.

    Parameters
    ----------
    ndim : int
        number of spatial dimensions. Must be between 1 and 3.
    c : None or symfem.functions.MatrixFunction
        stiffness tensor . if None, generic stiffness tensor is assumed.
    eps : None or symfem.functions.MatrixFunction
        strains in Voigt notation of shape ((ndim**2 + ndim)/2,1). May depend
        on the spatial coordinates. If None, a uniform strain is assumed and
        generated from symbols eps1, eps2, ...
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
        symbolic force vector.

    """
    #
    vertices, nd_inds, ref, basis  = base_cell(ndim=ndim,
                                               element_type=element_type,
                                               order=order)
    # anisotropic stiffness tensor or equivalent in Voigt notation
    if c is None:
        c = generate_constMatrix(ncol=int((ndim**2 + ndim) /2),
                                 nrow=int((ndim**2 + ndim) /2),
                                 name="c")
    # uniform strains
    if eps is None:
        eps = generate_constMatrix(ncol=1,nrow=int((ndim**2 + ndim) /2),
                                   name="eps")
    #
    b = small_strain_matrix(ndim=ndim,
                            nd_inds=nd_inds,
                            basis=basis,
                            isoparam_kws={"element_type": element_type,
                                          "order": order})
    # create full integral and multiply with determinant
    Jdet = jacobian(ndim=ndim, element_type=element_type, order=order,
                    return_J=False, return_inv=False, return_det=True)
    integrand = b.transpose()@c@eps * Jdet
    if return_integrand:
        return integrand
    return simplify_matrix(M=integrate(M=integrand,
                                       domain=ref,
                                       variables=x,
                                       dummy_vars=t,
                                       parallel=None,
                                       symmetry=False,
                                       backend=backend))

