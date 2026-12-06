# SPDX-License-Identifier: GPL-3.0-or-later
from typing import Any
from collections.abc import Callable

import numpy as np

from topoptlab.elements.check_functions import check_inputs
from topoptlab.elements.isoparam_mapping import invjacobian, \
                                                _collect_invjacobian

def gradient_matrix(xi: np.ndarray,
                    eta: None | np.ndarray,
                    zeta: None | np.ndarray,
                    xe: np.ndarray,
                    shape_functions_dxi: Callable | np.ndarray,
                    invjacobian: Callable | np.ndarray = invjacobian,
                    all_elems: bool = False,
                    return_detJ: bool = False,
                    check_fnc: Callable = check_inputs,
                    **kwargs: Any):
    """
    Return the matrix B_T to calculate the gradient of a scalar field T (e. g.
    temperature) from its nodal values T_e:

        grad(T) = B_T @ T_e

    Parameters
    ----------
    xi : np.ndarray
        x coordinate in the reference domain of shape (ncoords). Coordinates
        are assumed to be in the reference domain.
    eta : None or np.ndarray
        y coordinate in the reference domain of shape (ncoords). Coordinates
        are assumed to be in the reference domain.
    zeta : None or np.ndarray
        z coordinate in the reference domain of shape (ncoords). Coordinates
        are assumed to be in the reference domain.
    xe : np.ndarray
        coordinates of element nodes shape (nels,n_nodes,ndim). nels must be
        either 1, ncoords/4 or the same as ncoords. The two exceptions are if
        ncoords = 1 or all_elems is True.
        Please look at the definition/function of the shape function, then the
        node ordering is clear.
    shape_functions_dxi: callable
        function to calculate the gradient of the shape functions.
    invjacobian : callable or np.ndarray
        function to calculate the inverse jacobian for the isoparametric
        mapping.
    all_elems : bool
        if True, coordinates are evaluated for all elements. Useful for
        creating elements etc.
    return_detJ : bool
        if True, return determinant of jacobian.
    check_fnc : callable
        function that checks for type and shape consistency of the inputs.

    Returns
    -------
    B : np.ndarray, shape (ncoords,ndim,n_nodes) or (nels,ndim,n_nodes)
        gradient matrix.
    detJ : np.ndarray, shape (ncoords) or (nels)
           determinant of Jacobian.

    """
    #
    nel, n_nodes, ndim = xe.shape
    # check coordinates and node data for consistency
    xe,xi,eta,zeta = check_fnc(xi,eta,zeta,
                               ndim=ndim,
                               nnodes=n_nodes,
                               xe=xe,
                               all_elems=all_elems)
    # collect inverse jacobian
    invJ,detJ = _collect_invjacobian(xi=xi,
                                     eta=eta,
                                     xe=xe,
                                     shape_functions_dxi=shape_functions_dxi,
                                     invjacobian=invjacobian,
                                     zeta=zeta,
                                     return_detJ=return_detJ)
    # shape function derivatives in physical coordinates (...,n_nodes,ndim)
    gradN=shape_functions_dxi(xi=xi,eta=eta,zeta=zeta)@invJ.transpose((0,2,1))
    B = gradN.transpose((0,2,1))
    if not return_detJ:
        return B
    else:
        return B, detJ

def heat_flux(B: np.ndarray,
              T: np.ndarray,
              K: np.ndarray) -> np.ndarray:
    """
    Heat flux by Fourier's law

        q = - K @ grad(T) = - K @ B_T @ T_e

    where K is the (anisotropic) heat conductivity tensor and T_e the nodal
    temperatures of the element.

    Parameters
    ----------
    B : np.ndarray
        gradient matrix of shape (n,ndim,n_nodes) as returned by
        gradient_matrix.
    T : np.ndarray
        nodal temperatures of shape (n,n_nodes) or (n_nodes).
    K : np.ndarray
        heat conductivity tensor of shape (n,ndim,ndim) or (ndim,ndim).

    Returns
    -------
    q : np.ndarray
        heat flux of shape (n,ndim).
    """
    gradT = np.einsum("...ij,...j->...i", B, T)
    return -np.einsum("...ij,...j->...i", K, gradT)
