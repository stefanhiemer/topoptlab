# SPDX-License-Identifier: GPL-3.0-or-later
from typing import Any
from collections.abc import Callable

import numpy as np

from topoptlab.fem import get_integrpoints

def _lk_poisson(xe: np.ndarray,
                k: np.ndarray,
                quadr_method: str = "gauss-legendre",
                t: np.ndarray = np.array([1.]),
                nquad: int = 2,
                shape_functions_dxi: None | Callable = None,
                invjacobian: None | Callable = None,
                **kwargs: Any) -> np.ndarray:
    """
    Create element stiffness matrix for a Laplacian operator 
    
        grad dot (k dot phi)

    of scalar field phi with linear elements.
    
    Parameters
    ----------
    xe : np.ndarray, shape (nels,n_nodes,ndim)
        coordinates of element nodes. Please look at the
        definition/function of the shape function, then the node ordering is
        clear.
    k : np.ndarray, shape (nels,ndim,ndim) or (ndim,ndim)
        conductivity tensor or something equivalent.
    quadr_method: str or callable
        name of quadrature method or function/callable that returns coordinates of
        quadrature points and weights. Check function get_integrpoints for
        available options.
    t : np.ndarray of shape (nels) or (1)
        thickness of element in 2D or cross section area in 1D. Ignored
        in 3D.
    nquad : int
        number of quadrature points
    shape_functions_dxi : callable or None
        function to calculate the gradient of the shape functions. If None,
        bilinear quadrilateral or trilinear hexahedral elements are assumed (ndim=2/3).
    invjacobian : callable or None
        function to calculate the inverse jacobian for the isoparametric
        mapping. If None, bilinear quadrilateral or trilinear hexahedral 
        elements are assumed (ndim=2/3).

    Returns
    -------
    Ke : np.ndarray, shape (nels,n_nodes*ndim,n_nodes*ndim)
        element stiffness matrix.
        
    """
    #
    if len(xe.shape) == 2:
        xe = xe[None,:,:]
    #
    nel, n_nodes, ndim = xe.shape
    #
    if len(k.shape) == 2:
        k = k[None,:,:]
    # thickness (2D) or cross section area (1D)
    if ndim < 3:
        t = np.full(nel, t) if np.size(t) == 1 else np.asarray(t)
    # gradient of shape functions
    if shape_functions_dxi is None:
        if ndim == 1:
            from topoptlab.elements.linear_interval import shape_functions_dxi
        elif ndim == 2:
            from topoptlab.elements.bilinear_quadrilateral import shape_functions_dxi
        elif ndim == 3:
            from topoptlab.elements.trilinear_hexahedron import shape_functions_dxi
        else:
            raise NotImplementedError(f"only dimensions 1, 2 and 3 implemented. current ndim {ndim}")
    # inverse jacobian for isoparametric mapping
    if invjacobian is None:
        if ndim == 1:
            from topoptlab.elements.linear_interval import invjacobian
        elif ndim == 2:
            from topoptlab.elements.bilinear_quadrilateral import invjacobian
        elif ndim == 3:
            from topoptlab.elements.trilinear_hexahedron import invjacobian
        else:
            raise NotImplementedError(f"only dimensions 1, 2 and 3 implemented. current ndim {ndim}")
    #
    x,w=get_integrpoints(ndim=ndim, nq=nquad, method=quadr_method)
    nq =w.shape[0]
    #
    xi,eta,zeta = [x[:,i] for i in range(ndim)] + [None]*(3-ndim)
    #
    Jinv,detJ = invjacobian(xi=xi, eta=eta, zeta=zeta,
                            xe=xe,
                            all_elems=True,
                            return_det=True)
    Jinv = Jinv.reshape(nel,nq,ndim,ndim)
    detJ = detJ.reshape(nel,nq)
    gradN = shape_functions_dxi(xi=xi,eta=eta,zeta=zeta)[None,:,:,:]@\
            Jinv.transpose((0,1,3,2))
    #
    integral = gradN@k[:,None,:,:]@gradN.transpose([0,1,3,2])
    # multiply by determinant and quadrature
    Ke = (w[None,:,None,None]*integral*detJ[:,:,None,None]).sum(axis=1)
    #
    if ndim < 3:
        return t[:,None,None] * Ke
    else:
        return Ke

def _lk_nonlinear_poisson(xe: np.ndarray,
                          Te: np.ndarray,
                          conductivity_model: Callable,
                          conductivity_constants: dict = {},
                          linearization: str = "newton",
                          quadr_method: str = "gauss-legendre",
                          t: np.ndarray = np.array([1.]),
                          nquad: int = 2,
                          shape_functions: None | Callable = None,
                          shape_functions_dxi: None | Callable = None,
                          invjacobian: None | Callable = None,
                          **kwargs: Any) -> tuple[np.ndarray, np.ndarray]:
    """
    Create element matrix and internal force for the nonlinear Laplacian
    operator

        grad dot (k(phi) grad phi)

    of a scalar field phi with a conductivity (or equivalent material
    property) that depends on the field itself, e. g. heat conduction with
    temperature dependent conductivity. The internal force is

        fe_a = int grad(N_a) . k(phi) grad(phi) dOmega

    and the element matrix is either the secant matrix ("picard")

        Ke_ab = int grad(N_a) . k(phi) grad(N_b) dOmega

    or the tangent ("newton")

        Ke_ab = int grad(N_a) . k(phi) grad(N_b) dOmega
                + int grad(N_a) . (dk/dphi grad(phi)) N_b dOmega

    which is not symmetric. For constant k both are the linear element
    matrix (see _lk_poisson) and fe = Ke Te.

    Parameters
    ----------
    xe : np.ndarray, shape (nels,n_nodes,ndim)
        coordinates of element nodes. Please look at the
        definition/function of the shape function, then the node ordering is
        clear.
    Te : np.ndarray, shape (nels,n_nodes) or (n_nodes)
        nodal values of the field (current iterate).
    conductivity_model : callable
        returns the conductivity tensor and its derivative with regard to
        the field, ``k, dk = conductivity_model(phi, **conductivity_constants)``
        with phi of shape (nels,nq) the field at the quadrature points and
        k, dk of shape (nels,nq,ndim,ndim).
    conductivity_constants : dict
        constants of the conductivity model. Keys must match arguments of
        conductivity_model.
    linearization : str
        "newton" (tangent) or "picard" (secant).
    quadr_method: str or callable
        name of quadrature method or function/callable that returns
        coordinates of quadrature points and weights. Check function
        get_integrpoints for available options.
    t : np.ndarray of shape (nels) or (1)
        thickness of element in 2D or cross section area in 1D. Ignored
        in 3D.
    nquad : int
        number of quadrature points.
    shape_functions : callable or None
        shape functions of shape (nq,n_nodes). If None, linear interval,
        bilinear quadrilateral or trilinear hexahedral elements are assumed
        (ndim=1/2/3).
    shape_functions_dxi : callable or None
        gradient of the shape functions in reference coordinates. If None,
        as for shape_functions.
    invjacobian : callable or None
        inverse jacobian of the isoparametric mapping. If None, as for
        shape_functions.

    Returns
    -------
    Ke : np.ndarray, shape (nels,n_nodes,n_nodes)
        element tangent ("newton") or secant ("picard") matrix.
    fe : np.ndarray, shape (nels,n_nodes)
        element internal force.

    """
    #
    if len(xe.shape) == 2:
        xe = xe[None,:,:]
    #
    nel, n_nodes, ndim = xe.shape
    #
    Te = np.broadcast_to(Te, (nel, n_nodes))
    # thickness (2D) or cross section area (1D)
    if ndim < 3:
        t = np.full(nel, t) if np.size(t) == 1 else np.asarray(t)
    # shape functions
    if shape_functions is None:
        if ndim == 1:
            from topoptlab.elements.linear_interval import shape_functions
        elif ndim == 2:
            from topoptlab.elements.bilinear_quadrilateral import shape_functions
        elif ndim == 3:
            from topoptlab.elements.trilinear_hexahedron import shape_functions
        else:
            raise NotImplementedError(f"only dimensions 1, 2 and 3 implemented. current ndim {ndim}")
    # gradient of shape functions
    if shape_functions_dxi is None:
        if ndim == 1:
            from topoptlab.elements.linear_interval import shape_functions_dxi
        elif ndim == 2:
            from topoptlab.elements.bilinear_quadrilateral import shape_functions_dxi
        elif ndim == 3:
            from topoptlab.elements.trilinear_hexahedron import shape_functions_dxi
        else:
            raise NotImplementedError(f"only dimensions 1, 2 and 3 implemented. current ndim {ndim}")
    # inverse jacobian for isoparametric mapping
    if invjacobian is None:
        if ndim == 1:
            from topoptlab.elements.linear_interval import invjacobian
        elif ndim == 2:
            from topoptlab.elements.bilinear_quadrilateral import invjacobian
        elif ndim == 3:
            from topoptlab.elements.trilinear_hexahedron import invjacobian
        else:
            raise NotImplementedError(f"only dimensions 1, 2 and 3 implemented. current ndim {ndim}")
    #
    x,w = get_integrpoints(ndim=ndim, nq=nquad, method=quadr_method)
    nq = w.shape[0]
    #
    xi,eta,zeta = [x[:,i] for i in range(ndim)] + [None]*(3-ndim)
    #
    Jinv,detJ = invjacobian(xi=xi, eta=eta, zeta=zeta,
                            xe=xe,
                            all_elems=True,
                            return_det=True)
    Jinv = Jinv.reshape(nel,nq,ndim,ndim)
    detJ = detJ.reshape(nel,nq)
    # shape functions (nq,n_nodes), gradients (nel,nq,n_nodes,ndim)
    N = shape_functions(xi=xi, eta=eta, zeta=zeta)
    gradN = shape_functions_dxi(xi=xi,eta=eta,zeta=zeta)[None,:,:,:]@\
            Jinv.transpose((0,1,3,2))
    # interpolate the field at the quadrature points
    phi = Te @ N.T
    # material property and its derivative
    k, dk = conductivity_model(phi, **conductivity_constants)
    # this term occurs both in picard and newton iterations
    integral = gradN @ k @ gradN.transpose([0,1,3,2])
    # internal force is the secant times the nodal values
    fe = integral @ Te[:,None,:,None]
    if linearization == "newton":
        integral = integral + \
                   (gradN @ dk @ gradN.transpose([0,1,3,2])) @ \
                   Te[:,None,:,None] @ N[None,:,None,:]
    elif linearization != "picard":
        raise ValueError(f"Unknown linearization: {linearization}")
    # multiply by determinant and quadrature
    Ke = (w[None,:,None,None]*integral*detJ[:,:,None,None]).sum(axis=1)
    fe = (w[None,:,None,None]*fe*detJ[:,:,None,None]).sum(axis=1)[:,:,0]
    #
    if ndim < 3:
        return t[:,None,None] * Ke, t[:,None] * fe
    else:
        return Ke, fe

def _lf_gradflux(xe: np.ndarray,
                 grad: np.ndarray,
                 k: np.ndarray,
                 quadr_method: str = "gauss-legendre",
                 t: np.ndarray = np.array([1.]),
                 nquad: int = 2,
                 shape_functions_dxi: None | Callable = None,
                 invjacobian: None | Callable = None,
                 **kwargs: Any) -> np.ndarray:
    """
    Compute nodal fluxes on Lagrangian elements due to a uniform gradient of
    a scalar field phi for a Laplacian operator

        grad dot (k dot phi)

    via numerical integration. Equivalent of the nodal forces due to a
    uniform strain in linear elasticity.

    Parameters
    ----------
    xe : np.ndarray, shape (nels,n_nodes,ndim)
        coordinates of element nodes. Please look at the
        definition/function of the shape function, then the node ordering is
        clear.
    grad : np.ndarray
        uniform gradient of shape (nels,ndim) or (ndim).
    k : np.ndarray, shape (nels,ndim,ndim) or (ndim,ndim)
        conductivity tensor or something equivalent.
    quadr_method: str or callable
        name of quadrature method or function/callable that returns coordinates of
        quadrature points and weights. Check function get_integrpoints for
        available options.
    t : np.ndarray of shape (nels) or (1)
        thickness of element in 2D or cross section area in 1D. Ignored
        in 3D.
    nquad : int
        number of quadrature points
    shape_functions_dxi : callable or None
        function to calculate the gradient of the shape functions. If None,
        bilinear quadrilateral or trilinear hexahedral elements are assumed (ndim=2/3).
    invjacobian : callable or None
        function to calculate the inverse jacobian for the isoparametric
        mapping. If None, bilinear quadrilateral or trilinear hexahedral
        elements are assumed (ndim=2/3).

    Returns
    -------
    fe : np.ndarray, shape (nels,n_nodes,1)
        nodal fluxes.

    """
    #
    if len(xe.shape) == 2:
        xe = xe[None,:,:]
    #
    nel, n_nodes, ndim = xe.shape
    #
    if (len(grad.shape) == 1) or (grad.shape[0] == 1):
        grad = np.full((nel,ndim), grad)
    #
    if len(k.shape) == 2:
        k = k[None,:,:]
    # thickness (2D) or cross section area (1D)
    if ndim < 3:
        t = np.full(nel, t) if np.size(t) == 1 else np.asarray(t)
    # gradient of shape functions
    if shape_functions_dxi is None:
        if ndim == 1:
            from topoptlab.elements.linear_interval import shape_functions_dxi
        elif ndim == 2:
            from topoptlab.elements.bilinear_quadrilateral import shape_functions_dxi
        elif ndim == 3:
            from topoptlab.elements.trilinear_hexahedron import shape_functions_dxi
        else:
            raise NotImplementedError(f"only dimensions 1, 2 and 3 implemented. current ndim {ndim}")
    # inverse jacobian for isoparametric mapping
    if invjacobian is None:
        if ndim == 1:
            from topoptlab.elements.linear_interval import invjacobian
        elif ndim == 2:
            from topoptlab.elements.bilinear_quadrilateral import invjacobian
        elif ndim == 3:
            from topoptlab.elements.trilinear_hexahedron import invjacobian
        else:
            raise NotImplementedError(f"only dimensions 1, 2 and 3 implemented. current ndim {ndim}")
    #
    x,w=get_integrpoints(ndim=ndim, nq=nquad, method=quadr_method)
    nq =w.shape[0]
    #
    xi,eta,zeta = [x[:,i] for i in range(ndim)] + [None]*(3-ndim)
    #
    Jinv,detJ = invjacobian(xi=xi, eta=eta, zeta=zeta,
                            xe=xe,
                            all_elems=True,
                            return_det=True)
    Jinv = Jinv.reshape(nel,nq,ndim,ndim)
    detJ = detJ.reshape(nel,nq)
    gradN = shape_functions_dxi(xi=xi,eta=eta,zeta=zeta)[None,:,:,:]@\
            Jinv.transpose((0,1,3,2))
    #
    integral = gradN@k[:,None,:,:]@grad[:,None,:,None]
    # multiply by determinant and quadrature
    fe = (w[None,:,None,None]*integral*detJ[:,:,None,None]).sum(axis=1)
    #
    if ndim < 3:
        return t[:,None,None] * fe
    else:
        return fe
