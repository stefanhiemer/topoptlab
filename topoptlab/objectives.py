# SPDX-License-Identifier: GPL-3.0-or-later
from typing import Any
from collections.abc import Callable
from warnings import warn
from itertools import product as iterproduct

import numpy as np
from scipy.ndimage import correlate, convolve

from topoptlab.aggregation import softmax_ks, softmax_ks_dx
from topoptlab.design_analysis.overhang import baseplate_slice, baseplate_kernel

def compliance(xPhys: np.ndarray,
               u: np.ndarray,
               KE: np.ndarray,
               edofMat: np.ndarray,
               i: int,
               matinterpol: Callable, #matinterpol_dx : Callable,
               matinterpol_kw: dict,
               obj: float,
               **kwargs: Any) -> tuple[float,np.ndarray,bool]:
    """
    Update objective and gradient for stiffness maximization / compliance
    minimization. 

    Parameters
    ----------
    xPhys : np.ndarray
        SIMP densities of shape (nel, n_mat).
    u : np.ndarray
        state variable (displacement, temperature) of shape (ndof).
    KE : np.ndarray
        element stiffness matrix of shape (nedof).
    edofMat : np.ndarray shape (nel,nedof)
        element degree of freedom matrix
    i : int
        index of the problem. i-th problem is used to compute the objective
        function.
    matinterpol : callable 
        callable for material interpolation. Default is SIMP (simp).
    matinterpol_kw : callable 
        dictionary containing the arguments for the material interpolation.
    obj : float
        objective function.

    Returns
    -------
    obj : float
        updated objective function.
    rhs_adj : np.ndarray
        right hand side of the adjoint problem. if problem is self adjoint,
        this is already the solution to the self-adjoint problem.
    selfadjoint : bool, True
        obj. is selfadjoint, so no adjoint problem has to be solved

    """
    ce = (((KE @ u[edofMat,i][:,:,None])[:,:,0]) * u[edofMat,i]).sum(1) if KE.ndim == 3 else (np.dot(u[edofMat,i], KE) * u[edofMat,i]).sum(1)
    obj += (matinterpol(xPhys,**matinterpol_kw)[:,0]*ce).sum()
    #dc = (-1) * matinterpol_dx(xPhys,**matinterpol_kw)*ce
    #return obj, dc, True #
    return obj,-u[:,i:i+1], True

def compliance_squarederror(xPhys: np.ndarray,
                            u: np.ndarray,
                            c0: float,
                            KE: np.ndarray,
                            edofMat: np.ndarray,
                            i: int,
                            matinterpol: Callable, #matinterpol_dx : Callable,
                            matinterpol_kw: dict,
                            obj: float,
                            **kwargs: Any
                            ) -> tuple[float,np.ndarray,bool]:
    """
    Update objective and gradient for stiffness/compliance control. 

    Parameters
    ----------
    xPhys : np.ndarray
        SIMP densities of shape (nel).
    u : np.ndarray
        state variable (displacement, temperature) of shape (ndof).
    c0 : float
        target compliance
    KE : np.ndarray
        element stiffness matrix of shape (nedof).
    edofMat : np.ndarray
        element degree of freedom matrix of shape (nel,nedof)
    i : int
        index of the problem. i-th problem is used to compute the objective
        function.
    matinterpol : callable 
        callable for material interpolation. Default is SIMP (simp).
    matinterpol_kw : callable 
        dictionary containing the arguments for the material interpolation.
    obj : float
        objective function.

    Returns
    -------
    obj : float
        updated objective function.
    rhs_adj : np.ndarray
        right hand side of the adjoint problem. if problem is self adjoint,
        this is already the solution to the self-adjoint problem.
    selfadjoint : bool, True
        obj. is selfadjoint, so no adjoint problem has to be solved

    """
    ce = (np.dot(u[edofMat,i], KE)
             * u[edofMat,i]).sum(1)
    c = (matinterpol(xPhys,**matinterpol_kw)[:,0]*ce).sum()
    if isinstance(c0,float):
        delta = c - c0
    else:
        delta = c - c0[i]
    obj += delta**2
    #dc = 2*delta * (-1) * penal*xPhys**(penal-1)*(Amax-Amin)*ce
    return obj, -u * (c-c0), True

def vol_frac(xPhys: np.ndarray,
             el_vols: None | float | np.ndarray = None,
             col_ind: int = 0,
             **kwargs: Any) -> tuple[float,np.ndarray,bool]:
    """
    """
    if el_vols is None:
        return xPhys[:,col_ind].mean(axis=0), np.full(xPhys.shape[0],1/xPhys.shape[0]), None
    else:
        raise NotImplementedError("Volume fraction objective is implemented for irregular meshes, but not yet tested")
        vol = el_vols.sum()
        return (xPhys*el_vols)[:,col_ind].sum(axis=0) / vol, el_vols/vol, None 

def var_maximization(u: np.ndarray,
                     l: np.ndarray,
                     i: int,
                     obj: float,
                     **kwargs: Any
                     ) -> tuple[float,np.ndarray,bool]:
    """
    Update objective and gradient for maximization of state variable in
    specified points. The mechanic version of this is the compliant mechanism
    with maximized displacement.

    Parameters
    ----------
    u : np.ndarray
        state variable (displacement, temperature) of shape (ndof).
    l : np.ndarray
        indicator vector for state variable of shape (ndof). Is 1 or -1 at
        output nodes depending on which direction of the dof you want to
        maximize.
    i : int
        index of the problem. i-th problem is used to compute the objective
        function.
    obj : float
        objective function.

    Returns
    -------
    obj : float
        updated objective function.
    rhs_adj : np.ndarray
        right hand side for the adjoint problem
    selfadjoint : bool, False
        obj. is not selfadjoint, so adjoint problem has to be solved

    """
    obj += u[l[:,i]!=0].sum()
    return obj, l, False

def var_squarederror(u: np.ndarray,
                     u0: np.ndarray,
                     l: np.ndarray,
                     i: int,
                     obj: float,
                     **kwargs: Any
                     ) -> tuple[float,np.ndarray,bool]:
    """
    Update objective and gradient for forcing a state variable to a specific
    values at certain points. The mechanic version of this is the compliant
    mechanism with controlled displacement.

    Parameters
    ----------
    u : np.ndarray
        state variable (displacement, temperature) of shape (ndof).
    u0 : np.ndarray
        value that state variable is supposed to take. shape (ncontr).
    l : np.ndarray
        indicator vector for state variable of shape (ndof). Is 1 at output
        nodes.
    obj : float
        objective function.

    Returns
    -------
    obj : float
        updated objective function.
    rhs_adj : np.ndarray
        right hand side for the adjoint problem. if problem is self adjoint,
        this is already the solution to the self-adjoint problem.
    selfadjoint : bool, False
        obj. is not selfadjoint, so adjoint problem has to be solved

    """
    #
    if isinstance(u0, float):
        u0 = np.array([u0])
    mask = l[:,i]!=0
    obj += ((u[mask,i] - u0)**2).mean()
    rhs_adj = np.zeros(l.shape)
    #mask = l != 0
    rhs_adj[mask,0] = (-2)*(u[mask,i]-u0) / u0.shape[0]
    return obj, rhs_adj , False

def _homogenized_tensor_flux(u: np.ndarray,
                             u0: np.ndarray,
                             edofMat: np.ndarray,
                             KE: np.ndarray,
                             A: np.ndarray,
                             cellVolume: float,
                             mask: np.ndarray,
                             ) -> tuple[np.ndarray,np.ndarray]:
    """
    Compute the homogenized flux-gradient tensor (elastic stiffness,
    thermal/electrical conductivity, diffusivity, permittivity) of a periodic
    unit cell and the element-wise quantities needed for its sensitivities.

    For load cases i and j (unit strains / unit gradients in Voigt notation)
    the entries of the homogenized tensor are the (mutual) energies of the
    imposed field u0 minus the periodic fluctuation u, averaged over the
    unit cell:

        CH[i,j] = 1/cellVolume * sum_e A_e * (u0[:,i] - u_e[:,i])^T KE
                                            (u0[:,j] - u_e[:,j])

    with u_e = u[edofMat[e]] the periodic solution on element e and A_e the
    interpolated material property of element e. To evaluate this for all
    needed (i,j) at once, it is split into difference of fields

        du_e[:,i] = u0[:,i] - u_e[:,i]

    nodal forces/fluxes due to du_e

        df_e[:,j] = KE du_e[:,j]            
    
    and the element energies (unscaled)

        M_e[i,j]  = du_e[:,i]^T df_e[:,j]   

    so that

        CH[i,j] = 1/cellVolume * sum_e A_e M_e[i,j] .

    Since u minimizes the energy of the unit cell, the derivative of u with
    respect to the design drops out (self-adjoint) and the sensitivity is

        dCH[i,j]/dx_e = 1/cellVolume * dA_e/dx_e * M_e[i,j]

    and for any function g(CH)

        dg/dx_e = 1/cellVolume * dA_e/dx_e * sum_ij dg/dCH[i,j] M_e[i,j].

    Parameters
    ----------
    u : np.ndarray, shape (ndof, n_u)
        periodic solutions of the load cases. Either all n_lc load cases are
        given or only the ones needed by mask (in ascending order).
    u0 : np.ndarray, shape (nedof, n_u)
        imposed element field of the same load cases as in u.
    edofMat : np.ndarray, shape (nel, nedof)
        element degree of freedom matrix (periodic).
    KE : np.ndarray, shape (nedof, nedof)
        element stiffness/conductivity matrix of the unscaled material.
    A : np.ndarray, shape (nel)
        interpolated material property of each element, e. g.
        matinterpol(xPhys)[:,0].
    cellVolume : float
        volume (area in 2D) of the unit cell.
    mask : np.ndarray of bool, shape (n_lc, n_lc)
        entries of CH that are needed. Must be symmetric.

    Returns
    -------
    CH : np.ndarray, shape (n_lc, n_lc)
        homogenized tensor. Entries not in mask are NaN.
    M : np.ndarray, shape (nel, n_lc, n_lc)
        element matrices du_e^T KE du_e. Entries not in mask are zero.

    """
    lc = np.flatnonzero(mask.any(axis=0))
    # map from load case index to column of u
    if u.shape[-1] == mask.shape[0]:
        cols = lc
    elif u.shape[-1] == lc.shape[0]:
        cols = np.arange(lc.shape[0])
    else:
        raise ValueError(f"u has {u.shape[-1]} load cases, but mask needs "
                         f"either all {mask.shape[0]} or exactly {lc.shape[0]}.")
    # difference between imposed and periodic field of needed load cases
    du = u0[None,:,cols] - u[edofMat][:,:,cols]
    df = KE @ du
    # element matrices for the needed (upper triangular) entries
    i,j = np.nonzero(np.triu(mask))
    # columns of du/df belonging to load cases i and j
    k,l = np.searchsorted(lc,i), np.searchsorted(lc,j)
    M = np.zeros((edofMat.shape[0], mask.shape[0], mask.shape[0]))
    M[:,i,j] = (du[:,:,k]*df[:,:,l]).sum(axis=1)
    M[:,j,i] = M[:,i,j]
    # homogenized tensor
    CH = np.full((mask.shape[0],mask.shape[0]), np.nan)
    CH[mask] = (A[:,None]*M[:,mask]).sum(axis=0) / cellVolume
    return CH, M

def inverse_homogenization_flux_control(u: np.ndarray,
                                        u0: np.ndarray,
                                        edofMat: np.ndarray,
                                        KE: np.ndarray,
                                        cellVolume: float,
                                        xPhys: np.ndarray,
                                        matinterpol: Callable,
                                        matinterpol_dx: Callable,
                                        matinterpol_kw: dict,
                                        CH0: np.ndarray,
                                        results: dict,
                                        obj: float,
                                        weights: None | np.ndarray = None,
                                        **kwargs: Any
                                        ) -> tuple[float,np.ndarray,None]:
    """
    Objective and sensitivities for matching the homogenized flux-gradient
    tensor CH (elastic stiffness, thermal/electrical conductivity,
    diffusivity, permittivity) of a periodic unit cell to a target CH0 via
    the weighted squared error

        g = sum_ij weights[i,j] * (CH[i,j] - CH0[i,j])**2

    where the sum runs over all entries of CH0 that are not NaN, so NaN
    marks entries one does not care about. As CH is symmetric, an
    off-diagonal entry given only once in CH0 is mirrored. The sensitivity
    follows from

        dg/dCH[i,j] = 2 * weights[i,j] * (CH[i,j] - CH0[i,j])

    and the chain rule in _homogenized_tensor_flux. All load cases are
    treated in a single call, so the sensitivities are returned element-wise
    and the self-adjoint flag is None.

    Valid only if the governing equation is purely div(A grad u) = 0;
    reaction, convection or coupling terms (thermal expansion,
    piezoelectricity) need other formulas.

    Parameters
    ----------
    u : np.ndarray, shape (ndof, n_lc)
        periodic solutions of all load cases.
    u0 : np.ndarray, shape (nedof, n_lc)
        imposed element field of all load cases.
    edofMat : np.ndarray, shape (nel, nedof)
        element degree of freedom matrix (periodic).
    KE : np.ndarray, shape (nedof, nedof)
        element stiffness/conductivity matrix of the unscaled material.
    cellVolume : float
        volume (area in 2D) of the unit cell.
    xPhys : np.ndarray, shape (nel, n_mat)
        physical densities.
    matinterpol : callable
        callable for material interpolation. Default is SIMP (simp).
    matinterpol_dx : callable
        derivative of matinterpol with respect to xPhys. Default is SIMP
        (simp_dx).
    matinterpol_kw : dict
        dictionary containing the arguments for the material interpolation.
    CH0 : np.ndarray, shape (n_lc, n_lc)
        target tensor. NaN entries are ignored.
    results : dict
        CH is stored in results["CH"].
    obj : float
        objective function.
    weights : None or np.ndarray, shape (n_lc, n_lc)
        weights of the squared errors. If None, all weights are 1.

    Returns
    -------
    obj : float
        updated objective function.
    dobj : np.ndarray, shape (nel)
        sensitivities of the objective with respect to xPhys.
    selfadjoint : None
        sensitivities are returned directly, no adjoint problem.

    """
    #
    warn("Untested.")
    # entries of the target that matter, mirrored to make CH0 symmetric
    mask = ~np.isnan(CH0)
    mask = mask | mask.T
    CH0 = np.where(np.isnan(CH0), CH0.T, CH0)
    if weights is None:
        weights = np.ones(CH0.shape)
    # interpolated material property and its derivative
    A = matinterpol(xPhys,**matinterpol_kw)[:,0]
    dA = matinterpol_dx(xPhys,**matinterpol_kw)[:,0]
    # homogenized tensor and element energies
    CH, M = _homogenized_tensor_flux(u=u,
                                     u0=u0,
                                     edofMat=edofMat,
                                     KE=KE,
                                     A=A,
                                     cellVolume=cellVolume,
                                     mask=mask)
    results["CH"] = CH
    # objective and derivative with respect to CH
    G = np.zeros(CH0.shape)
    G[mask] = 2*weights[mask]*(CH[mask] - CH0[mask])
    obj += (weights[mask]*(CH[mask] - CH0[mask])**2).sum()
    # chain rule
    dobj = dA / cellVolume * np.einsum('nij,ij->n', M, G)
    return obj, dobj, None

def homogenized_tensor_entry(u: np.ndarray,
                             u0: np.ndarray,
                             edofMat: np.ndarray,
                             KE: np.ndarray,
                             cellVolume: float,
                             xPhys: np.ndarray,
                             matinterpol: Callable,
                             matinterpol_dx: Callable,
                             matinterpol_kw: dict,
                             entry: tuple[int, int],
                             obj: float,
                             **kwargs: Any
                             ) -> tuple[float,np.ndarray,None]:
    """
    One entry CH[i,j] of the homogenized flux-gradient tensor (elastic
    stiffness, thermal/electrical conductivity, ...) of a periodic unit cell
    and its sensitivities (see _homogenized_tensor_flux), e. g. as
    constraint CH[i,j] = CH0[i,j] when minimizing the volume as in

    Sigmund, Ole. "Materials with prescribed constitutive parameters: an
    inverse homogenization problem." International Journal of Solids and
    Structures 31.17 (1994): 2313-2329.

    All load cases are treated in a single call, so the sensitivities are
    returned element-wise and the self-adjoint flag is None. Valid only if
    the governing equation is purely div(A grad u) = 0.

    Parameters
    ----------
    u : np.ndarray, shape (ndof, n_lc)
        periodic solutions of all load cases.
    u0 : np.ndarray, shape (nedof, n_lc)
        imposed element field of all load cases.
    edofMat : np.ndarray, shape (nel, nedof)
        element degree of freedom matrix (periodic).
    KE : np.ndarray, shape (nedof, nedof)
        element stiffness/conductivity matrix of the unscaled material.
    cellVolume : float
        volume (area in 2D) of the unit cell.
    xPhys : np.ndarray, shape (nel, n_mat)
        physical densities.
    matinterpol : callable
        callable for material interpolation.
    matinterpol_dx : callable
        derivative of matinterpol with respect to xPhys.
    matinterpol_kw : dict
        dictionary containing the arguments for the material interpolation.
    entry : tuple of int
        indices (i,j) of the entry of CH.
    obj : float
        value the entry is added to (constraint / objective function).

    Returns
    -------
    obj : float
        obj + CH[i,j].
    dobj : np.ndarray, shape (nel)
        sensitivities of CH[i,j] with respect to xPhys.
    selfadjoint : None
        sensitivities are returned directly, no adjoint problem.

    """
    i, j = entry
    mask = np.zeros((u0.shape[1], u0.shape[1]), dtype=bool)
    mask[i, j] = mask[j, i] = True
    # interpolated material property and its derivative
    A = matinterpol(xPhys,**matinterpol_kw)[:,0]
    dA = matinterpol_dx(xPhys,**matinterpol_kw)[:,0]
    # homogenized tensor and element energies
    CH, M = _homogenized_tensor_flux(u=u,
                                     u0=u0,
                                     edofMat=edofMat,
                                     KE=KE,
                                     A=A,
                                     cellVolume=cellVolume,
                                     mask=mask)
    return obj + CH[i, j], dA / cellVolume * M[:, i, j], None

def stress_pnorm(u: np.ndarray,
                 i: int,
                 edofMat: np.ndarray,
                 B: np.ndarray,
                 C_es: np.ndarray,
                 xPhys: np.ndarray,
                 stress_vm: np.ndarray,
                 dsvm: np.ndarray,
                 penal_sig: float,
                 Pnorm: float,
                 obj: float,
                 dscale: np.ndarray,
                 cs: np.ndarray,
                 strain: np.ndarray,
                 **kwargs: Any) -> tuple[float, np.ndarray, np.ndarray, bool]:
    """
    Aggregated relaxed von Mises stress objective.
    The relaxed stress is defined as

        stress_re = stress_vm / (xPhys_s ** penal_sig)

    and the global p-norm objective is

        J = ( (1/n) * sum stress_re**Pnorm )**(1/Pnorm)

    Parameters
    ----------
    u : ndarray of shape (ndof, nload)
        Global displacement field.
    i : int
        index of the problem. i-th problem is used to compute the objective
        function.
    edofMat : ndarray of shape (ne, ndof_el)
        Element degree-of-freedom connectivity matrix.
    B : ndarray of shape (ne, nvoigt, ndof_el)
        Element strain-displacement matrix.
    C_es : ndarray of shape (ne, nvoigt, nvoigt)
        Interpolated constitutive matrix for each element.
    xPhys : np.ndarray
        Physical density field of shape (nel, n_mat).
    stress_vm : np.ndarray, shape (ne, 1)
        Element-wise von Mises stress.
    dsvm : np.ndarray, shape (ne, nvoigt)
        Derivative of the elemental von Mises stress with respect to the
        elemental stress vector,dsvm = d(stress_vm) / d(stress)
    penal_sig : float
        Penalization exponent used in the relaxed stress measure.
    Pnorm : float
        Exponent used for p-norm aggregation.
    obj : float
        Accumulated objective value.
    dscale : ndarray of shape (ne, 1)
        Derivative of the interpolation factor with respect to the physical
        density field,
    cs : ndarray of shape (ne, nvoigt, nvoigt)
        Base constitutive tensor for each element before density interpolation.
    strain : ndarray of shape (ne, nvoigt)
        Element strain vector in Voigt notation for each element.
    **kwargs : dict
        Unused extra arguments for compatibility with the optimization driver.

    Returns
    -------
    obj : float
        Updated objective value.
    rhs_adj : ndarray of shape (ndof, 1)
        Adjoint right-hand side associated with the stress objective.
    selfadjoint : bool
        Always False. The stress p-norm objective is not treated as
        self-adjoint in this implementation.
    """
    n = xPhys.shape[0]
    xPhys_s = np.maximum(xPhys, 1e-8)  
    # xPhys_s = xPhys 
    stress_re = stress_vm / (xPhys_s ** penal_sig)  
    # p-norm aggregation of the relaxed stresses.
    sP = stress_re ** Pnorm      
    mean_sP = np.mean(sP)              
    stress_pnorm = mean_sP ** (1.0 / Pnorm)  

    # Derivative of the p-norm objective with respect to the relaxed stress.   
    coeff = (1. / n) * (mean_sP ** (1. / Pnorm - 1.))
    ds_p_ds_re = coeff * (stress_re**(Pnorm - 1.))
    
    # Explicit derivative of the p-norm stress with respect to xPhys.
    # A mask is used to suppress the contribution exactly at very small
    # densities where clipping is active.
    # ds_p_dxPhys = ds_p_ds_re * (-penal_sig * stress_vm / (xPhys_s**(penal_sig + 1)))
    mask = (xPhys > 1e-8).astype(xPhys.dtype)
    ds_p_dxPhys = ds_p_ds_re * (-penal_sig * stress_vm / (xPhys_s ** (penal_sig + 1))) * mask

    # Additional direct contribution through the density dependence of the
    # stress tensor:
    #   stress = C_es : strain
    # and thus
    #   d(stress_vm)/dxPhys = dsvm : (dC_es/dxPhys : strain)
    dC_esdx = dscale[:, 0][:, None, None] * cs
    dsvm_dx = np.einsum('ei,eij,ej->e', dsvm, dC_esdx, strain, optimize=True)[:, None]
    ds_p_dxPhys += (ds_p_ds_re / (xPhys_s ** penal_sig)) * dsvm_dx

    obj += stress_pnorm
    # Derivative of relaxed stress to the elemental stress vector.
    ds_re_d_s = dsvm / (xPhys_s ** penal_sig)  
    # Element-wise derivative of the objective with respect to the element
    # displacement vector:
    #   dJ/du_e = (dJ/ds_re) * (ds_re/dsigma) * (dsigma/dstrain) * (dstrain/du_e)
    #           = ds_p_ds_re * ds_re_d_s * C_es * B
    ds_p_du = np.einsum('ei,eij,ejk->ek', ds_re_d_s, C_es, B, optimize=True)   # (ne, ndof_el)
    ds_p_du *= ds_p_ds_re
    rhs_adj = np.zeros((u.shape[0], 1), dtype=u.dtype)
    np.add.at(rhs_adj[:, 0], edofMat,- ds_p_du)
    return obj, rhs_adj, ds_p_dxPhys, False

def am_angle(xPhys: np.ndarray,
             p: float,
             ks_exponent: float,
             baseplate: str,
             ndim: int,
             invmapping: Callable,
             mapping: Callable,
             **kwargs: Any) -> tuple[float, np.ndarray, np.ndarray, bool]:
    """
    Additive-manufacturing overhang constraint based on local support.

    For each element, a supporting region is defined by a baseplate-dependent
    stencil. The support value is computed as a smooth maximum over the
    densities in this stencil,

        s_e = (sum_{j in S_e} x_j^p)^(1/p),

    and the local overhang constraint is

        c_e = x_e - s_e <= 0.

    Thus, an element is feasible if its density does not exceed the smooth
    maximum density of its supporting region. The baseplate layer is excluded
    from the constraint and is always treated as feasible.

    The element-wise constraints are aggregated into one scalar constraint by
    a Kreisselmeier-Steinhauser smooth maximum,

        g = KS(c_e).

    The returned derivative is the total derivative of the aggregated
    constraint with respect to the physical densities, including the adjoint
    action of the support stencil.

    Parameters
    ----------
    xPhys : np.ndarray
        Physical element densities of shape (nel, n_mat).
    p : float
        Exponent used for the smooth p-norm maximum over the supporting
        stencil.
    ks_exponent : float
        Exponent used in the KS aggregation of the element-wise constraints.
    baseplate : str
        Baseplate/build direction. In 2D: ``"N"``, ``"S"``, ``"E"``, ``"W"``.
        In 3D: ``"B"``, ``"U"``, ``"N"``, ``"S"``, ``"E"``, ``"W"``.
    ndim : int
        Spatial dimension, either 2 or 3.
    invmapping : Callable
        Function mapping image/voxel-shaped arrays back to element-vector
        layout.
    mapping : Callable
        Function mapping element-vector arrays to image/voxel layout.

    Returns
    -------
    softmax : float or np.ndarray
        Aggregated AM overhang constraint value.
    softmax_dx : np.ndarray
        Derivative of ``softmax`` with respect to ``xPhys``.
    None
        Always None as not self-adjoint and also requires no 
        adjoint problem.

    """
    # kernel for supporting region
    slicing = baseplate_slice(baseplate=baseplate, 
                              ndim=ndim)
    kernel = baseplate_kernel(baseplate=baseplate, 
                              ndim=ndim)
    # get soft maxmimum of supporting region
    placeholder = invmapping(correlate(mapping(xPhys**p),
                                       weights=kernel, 
                                       axes=(0,1,2)[:ndim],
                                       mode="constant",
                                       cval=0.))
    #
    el_softmax = placeholder**(1/p)
    # element-wise constraints 
    el_constr = xPhys - el_softmax
    # baseplate row always fulfills constraint.
    el_constr = mapping(el_constr)
    el_constr[slicing] = 0. 
    el_constr = invmapping(el_constr)
    # soft maximum of element-wise constraints 
    softmax = softmax_ks(values=el_constr, 
                         exponent=ks_exponent)
    #
    w = softmax_ks_dx(values=el_constr,
                      exponent=ks_exponent)
    # baseplate row always fulfills constraint.
    w = mapping(w)
    w[slicing] = 0.
    w = invmapping(w)
    #
    mask = placeholder != 0
    placeholder[mask] = placeholder[mask]**((1-p)/p)
    #
    softmax_dx = w - xPhys**(p-1) * \
                 invmapping(convolve(mapping(w * placeholder), 
                                      weights=kernel,
                                      axes=(0,1,2)[:ndim],
                                      mode="constant",
                                      cval=0.))
    #
    softmax_dx[np.isnan(softmax_dx)] = 0.
    return softmax, softmax_dx, None

def support(xPhys: np.ndarray,
            baseplate: str,
            ndim: int,
            invmapping: Callable,
            mapping: Callable,
            **kwargs: Any) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Zhao-style unsupported-material measure.

    Zhao, Dengyang, Ming Li, and Yusheng Liu. "Self-supporting topology 
    optimization for additive manufacturing." arXiv preprint 
    arXiv:1708.07364 (2017).

    A hard active set of unsupported solid elements is detected by checking
    whether an element has nonzero density and no material in its supporting
    stencil. The objective/constraint value is then

        g = sum_{e in U} x_e^2,

    where U is the active set of unsupported elements. The active set is
    treated as fixed when differentiating.

    Parameters
    ----------
    xPhys : np.ndarray
        Physical densities of shape (nel, n_mat).
    baseplate : str
        Baseplate/build direction.
    ndim : int
        Spatial dimension, either 2 or 3.
    invmapping : Callable
        Map image/voxel arrays back to element layout.
    mapping : Callable
        Map element arrays to image/voxel layout.

    Returns
    -------
    g : float
        Sum of squared densities of unsupported elements.
    dg_dx : np.ndarray
        Derivative with respect to ``xPhys`` with the active set fixed.
    None
        No adjoint right-hand side.
    """
    #
    kernel = baseplate_kernel(baseplate=baseplate, ndim=ndim)
    slicing = baseplate_slice(baseplate=baseplate, ndim=ndim)
    #
    x_img = mapping(xPhys)
    #
    unsupported = np.isclose(correlate(x_img,
                                       weights=kernel,
                                       axes=(0, 1, 2)[:ndim],
                                       mode="constant",
                                       cval=0.), 
                             0.,atol=0.1) & ~np.isclose(x_img, 0.)
    # baseplate is always supported
    unsupported[slicing] = False
    #
    unsupported = invmapping(unsupported)
    #
    dg_dx = np.zeros_like(xPhys)
    dg_dx[unsupported] = 2. * xPhys[unsupported]
    #
    return np.sum(xPhys[unsupported] ** 2), dg_dx, None

def n_point_correlation(xPhys: np.ndarray,
                        rcut: None | float,
                        invmapping: Callable,
                        mapping: Callable,
                        n: int = 3,
                        iso: bool | np.ndarray = True,
                        **kwargs: Any) -> tuple[np.ndarray, np.ndarray, None]:
    """
    n-point correlation function of the density field. For material
    indices ``(c_0,...,c_{n-1})`` and lag vector ``d``,

        S_n^{c_0...c_{n-1}}(d) = < x_{c_0}(r) * x_{c_1}(r+d) * ... *
                                    x_{c_{n-1}}(r+(n-1)*d) >_r,

    averaged periodically (``np.roll``) and aggregated over every lag
    vector ``d`` with ``0 < |d| <= rcut`` (or the whole grid if ``rcut`` is
    None). Returns the full tensor over material combinations, shape
    ``(n_mat,)*n``; reducing it to a scalar objective (e.g. by summing
    specific combinations, or a p-norm) is the job of a separate function.

    Parameters
    ----------
    xPhys : np.ndarray
        Physical densities of shape (nel, n_mat).
    rcut : None or float
        cut-off radius beyond which correlation is not calculated. If None,
        correlation is calculated across the entire sample.
    invmapping : Callable
        Map image/voxel arrays back to element layout.
    mapping : Callable
        Map element arrays to image/voxel layout.
    n : int
        order of the correlation function. Must be >= 3 (use
        :func:`two_point_correlation` for n=2).
    iso : bool or np.ndarray
        if True, assume a statistically isotropic medium (one lag vector
        per point-group symmetry orbit, weighted by orbit size); if False,
        weight every lag vector equally; or an explicit per-lag-vector
        weight array.

    Returns
    -------
    n_point_correlation : np.ndarray, shape (n_mat,)*n
        n point correlation tensor, one entry per material combination.
    n_point_correlation_dx : np.ndarray, shape (n_mat,)*n + (nel,n_mat)
        derivative of each entry of the n point correlation tensor with
        respect to element volume fractions.
    None
        No adjoint right-hand side.

    """
    #
    if n < 3:
        raise ValueError(f"n must be >= 3. Current n: {n}")
    #
    x = mapping(xPhys)
    ndim = len(x.shape) - 1
    n_mat = x.shape[-1]
    axes = tuple(range(ndim))
    shape = x.shape[:ndim]
    # candidate lag vectors (excluding the zero vector)
    if rcut is None:
        # 
        ranges = [range(s) for s in shape]
    else:
        r = int(np.floor(rcut))
        ranges = [range(-r, r+1) for _ in range(ndim)]
    lags = [d for d in iterproduct(*ranges) if any(d)]
    if rcut is not None:
        lags = [d for d in lags if np.linalg.norm(d) <= rcut]
    if len(lags) == 0:
        raise ValueError(f"rcut={rcut} excludes every non-zero lag vector on this grid.")
    #
    if isinstance(iso, bool) and iso:
        # one representative per symmetry orbit weighted by orbit size.
        if rcut is None:
            signed = lambda d: tuple(c if c <= s//2 else c-s for c,s in zip(d,shape))
        else:
            signed = lambda d: d
        orbits = {}
        for d in lags:
            key = tuple(sorted(abs(c) for c in signed(d)))
            orbits.setdefault(key, []).append(d)
        lags = [orbit[0] for orbit in orbits.values()]
        weights = np.array([len(orbit) for orbit in orbits.values()], 
                           dtype=float)
    elif isinstance(iso, bool):
        weights = np.ones(len(lags))
    else:
        weights = np.asarray(iso, dtype=float)
        if weights.shape[0] != len(lags):
            raise ValueError("iso must have one weight per generated lag vector: "
                             f"{len(lags)}. Current length: {weights.shape[0]}")
    weights = weights / weights.sum()
    #
    combos = list(iterproduct(range(n_mat), repeat=n))
    value = np.zeros((n_mat,)*n)
    grad = np.zeros(shape + (n_mat,)*n + (n_mat,))
    for d, w in zip(lags, weights):
        # shifted[j](r) = x(r + j*d)
        shifted = [np.roll(x,
                           tuple(-j*c for c in d),
                           axis=axes) for j in range(n)]
        for combo in combos:
            factors = [shifted[k][...,combo[k]] for k in range(n)]
            # prefix[k] = prod_{j<k} factors[j]; suffix[k] = prod_{j>k} factors[j]
            prefix = [np.ones(shape)]
            for k in range(n-1):
                prefix.append(prefix[-1] * factors[k])
            suffix = [np.ones(shape)]
            for k in range(n-1, 0, -1):
                suffix.append(suffix[-1] * factors[k])
            suffix.reverse()
            #
            term = prefix[-1] * factors[-1]
            value[combo] += w * term.mean()
            # d S_n^{combo}(d) / dx(s,c) = sum_{k: combo[k]==c}
            #                              roll(prod_{j!=k} shifted[j][...,combo[j]], k*d)
            for k in range(n):
                other = prefix[k] * suffix[k]
                grad[(...,)+combo+(combo[k],)] += w * np.roll(other,
                                                               tuple(k*c for c in d),
                                                               axis=axes)
    #
    grad = np.moveaxis(invmapping(grad/np.prod(shape)), 0, n)
    #
    return value, grad, None

def two_point_correlation(xPhys: np.ndarray,
                          rcut: None | float,
                          invmapping: Callable,
                          mapping: Callable,
                          iso: bool | np.ndarray = True,
                          **kwargs: Any) -> tuple[np.ndarray, np.ndarray, None]:
    """
    Two-point correlation tensor (the ``n=2`` case of
    :func:`n_point_correlation`, computed without looping over lag vectors):

    - ``rcut=None``: via FFT (Wiener-Khinchin), with ``W`` the lag weight
      map (same shape as the grid):

          y_c(r)    = IFFT( conj(FFT(W)) * FFT(x_c) )(r)
          conv_c(r) = IFFT( FFT(x_c) * FFT(W) )(r)

      value[c0,c1] = mean_r[ x_{c0}(r) * y_{c1}(r) ] / sum(W); ``conv_c``
      is the adjoint of ``y_c`` used for the gradient.
    - ``rcut`` a float: via ``scipy.ndimage.correlate`` with a small kernel
      holding the per-lag weight,

          mean_r[ x_{c0}(r) * correlate(x_{c1}, weights=kernel, mode="wrap")(r) ],

      with ``convolve`` as the adjoint for the gradient.

    ``iso`` as in :func:`n_point_correlation`, except a custom array must be
    a full weight map (shape of the grid for ``rcut=None``, or
    ``(2*floor(rcut)+1,)*ndim`` for finite ``rcut``) rather than a per-lag
    list.

    Parameters
    ----------
    xPhys : np.ndarray
        Physical densities of shape (nel, n_mat).
    rcut : None or float
        cut-off radius beyond which correlation is not calculated. If None,
        correlation is calculated across the entire sample via FFT.
    invmapping : Callable
        Map image/voxel arrays back to element layout.
    mapping : Callable
        Map element arrays to image/voxel layout.
    iso : bool or np.ndarray
        whether to assume a statistically isotropic medium, or an explicit
        weight map to use instead (see above for its required shape).

    Returns
    -------
    two_point_correlation : np.ndarray, shape (n_mat,n_mat)
        two point correlation tensor, one entry per material combination.
    two_point_correlation_dx : np.ndarray, shape (n_mat,n_mat,nel,n_mat)
        derivative of each entry of the two point correlation tensor with
        respect to element volume fractions.
    None
        No adjoint right-hand side.

    """
    #
    x = mapping(xPhys)
    ndim = len(x.shape) - 1
    n_mat = x.shape[-1]
    axes = tuple(range(ndim))
    shape = x.shape[:ndim]
    #
    if rcut is None:
        # fft
        if isinstance(iso, bool) and iso:
            ranges = [range(s) for s in shape]
            orbits = {}
            for d in iterproduct(*ranges):
                if not any(d):
                    continue
                signed = tuple(c if c <= s//2 else c-s for c,s in zip(d,shape))
                key = tuple(sorted(abs(c) for c in signed))
                orbits.setdefault(key, []).append(d)
            W = np.zeros(shape)
            for orbit in orbits.values():
                W[orbit[0]] = len(orbit)
        elif isinstance(iso, bool):
            W = np.ones(shape)
            W[(0,)*ndim] = 0.
        else:
            W = np.asarray(iso, dtype=float)
            if W.shape != shape:
                raise ValueError(f"iso must be a weight map of shape {shape}. "
                                 f"Current shape: {W.shape}")
        Wsum = W.sum()
        if Wsum == 0:
            raise ValueError("The lag-vector weight map is all zero.")
        # x and W are real-valued, so rfftn/irfftn.
        X = [np.fft.rfftn(x[...,c], axes=axes) for c in range(n_mat)]
        FW = np.fft.rfftn(W, axes=axes)
        # y[...,c] = CORR(x_c,W)(r) = sum_d W(d)*x_c(r+d)
        y = np.stack([np.fft.irfftn(np.conj(FW)*X[c], s=shape, axes=axes)
                      for c in range(n_mat)], axis=-1)
        # conv[...,c] = CONV(x_c,W)(r) = sum_r' x_c(r')*W(r-r')
        conv = np.stack([np.fft.irfftn(X[c]*FW, s=shape, axes=axes)
                         for c in range(n_mat)], axis=-1)
        norm = np.prod(shape) * Wsum
    else:
        # 
        r = int(np.floor(rcut))
        ranges = [range(-r, r+1) for _ in range(ndim)]
        lags = [d for d in iterproduct(*ranges) if any(d)]
        lags = [d for d in lags if np.linalg.norm(d) <= rcut]
        if len(lags) == 0:
            raise ValueError(f"rcut={rcut} excludes every non-zero lag vector on this grid.")
        #
        ksize = 2*r+1
        if isinstance(iso, bool) and iso:
            orbits = {}
            for d in lags:
                key = tuple(sorted(abs(c) for c in d))
                orbits.setdefault(key, []).append(d)
            use_lags = [orbit[0] for orbit in orbits.values()]
            w = np.array([len(orbit) for orbit in orbits.values()], dtype=float)
        elif isinstance(iso, bool):
            use_lags = lags
            w = np.ones(len(lags))
        else:
            kernel = np.asarray(iso, dtype=float)
            if kernel.shape != (ksize,)*ndim:
                raise ValueError(f"iso must be a kernel of shape {(ksize,)*ndim}. "
                                 f"Current shape: {kernel.shape}")
            use_lags = None
        if use_lags is not None:
            kernel = np.zeros((ksize,)*ndim)
            for d, wd in zip(use_lags, w):
                kernel[tuple(dc+r for dc in d)] = wd
        Wsum = kernel.sum()
        if Wsum == 0:
            raise ValueError("The lag-vector weight kernel is all zero.")
        #
        y = np.stack([correlate(x[...,c], weights=kernel, mode="wrap")
                      for c in range(n_mat)], axis=-1)
        conv = np.stack([convolve(x[...,c], weights=kernel, mode="wrap")
                         for c in range(n_mat)], axis=-1)
        norm = np.prod(shape) * Wsum
    #
    value = np.zeros((n_mat,n_mat))
    # spatial axes leading (for invmapping), then (c0,c1) combo axes, then
    # material-at-s last, matching the layout used in n_point_correlation.
    grad_img = np.zeros(shape + (n_mat,n_mat) + (n_mat,))
    for c0 in range(n_mat):
        for c1 in range(n_mat):
            value[c0,c1] = (x[...,c0]*y[...,c1]).sum() / norm
            grad_img[...,c0,c1,c0] += y[...,c1] / norm
            grad_img[...,c0,c1,c1] += conv[...,c0] / norm
    grad = np.moveaxis(invmapping(grad_img), 0, 2)
    #
    return value, grad, None

def two_point_correlation_squarederror(
        xPhys: np.ndarray,
        S2_target: np.ndarray,
        rcut: None | float,
        invmapping: Callable,
        mapping: Callable,
        iso: bool | np.ndarray = True,
        **kwargs: Any) -> tuple[float, np.ndarray, None]:
    """
    Squared-error objective for matching a target two-point correlation.

    Minimises ||S2(xPhys) - S2_target||_F^2 where S2 is computed via
    :func:`two_point_correlation`.  Returns ``self_adj = None`` so the driver
    adds ``dobj`` directly without solving an adjoint problem.

    Parameters
    ----------
    xPhys : np.ndarray
        Physical densities of shape (nel, n_mat).
    S2_target : np.ndarray
        Target two-point correlation tensor of shape (n_mat, n_mat).
    rcut : None or float
        Cut-off radius passed through to :func:`two_point_correlation`.
    invmapping : Callable
        Map image/voxel arrays back to element layout.
    mapping : Callable
        Map element arrays to image/voxel layout.
    iso : bool or np.ndarray
        Isotropy flag / weight map passed to :func:`two_point_correlation`.

    Returns
    -------
    obj : float
        Frobenius squared error ||S2 - S2_target||^2.
    dobj : np.ndarray, shape (nel, n_mat)
        Gradient with respect to physical densities.
    None
        Signals that no adjoint solve is needed.
    """
    S2, dS2_dxPhys, _ = two_point_correlation(xPhys, rcut, invmapping, mapping, iso=iso)
    delta = S2 - S2_target
    obj = float(np.sum(delta ** 2))
    # dobj[e, c] = 2 * sum_{c0,c1} delta[c0,c1] * dS2[c0,c1,e,c]
    dobj = 2. * np.einsum('ij,ijkl->kl', delta, dS2_dxPhys)
    return obj, dobj, None


def two_point_correlation_image_squarederror(
        xPhys: np.ndarray,
        S2_target: np.ndarray,
        invmapping: Callable,
        mapping: Callable,
        **kwargs: Any) -> tuple[float, np.ndarray, None]:
    """
    Squared-error objective for matching a target two-point correlation image.

    The two-point correlation at lag **d** is

        S2[c0,c1](**d**) = (1/N) * sum_r  x_{c0}(**r**) * x_{c1}(**r** + **d**)

    computed via the Wiener-Khinchin theorem (FFT of the power spectrum).
    The lag d=0 is excluded from the objective because S2[c,c](0) = phi_c is
    already controlled by the volume-fraction constraint.

    Parameters
    ----------
    xPhys : np.ndarray
        Physical densities of shape (nel, n_mat).
    S2_target : np.ndarray
        Target autocorrelation image.  Accepted shapes:

        * ``(ny, nx)`` or ``(ny, nx, nz)``  — treated as the single (0,0)
          entry for n_mat=1.
        * ``(ny, nx, n_mat, n_mat)`` (2-D grid) or the 3-D equivalent —
          full material pair tensor.

        The spatial layout follows the FFT convention: index (0,...,0) is
        lag **d**=0, index (i,...) is lag **d**=(i,...) with wrap-around, so
        negative lags appear at the end of each axis.
    invmapping : Callable
        Map image/voxel arrays back to element layout.
    mapping : Callable
        Map element arrays to image/voxel layout.

    Returns
    -------
    obj : float
        sum_{d!=0, c0, c1} (S2[c0,c1](d) - S2_target[c0,c1](d))^2
    dobj : np.ndarray, shape (nel, n_mat)
        Gradient via the Wiener-Khinchin adjoint:
        dJ/dx_{c}(e) = (2/N) * [correlate(x_{c1}, delta) + convolve(x_{c0}, delta)](e)
        which for the single-material autocorrelation reduces to
        (4/N) * (x convolved with delta)(e).
    None
        Signals that no adjoint solve is needed.
    """
    x = mapping(xPhys)
    ndim = len(x.shape) - 1
    n_mat = x.shape[-1]
    axes = tuple(range(ndim))
    shape = x.shape[:ndim]
    N = int(np.prod(shape))

    # normalise S2_target to shape (spatial..., n_mat, n_mat)
    if S2_target.ndim == ndim:
        S2_target_full = S2_target[..., np.newaxis, np.newaxis]
    elif S2_target.ndim == ndim + 2:
        S2_target_full = S2_target
    else:
        raise ValueError(
            f"S2_target has {S2_target.ndim} dims; expected {ndim} or {ndim+2}.")

    # mask: exclude d=0 (volume fraction is handled by the volume constraint)
    mask = np.ones(shape)
    mask[(0,) * ndim] = 0.

    Xf = [np.fft.rfftn(x[..., c], axes=axes) for c in range(n_mat)]

    obj = 0.
    grad_img = np.zeros(shape + (n_mat,))

    for c0 in range(n_mat):
        for c1 in range(n_mat):
            # S2(d) = IFFT(conj(X_{c0}) * X_{c1})(d) / N
            S2_img = np.fft.irfftn(
                np.conj(Xf[c0]) * Xf[c1], s=shape, axes=axes).real / N
            delta = (S2_img - S2_target_full[..., c0, c1]) * mask
            obj += float(np.sum(delta ** 2))

            Df = np.fft.rfftn(delta, axes=axes)
            # dJ/dx_{c0}(e) += (2/N) * correlate(x_{c1}, delta)(e)
            #                = (2/N) * IFFT(conj(Df) * Xf[c1])(e)
            grad_img[..., c0] += np.fft.irfftn(
                np.conj(Df) * Xf[c1], s=shape, axes=axes).real * (2. / N)
            # dJ/dx_{c1}(e) += (2/N) * convolve(x_{c0}, delta)(e)
            #                = (2/N) * IFFT(Df * Xf[c0])(e)
            grad_img[..., c1] += np.fft.irfftn(
                Df * Xf[c0], s=shape, axes=axes).real * (2. / N)

    dobj = invmapping(grad_img)
    return obj, dobj, None


def gray_indicator_constraint(xPhys: np.ndarray,
                              **kwargs: Any) -> tuple[float, np.ndarray, None]:
    """
    Gray-level indicator as a constraint-compatible objective.

    Returns the Sigmund (2007) discreteness measure

        M = 4 * mean_e( xPhys_e * (1 - xPhys_e) )

    which is 0 for a fully black-and-white design and 1 when all densities
    are 0.5.  Returns ``self_adj = None`` so the driver uses the gradient
    directly without solving an adjoint problem.

    Parameters
    ----------
    xPhys : np.ndarray, shape (nel, n_mat)
        Physical densities.

    Returns
    -------
    val : float
        Gray indicator in [0, 1].
    dval : np.ndarray, shape (nel, n_mat)
        Gradient d(M)/d(xPhys) = 4 * (1 - 2*xPhys) / (nel * n_mat).
    None
        Signals that no adjoint solve is needed.
    """
    val = 4. * (xPhys * (1. - xPhys)).mean()
    dval = 4. * (1. - 2. * xPhys) / xPhys.size
    return val, dval, None


if __name__ == "__main__":

    from topoptlab.utils import map_eltoimg,map_imgtoel
    from functools import partial 
    #
    test = np.array([0]+4*[1]+2*[0]+[1]+4*[0],order="F")[:,None]
    #
    mapping = partial(map_eltoimg,
                      nelx=4,nely=3)
    invmapping = partial(map_imgtoel,
                         nelx=4,nely=3)

    constr, dconstr,_ = am_angle(xPhys=test, 
                                 p = 10.,
                                 mapping=mapping,
                                 invmapping=invmapping,
                                 ndim=2,
                                 baseplate="S")
    #
    print(constr)
    #
    print(mapping(dconstr))