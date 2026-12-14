# SPDX-License-Identifier: GPL-3.0-or-later
from collections.abc import Callable

from itertools import product

import numpy as np
from scipy.sparse import coo_array,csc_array
from scipy.special import roots_jacobi

from topoptlab.elements.bilinear_quadrilateral import shape_functions

def assemble_matrix(sK: np.ndarray,
                    iK: np.ndarray,
                    jK: np.ndarray,
                    ndof: int,
                    solver: str,
                    springs: None | list
                    ) -> csc_array:
    """
    Assemble matrix from indices.

    Parameters
    ----------
    sK : np.ndarray
        element degree of freedom matrix.
    sK : np.ndarray
        matrix values.
    iK : np.ndarray
        matrix row indices.
    jK : np.ndarray
        matrix column indices.
    ndof : int
        number of degrees of freedom
    solver : str
        solver used to solve the linear system.
    springs : list
        contains two np.ndarrays. The first one contains the indices of the
        degrees of freedom to which the springs are attached. The second one
        contains the spring constants.

    Returns
    -------
    M : scipy.sparse.csc_array, shape (ndof,ndof)
        assembled matrix.
    """
    #
    M = coo_array((sK, (iK, jK)), shape=(ndof, ndof)).tocsc()
    # attach springs to dofs if there
    if springs:
        inds,spring_const = springs
        for i,k in zip(inds,spring_const):
            M[i,i] += k
    return M

def create_edofMat_from_nodes(nodes: np.ndarray,
                              nnode_dof: int) -> np.ndarray:
    """
    Element degree of freedom matrix from the node numbers of each element.
    The degrees of freedom of node n are nnode_dof*n + i with i in
    [0, nnode_dof), the element dofs are ordered node by node (same
    convention as the create_edofMat routines of the elements for regular
    meshes, which are faster there).

    Parameters
    ----------
    nodes : np.ndarray, shape (nel,n_nodes_el)
        node numbers of each element (e. g. "elnodes" of a mesh from file).
    nnode_dof : int
        number of degrees of freedom per node.

    Returns
    -------
    edofMat : np.ndarray, shape (nel,n_nodes_el*nnode_dof)
        element degree of freedom matrix.
    """
    return (nnode_dof*nodes[:, :, None] + \
            np.arange(nnode_dof)[None, None, :]).reshape(nodes.shape[0], -1)

def create_matrixinds(edofMat: np.ndarray,
                      mode: str = "full") -> tuple[np.ndarray,np.ndarray]:
    """
    Create matrix indices to set up FE linear system / matrix.

    Parameters
    ----------
    edofMat : np.ndarray (nel,n_nodedof)
        element degree of freedom matrix.
    mode : str
        construct .

    Returns
    -------
    iM : np.ndarray shape (N)
        row indices for matrix construction.
    jM : np.ndarray shape (N)
        column indices for matrix construction.
    """
    #
    if mode == "full":
        iM = np.tile(edofMat,edofMat.shape[1])
        jM = np.repeat(edofMat,edofMat.shape[1])
    elif mode == "lower":
        #
        iM = [edofMat[:,i:] for i in np.arange(edofMat.shape[1])]
        iM = np.column_stack(iM)
        #
        jM = np.repeat(edofMat,np.arange(edofMat.shape[1],0,-1),axis=1)
        # sort
        mask = iM < jM
        iM[mask],jM[mask] = jM[mask],iM[mask]
    return iM.reshape(np.prod(iM.shape)),jM.reshape(np.prod(iM.shape))

def append_multipliers(edofMat: np.ndarray,
                       ndof: int,
                       n_mult: int = 1) -> np.ndarray:
    """
    Append element-wise Lagrange multiplier degrees of freedom to an element
    degree of freedom matrix for mixed/saddle point formulations. The
    multipliers are numbered after the ndof primary degrees of freedom, i. e.
    multiplier j of element e has index ndof + e*n_mult + j.

    Parameters
    ----------
    edofMat : np.ndarray, shape (nel,n_eldof)
        element degree of freedom matrix of the primary field.
    ndof : int
        total number of primary degrees of freedom.
    n_mult : int
        number of multipliers per element.

    Returns
    -------
    edofMat : np.ndarray, shape (nel,n_eldof+n_mult)
        extended element degree of freedom matrix.
    """
    #
    nel = edofMat.shape[0]
    mult = ndof + np.arange(nel*n_mult,
                            dtype=edofMat.dtype).reshape(nel, n_mult)
    return np.column_stack((edofMat, mult))

def update_indices(indices: np.ndarray,
                   fixed: np.ndarray, 
                   mask: np.ndarray) -> np.ndarray:
    """
    Update the indices for the stiffness matrix construction by kicking out
    the fixed degrees of freedom and renumbering the indices. This is useful
    only if just one set of boundary conditions needs to be solved.

    Parameters
    ----------
    indices : np.ndarray
        indices of degrees of freedom used to construct the stiffness matrix.
    fixed : np.ndarray
        indices of fixed degrees of freedom.
    mask : np.ndarray
        mask to kick out fixed degrees of freedom.

    Returns
    -------
    indices : np.ndarray
        updated indices.

    """
    val, ind = np.unique(indices,return_inverse=True)

    _mask = ~np.isin(val, fixed)
    val[_mask] = np.arange(_mask.sum())

    return val[ind][mask]

def interpolate(ue: np.ndarray, xi: np.ndarray, eta: np.ndarray,
                zeta: None | np.ndarray = None,
                shape_functions: Callable = shape_functions) -> np.ndarray:
    """
    Interpolate node values in each element. Coordinates are assumed to be
    in the reference domain.

    Parameters
    ----------
    ue : np.ndarray,shape (nels,nedof).
        node values used for interpolation.
    xi : np.ndarray
        x coordinate of shape (nels). Coordinates are assumed to be
        in the reference domain.
    eta : np.ndarray
        y coordinate of shape (ncoords). Coordinates are assumed to be
        in the reference domain.
    zeta : np.ndarray or None
        z coordinate of shape (ncoords). Coordinates are assumed to be
        in the reference domain.
    shape_functions : callable
        shape functions of respective element
    Returns
    -------
    u : np.ndarray, shape (nels,nnodedof)
        interpolated state variable.

    """
    # interpolate
    interpolation = shape_functions(xi=xi,eta=eta,zeta=zeta)
    # get parameters for reshaping to desired end shape
    nshapef = interpolation.shape[1]
    nnodedof = int(ue.shape[1]/nshapef)
    u = ue * np.repeat(interpolation, nnodedof)[None,:]
    u = u.dot(np.tile(np.eye(nnodedof),(nshapef,1)))
    return u

def get_integrpoints(ndim: int, nq: int, 
                     method: str | Callable) -> tuple[np.ndarray,np.ndarray]:
    """
    Get integration points and weights for numerical quadrature of integrals in
    interval [-1,1].

    Parameters
    ----------
    ndim : int
        number of spatial dimensions.
    nq : int
        number of integration/quadrature points.
    method : str or callable
        name of quadrature method or function/callable that returns coordinates of
        quadrature points and weights. Currently only 'gauss-legendre', 
        'gauss-lobatto', 'gauss-hermite', 'gauss-chebyshev' and 
        'gauss-laguerre' are supported.

    Returns
    -------
    x : np.ndarray, shape (nq,ndim)
        coordinates of quadrature point.
    w : np.ndarray, shape (nq)
        weight of quadrature points.
    """
    if method == "gauss-legendre":
        x,w = np.polynomial.legendre.leggauss(nq)
    elif method == "gauss-lobatto":
        x = np.array( [-1.]+[0]*(nq-2)+[1.] )
        w = np.array( [2./ (nq*(nq-1))]+[0]*(nq-2)+[2./ (nq*(nq-1))] )
        x[1:-1], w[1:-1] = roots_jacobi(n=nq-2, 
                                        alpha=1, 
                                        beta=1,
                                        mu=False)
        w[1:-1] = w[1:-1] / (1 - x[1:-1]**2)
    elif method == "gauss-hermite":
        x,w = np.polynomial.hermite.hermgauss(nq)
    elif method == "gauss-chebyshev":
        x,w = np.polynomial.chebyshev.chebgauss(nq)
    elif method == "gauss-laguerre":
        x,w = np.polynomial.laguerre.laggauss(nq)
    elif hasattr(method, '__call__'):
        x,w = method(nq)
    else:
        raise ValueError("Invalid quadrature method.")
    # generate grid of points
    x = np.array(list(product(x,repeat=ndim)))
    w = np.prod(np.array(list(product(w,repeat=ndim))),axis=1)
    return x,w
