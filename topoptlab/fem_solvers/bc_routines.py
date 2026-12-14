# SPDX-License-Identifier: GPL-3.0-or-later
from typing import Any

import numpy as np
from scipy.sparse import coo_array,csc_array,sparray,diags_array

from cvxopt import spmatrix

def split_dirichlet(K: sparray,
                    free: np.ndarray,
                    fixed: np.ndarray,
                    blocks: tuple[str, ...] = ("ff", "fd"),
                    storage: str = "full") -> dict:
    """
    Split matrix K into blocks of free (f) and Dirichlet (d) degrees of
    freedom

        [K_ff K_fd] [u_f]   [f_f]
        [K_df K_dd] [u_d] = [f_d]

    so that the free degrees of freedom follow from

        K_ff u_f = f_f - K_fd u_d

    and the reactions from

        r_d = K_df u_f + K_dd u_d - f_d .

    Parameters
    ----------
    K : scipy.sparse.sparray shape (ndof,ndof)
        matrix.
    free : np.ndarray
        indices of the free degrees of freedom.
    fixed : np.ndarray
        indices of the Dirichlet degrees of freedom.
    blocks : tuple of str
        blocks to return, any of "ff", "fd", "df", "dd". Request "df" and
        "dd" only if needed (e. g. reactions).
    storage : str
        "full" or "lower". For "lower" only the lower triangle of a symmetric
        matrix is stored: "ff" is returned as lower triangle as well, the
        other blocks are returned complete.

    Returns
    -------
    blocks : dict
        ``{"ff": K_ff, "fd": K_fd, ...}`` as scipy.sparse arrays with shapes
        (nfree,nfree), (nfree,nfixed), (nfixed,nfree), (nfixed,nfixed).
    """
    result = {}
    for block in blocks:
        if block[0] == "f":
            rows = free
        else:
            rows = fixed
        if block[1] == "f":
            cols = free
        else:
            cols = fixed
        #
        if storage == "full":
            result[block] = K[rows, :][:, cols]
        #
        elif storage == "lower":
            if block == "ff":
                result[block] = K[rows, :][:, cols]
            elif block == "dd":
                L = K[rows, :][:, cols]
                result[block] = L + L.T - diags_array(L.diagonal())
            else:
                # off-diagonal blocks have no diagonal entries of K
                result[block] = K[rows, :][:, cols] + K[cols, :][:, rows].T
        else:
            raise ValueError("Unknown storage: ", storage)
    return result

def column_array(x: Any,
                 n: int,
                 name: str) -> np.ndarray:
    """
    Convert boundary condition values to a float array with one column per
    load case.

    Parameters
    ----------
    x : None, float or array-like of shape (n) or (n,n_rhs)
        values. None means zero, a scalar applies to all n entries, 1D means
        one load case.
    n : int
        number of entries (rows).
    name : str
        name of the quantity for the error message.

    Returns
    -------
    x : np.ndarray, shape (n,1) or (n,n_rhs)
        values (possibly a read-only broadcast view).
    """
    x = np.asarray(0. if x is None else x, dtype=float)
    if x.ndim == 0:
        x = np.broadcast_to(x, (n, 1))
    elif x.ndim == 1:
        x = x.reshape(-1, 1)
    if x.ndim != 2 or x.shape[0] != n:
        raise ValueError(f"{name} has shape {x.shape}, expected ({n},) "
                         f"or ({n},n_rhs).")
    return x

def canonicalize_bc(bc: tuple | dict,
                    ndof: int,
                    bc_keys: tuple = ("u", "f", "fixed", "free", "robin", "springs")) -> dict:
    """
    Bring the boundary conditions of one field into canonical form. Called
    once when the boundary conditions are set up, so that all routines
    afterwards can rely on the shapes and types below.

    Parameters
    ----------
    bc : tuple or dict
        either the legacy tuple ``(u, f, fixed, free, springs)`` or a dict
        with the (all optional) keys

        - "u" : array (ndof) or (ndof,n_rhs), Dirichlet values at "fixed".
          Default zero.
        - "f" : array (ndof) or (ndof,n_rhs), nodal loads. Default zero.
        - "fixed" : array of int, Dirichlet dofs. Default none.
        - "free" : array of int, free dofs. Default all dofs not in
          "fixed".
        - "robin" : nodal Robin ``{"dofs": array of int, "h": float or array
          (n), "u_ext": None, float or array (n) or (n,n_rhs)}``.
        - "springs" : legacy ``[dofs, h]``, same as Robin with u_ext = 0.
    ndof : int
        number of degrees of freedom of the field.
    bc_keys : tuple of str
        allowed keys of the dict; any other key raises a ValueError (catches
        typos). The first four entries are also the names given to the first
        four entries of a legacy tuple (its fifth entry is always
        "springs").

    Returns
    -------
    bc : dict
        - "u", "f" : np.ndarray float, shape (ndof,n_rhs).
        - "fixed", "free" : np.ndarray int, sorted and unique, disjoint and
          together all dofs.
        - "robin" : None or dict with "dofs" np.ndarray int shape (n), "h"
          np.ndarray float shape (n), "u_ext" np.ndarray float shape
          (n,n_rhs). Springs are included with u_ext = 0.
        n_rhs is the number of load cases: the maximum number of columns of
        "u", "f" and "u_ext" (each must have this number of columns or 1).
    """
    if not isinstance(bc, dict):
        bc = dict(zip(bc_keys[:4] + ("springs",), bc))
    unknown = set(bc) - set(bc_keys)
    if unknown:
        raise ValueError(f"Unknown boundary condition keys: {unknown}. "
                         f"Known: {bc_keys}")
    #
    u = column_array(bc.get("u"), ndof, "u")
    f = column_array(bc.get("f"), ndof, "f")
    fixed = np.unique(np.asarray(bc.get("fixed", []), dtype=int))
    if bc.get("free") is None:
        free = np.setdiff1d(np.arange(ndof), fixed)
    else:
        free = np.unique(np.asarray(bc["free"], dtype=int))
    if np.intersect1d(fixed, free).size or \
       fixed.size + free.size != ndof:
        raise ValueError("fixed and free must be disjoint and together "
                         "contain all degrees of freedom.")
    # robin incl. springs
    robins = []
    if bc.get("springs") is not None and len(bc["springs"]) > 0:
        robins.append({"dofs": bc["springs"][0], "h": bc["springs"][1]})
    if bc.get("robin") is not None:
        robins.append(bc["robin"])
    for r in robins:
        r["dofs"] = np.asarray(r["dofs"], dtype=int).reshape(-1)
        r["h"] = np.broadcast_to(np.asarray(r["h"], dtype=float),
                                 r["dofs"].shape)
        r["u_ext"] = column_array(r.get("u_ext"), r["dofs"].shape[0],
                                  "robin u_ext")
    # number of load cases
    columns = [u.shape[1], f.shape[1]] + [r["u_ext"].shape[1] for r in robins]
    n_rhs = max(columns)
    if any(c not in (1, n_rhs) for c in columns):
        raise ValueError(f"Inconsistent number of load cases: {columns}.")
    #
    if robins:
        robin = {"dofs": np.concatenate([r["dofs"] for r in robins]),
                 "h": np.concatenate([r["h"] for r in robins]),
                 "u_ext": np.concatenate([np.broadcast_to(r["u_ext"],
                                                          (r["dofs"].shape[0], n_rhs)) \
                                          for r in robins])}
    else:
        robin = None
    return {"u": np.broadcast_to(u, (ndof, n_rhs)).copy(),
            "f": np.broadcast_to(f, (ndof, n_rhs)).copy(),
            "fixed": fixed,
            "free": free,
            "robin": robin}

def nodal_robin(dofs: np.ndarray,
                h: np.ndarray,
                u_ext: np.ndarray,
                ndof: int) -> tuple[csc_array, np.ndarray]:
    """
    Nodal Robin boundary condition: at each Robin degree of freedom i the
    flux q_i = h_i (u_i - u_ext,i) leaves the domain, which adds

        K[i,i] += h_i
        f[i]   += h_i u_ext,i .

    h_i is the lumped coefficient (e. g. heat transfer coefficient times
    tributary area or spring stiffness). With u_ext = 0 this is a spring to a
    fixed anchor. A degree of freedom listed several times gets the sum of
    its contributions. Expects the canonical form of ``canonicalize_bc``.

    Parameters
    ----------
    dofs : np.ndarray, shape (n_robin)
        global indices of the Robin degrees of freedom.
    h : np.ndarray, shape (n_robin)
        Robin coefficients.
    u_ext : np.ndarray, shape (n_robin,n_rhs)
        external values.
    ndof : int
        number of degrees of freedom.

    Returns
    -------
    R : scipy.sparse.csc_array, shape (ndof,ndof)
        diagonal matrix to add to the system matrix.
    r : np.ndarray, shape (ndof,n_rhs)
        vector to add to the right hand side.
    """
    R = coo_array((h, (dofs, dofs)), shape=(ndof, ndof)).tocsc()
    r = np.zeros((ndof, u_ext.shape[1]))
    np.add.at(r, dofs, h[:, None] * u_ext)
    return R, r

def create_constraints(bcs: dict, layout: dict) -> dict:
    """
    Static part of the Dirichlet boundary conditions of all fields of a
    solver: partition of the global degrees of freedom into free and
    Dirichlet (fixed) ones. The Dirichlet values are a term (see
    ``bc_terms``).

    Parameters
    ----------
    bcs : dict
        ``{fieldname: canonical bc}`` (see ``canonicalize_bc``).
    layout : dict
        DOF layout (see topoptlab.fem_solvers.discretization).

    Returns
    -------
    constraints : dict
        "fixed", "free" : np.ndarray of int, sorted global indices.
    """
    # fields are consecutive blocks, so sorted and unique stays
    return {"fixed": np.concatenate([bcs[name]["fixed"] + \
                                     layout["globdofs_slices"][name].start \
                                     for name in layout["names"]]),
            "free": np.concatenate([bcs[name]["free"] + \
                                    layout["globdofs_slices"][name].start \
                                    for name in layout["names"]])}

def bc_terms(bcs: dict, layout: dict, n_rhs: int) -> dict:
    """
    Terms of the boundary conditions of all fields of a solver:

    - "source": nodal loads ("nodal_loads", nodal Neumann),
    - "boundary": nodal Robin as matrix term h_i ("robin") and right hand
      side term h_i u_ext,i ("robin_ext"),
    - "constraint": Dirichlet values ("dirichlet").

    All of them are constant (``"computed": set()``). Nodal terms have the
    keys "name", "kind" ("nodal"), "type" ("matrix" or "rhs"), "row", "col",
    "dofs" (global indices), "values" (shape (n) for matrix terms, added to
    the diagonal, shape (n,n_rhs) for rhs terms), "props" (empty),
    "computed" and "dt_order". The Dirichlet term has "kind" "dirichlet"
    and "values" of shape (n,n_rhs) at "dofs".

    Parameters
    ----------
    bcs : dict
        ``{fieldname: canonical bc}`` (see ``canonicalize_bc``).
    layout : dict
        DOF layout (see topoptlab.fem_solvers.discretization).
    n_rhs : int
        number of load cases. Fields with one column are broadcast.

    Returns
    -------
    terms : dict
        ``{"source": [...], "boundary": [...], "constraint": [...]}``.
    """
    terms = {"source": [], "boundary": [], "constraint": []}
    common = {"props": {}, "computed": set(), "dt_order": 0}
    for name in layout["names"]:
        b = bcs[name]
        offset = layout["globdofs_slices"][name].start
        loaded = np.flatnonzero(np.any(b["f"] != 0., axis=1))
        if loaded.size:
            terms["source"].append({"name": "nodal_loads",
                                    "kind": "nodal",
                                    "type": "rhs",
                                    "row": name,
                                    "col": None,
                                    "dofs": loaded + offset,
                                    "values": np.broadcast_to(b["f"][loaded],
                                                              (loaded.size, n_rhs)),
                                    **common})
        if b["robin"] is not None:
            r = b["robin"]
            terms["boundary"].append({"name": "robin",
                                      "kind": "nodal",
                                      "type": "matrix",
                                      "row": name,
                                      "col": name,
                                      "dofs": r["dofs"] + offset,
                                      "values": r["h"],
                                      **common})
            terms["boundary"].append({"name": "robin_ext",
                                      "kind": "nodal",
                                      "type": "rhs",
                                      "row": name,
                                      "col": None,
                                      "dofs": r["dofs"] + offset,
                                      "values": np.broadcast_to(r["h"][:, None] * r["u_ext"],
                                                                (r["dofs"].size, n_rhs)),
                                      **common})
        if b["fixed"].size:
            terms["constraint"].append({"name": "dirichlet",
                                        "kind": "dirichlet",
                                        "type": None,
                                        "row": name,
                                        "col": None,
                                        "dofs": b["fixed"] + offset,
                                        "values": np.broadcast_to(b["u"][b["fixed"]],
                                                                  (b["fixed"].size, n_rhs)),
                                        **common})
    return terms

def convert_matrix(K: sparray,
                   solver: str) -> sparray | spmatrix:
    """
    Convert matrix to the format needed by the linear solver.

    Parameters
    ----------
    K : scipy.sparse.sparray shape (n,m)
        matrix.
    solver : str
        name of the linear solver.

    Returns
    -------
    K : scipy.sparse.sparray or cvxopt.spmatrix shape (n,m)
        converted matrix.
    """
    if "cvxopt" in solver:
        K = K.tocoo()
        K = spmatrix(K.data, K.row, K.col, size=K.shape)
    return K

def apply_bc(K: sparray, 
             solver: str,
             free: None | np.ndarray = None,
             fixed: None | np.ndarray = None) -> sparray | spmatrix:
    """
    Apply boundary conditions to matrix K. At the moment only implements 
    Dirichlet boundary conditions equal to zero.

    Parameters
    ----------
    K : scipy.sparse.sparray shape (nodf,ndof)
        matrix.
    free : np.ndarray
        indices of variables for which we solve.
    fixed : np.ndarray
        indices of variables to be set to zero.

    Returns
    -------
    K : scipy.sparse.sparray or cvxopt.spmatrix shape (ndof_new,ndof_new)
        new matrix with applied boundary conditions.
    """
    if "scipy" in solver or "topoptlab" in solver:
        #
        K = K[free, :][:, free]
    if "cvxopt" in solver:
        # remove constrained dofs from matrix and convert to coo
        K = deleterowcol(K,fixed,fixed).tocoo()
        # solve system
        K = spmatrix(K.data,K.row,K.col)
    return K

def deleterowcol(A: csc_array,
                 delrow: np.ndarray,
                 delcol: np.ndarray) -> coo_array:
    """
    Copied from the topopt_cholmod.py code by Niels Aage and Villads Egede.

    Parameters
    ----------
    A : scipy.sparse.sparray shape (nodf,ndof)
        matrix.
    delrow : np.ndarray
        rows to delete .
    delcol : np.ndarray
        columns to delete .

    Returns
    -------
    A : coo_array shape (ndof_new,ndof_new)
        new matrix with rows and columns deleted.
    """
    # Assumes that matrix is in symmetric csc form
    m = A.shape[0]
    keep = np.delete(np.arange(0, m), delrow)
    A = A[keep, :]
    keep = np.delete(np.arange(0, m), delcol)
    A = A[:, keep]
    return A.tocoo()