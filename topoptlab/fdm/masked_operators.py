# SPDX-License-Identifier: GPL-3.0-or-later
from typing import Dict

import numpy as np
import scipy.sparse as sp

from topoptlab.fdm.labels import BATH, SPECIMEN, GLASS

def assemble_masked_operators(labels: np.ndarray,
                              dx: float) -> Dict:
    """
    Assemble sparse finite-volume operators for diffusion on the specimen
    nodes of a labelled grid.

    Only SPECIMEN nodes are unknowns. Their values are stored in a vector of
    length n (C-order of the grid). Every pair of grid neighbours along axis a
    defines a face. The diffusive flux through a face is

        J_a = sum_b D_ab * g_ab,

    where g_aa = (c_plus - c_minus)/dx is the normal difference and g_ab
    (b != a) the tangential gradient, obtained by averaging the nodal central
    differences of the adjacent specimen nodes. The time derivative of node p is

        dc_p/dt = (J_a(p+1/2) - J_a(p-1/2)) / dx summed over a  = -G_a^T J_a,

    with G_a the normal-difference operator. Boundary treatment per face:

        SPECIMEN - SPECIMEN : regular face.
        SPECIMEN - BATH     : Dirichlet, the bath node carries c_bath.
        SPECIMEN - GLASS    : no diffusive face; a leak (Robin) term
                              k/dx * (c_bath - c_p) is handled by the caller via
                              the counts in "n_glass".
        grid edge           : no face, i.e. zero flux.

    For the nodal central differences, missing neighbours (glass or grid
    edge) are mirrored (ghost value = c_p) and bath neighbours carry c_bath.

    All affine parts that stem from the bath are returned for c_bath = 1 and
    have to be multiplied by the actual c_bath.

    Parameters
    ----------
    labels : np.ndarray of int
        node labels (BATH, SPECIMEN, GLASS), shape of the grid.
    dx : float
        lattice spacing.

    Returns
    -------
    ops : dict
        "shape", "dx", "n" : grid shape, spacing, number of specimen nodes.
        "spec_inds" : flat (C-order) grid indices of the specimen nodes.
        "G", "G_off" : per axis, normal difference (n_faces x n) and offset.
        "A", "A_off" : per axis, face average (n_faces x n) and offset of a
                       nodal quantity (bath side contributes via the offset).
        "K", "K_off" : K[a][b] (n x n) and offset with
                       dc/dt = sum_ab D_ab (K[a][b] c + c_bath K_off[a][b]).
        "L", "L_off" : sum_a K[a][a], i.e. the masked Laplacian.
        "n_glass" : number of glass faces of each specimen node.
    """
    shape, ndim = labels.shape, labels.ndim
    spec = labels == SPECIMEN
    n = int(spec.sum())
    idx = np.full(shape, -1, dtype=int)
    idx[spec] = np.arange(n)
    pos = np.argwhere(spec)
    s_all = np.arange(n)
    # neighbour labels / indices for every axis and direction
    nb_lab, nb_idx = {}, {}
    for ax in range(ndim):
        for sign in (1, -1):
            q = pos.copy()
            q[:, ax] += sign
            ingrid = (q[:, ax] >= 0) & (q[:, ax] < shape[ax])
            lab = np.full(n, -1, dtype=int)
            ind = np.full(n, -1, dtype=int)
            lab[ingrid] = labels[tuple(q[ingrid].T)]
            ind[ingrid] = idx[tuple(q[ingrid].T)]
            nb_lab[ax, sign], nb_idx[ax, sign] = lab, ind
    # glass faces per node
    n_glass = np.zeros(n)
    for key in nb_lab:
        n_glass += nb_lab[key] == GLASS
    # nodal central differences N[b] c + c_bath N_off[b]
    N, N_off = [], []
    for b in range(ndim):
        rows, cols, vals = [], [], []
        off = np.zeros(n)
        for sign in (1, -1):
            lab, ind = nb_lab[b, sign], nb_idx[b, sign]
            w = sign / (2 * dx)
            m = lab == SPECIMEN
            rows.append(s_all[m]); cols.append(ind[m]); vals.append(np.full(m.sum(), w))
            off[lab == BATH] += w
            m = (lab != SPECIMEN) & (lab != BATH)
            rows.append(s_all[m]); cols.append(s_all[m]); vals.append(np.full(m.sum(), w))
        N.append(sp.csr_matrix((np.concatenate(vals),
                                (np.concatenate(rows), np.concatenate(cols))),
                               shape=(n, n)))
        N_off.append(off)
    # faces per axis
    G, G_off, A, A_off, T = [], [], [], [], []
    for ax in range(ndim):
        # interior faces: minus node s, plus node its +ax neighbour
        m_int = nb_lab[ax, 1] == SPECIMEN
        lo, hi = s_all[m_int], nb_idx[ax, 1][m_int]
        # bath faces: bath above (sign +1) or below (sign -1) the specimen node
        b_hi = s_all[nb_lab[ax, 1] == BATH]
        b_lo = s_all[nb_lab[ax, -1] == BATH]
        n_int, n_hi, n_lo = lo.shape[0], b_hi.shape[0], b_lo.shape[0]
        nf = n_int + n_hi + n_lo
        f_int = np.arange(n_int)
        f_hi = n_int + np.arange(n_hi)
        f_lo = n_int + n_hi + np.arange(n_lo)
        rows = np.concatenate([f_int, f_int, f_hi, f_lo])
        cols = np.concatenate([lo, hi, b_hi, b_lo])
        # normal difference
        G.append(sp.csr_matrix((np.concatenate([np.full(n_int, -1 / dx),
                                                np.full(n_int, 1 / dx),
                                                np.full(n_hi, -1 / dx),
                                                np.full(n_lo, 1 / dx)]),
                                (rows, cols)), shape=(nf, n)))
        G_off.append(np.concatenate([np.zeros(n_int),
                                     np.full(n_hi, 1 / dx),
                                     np.full(n_lo, -1 / dx)]))
        # arithmetic face average of a nodal quantity (bath node included)
        A.append(sp.csr_matrix((np.full(rows.shape[0], 0.5), (rows, cols)),
                               shape=(nf, n)))
        A_off.append(np.concatenate([np.zeros(n_int), np.full(n_hi + n_lo, 0.5)]))
        # face average of tangential gradients (only specimen nodes have one)
        T.append(sp.csr_matrix((np.concatenate([np.full(2 * n_int, 0.5),
                                                np.ones(n_hi + n_lo)]),
                                (rows, cols)), shape=(nf, n)))
    # dc/dt = sum_ab D_ab (K_ab c + c_bath K_off_ab)
    K = [[None] * ndim for _ in range(ndim)]
    K_off = [[None] * ndim for _ in range(ndim)]
    for a in range(ndim):
        for b in range(ndim):
            if a == b:
                Gab, gab = G[a], G_off[a]
            else:
                Gab, gab = T[a] @ N[b], T[a] @ N_off[b]
            K[a][b] = (-G[a].T @ Gab).tocsr()
            K_off[a][b] = -G[a].T @ gab
    return {"shape": shape, "dx": dx, "n": n,
            "spec_inds": np.flatnonzero(spec),
            "G": G, "G_off": G_off, "A": A, "A_off": A_off,
            "K": K, "K_off": K_off,
            "L": sum(K[a][a] for a in range(ndim)).tocsr(),
            "L_off": sum(K_off[a][a] for a in range(ndim)),
            "n_glass": n_glass}

def masked_to_grid(ops: Dict,
                   c: np.ndarray,
                   fill: float = np.nan) -> np.ndarray:
    """
    Scatter a specimen vector to the full grid (e.g. for plotting).

    Parameters
    ----------
    ops : dict
        output of assemble_masked_operators.
    c : np.ndarray shape (n)
        values on the specimen nodes.
    fill : float
        value assigned to non-specimen nodes.

    Returns
    -------
    c_grid : np.ndarray shape ops["shape"]
        field on the grid.
    """
    c_grid = np.full(ops["shape"], fill, dtype=c.dtype)
    c_grid.flat[ops["spec_inds"]] = c
    return c_grid
