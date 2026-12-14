# SPDX-License-Identifier: GPL-3.0-or-later
from typing import Dict

import numpy as np

def masked_nonlinear_diffusion(ops: Dict,
                               c: np.ndarray,
                               c_bath: float,
                               D_c: np.ndarray,
                               D_bath: float) -> np.ndarray:
    """
    Evaluate div(D(c) grad c) on the specimen nodes, where the face value of
    D is the arithmetic mean of the nodal values D(c):

        R = -sum_a G_a^T [ (A_a D_c + A_off_a D_bath) * (G_a c + G_off_a c_bath) ]

    R is linear in (D_c, D_bath), so passing c**k and c_bath**k instead yields
    the derivative of R w.r.t. the k-th coefficient of a polynomial D(c).

    Parameters
    ----------
    ops : dict
        output of assemble_masked_operators.
    c : np.ndarray shape (n)
        concentration on the specimen nodes.
    c_bath : float
        bath concentration.
    D_c : np.ndarray shape (n)
        diffusion coefficient at the specimen nodes.
    D_bath : float
        diffusion coefficient at the bath concentration.

    Returns
    -------
    R : np.ndarray shape (n)
        div(D(c) grad c).
    """
    R = np.zeros_like(c)
    for G, G_off, A, A_off in zip(ops["G"], ops["G_off"], ops["A"], ops["A_off"]):
        R -= G.T @ ((A @ D_c + A_off * D_bath) * (G @ c + G_off * c_bath))
    return R

def masked_nonlinear_diffusion_adjoint(ops: Dict,
                                       c: np.ndarray,
                                       c_bath: float,
                                       D_c: np.ndarray,
                                       D_bath: float,
                                       dD_c: np.ndarray,
                                       lam: np.ndarray) -> np.ndarray:
    """
    Transposed Jacobian of masked_nonlinear_diffusion w.r.t. c applied to a
    vector lam:

        (dR/dc)^T lam = -sum_a [ G_a^T (D_face * G_a lam)
                                 + dD_c * A_a^T (g_a * G_a lam) ]

    with D_face = A_a D_c + A_off_a D_bath and g_a = G_a c + G_off_a c_bath.

    Parameters
    ----------
    ops : dict
        output of assemble_masked_operators.
    c : np.ndarray shape (n)
        concentration on the specimen nodes.
    c_bath : float
        bath concentration.
    D_c : np.ndarray shape (n)
        diffusion coefficient at the specimen nodes.
    D_bath : float
        diffusion coefficient at the bath concentration.
    dD_c : np.ndarray shape (n)
        derivative dD/dc at the specimen nodes.
    lam : np.ndarray shape (n)
        adjoint vector.

    Returns
    -------
    JTlam : np.ndarray shape (n)
        (dR/dc)^T lam.
    """
    JTlam = np.zeros_like(lam)
    for G, G_off, A, A_off in zip(ops["G"], ops["G_off"], ops["A"], ops["A_off"]):
        Glam = G @ lam
        JTlam -= G.T @ ((A @ D_c + A_off * D_bath) * Glam)
        JTlam -= dD_c * (A.T @ ((G @ c + G_off * c_bath) * Glam))
    return JTlam
