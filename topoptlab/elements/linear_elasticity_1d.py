# SPDX-License-Identifier: GPL-3.0-or-later
from typing import Any

import numpy as np

def lk_linear_elast_1d(E: float | np.ndarray = 1.,
                       A: float | np.ndarray = 1.,
                       l: float | np.ndarray = 1.,
                       **kwargs: Any) -> np.ndarray:
    """
    Create element stiffness matrices for 1D linear elasticity with linear
    interval Lagrangian elements. Identical to a 1D bar.

    Parameters
    ----------
    E : float or np.ndarray, shape (nels)
        Young's modulus.
    A : float or np.ndarray, shape (nels)
        cross-sectional area.
    l : float or np.ndarray, shape (nels)
        length of elements.

    Returns
    -------
    Ke : np.ndarray, shape (nels,2,2)
        element stiffness matrices.

    """
    k = np.atleast_1d(E*A/np.asarray(l, dtype=float))
    return np.column_stack((k, -k,
                            -k, k)).reshape(-1, 2, 2)

def lf_strain_1d(eps: float | np.ndarray,
                 E: float | np.ndarray = 1.,
                 A: float | np.ndarray = 1.,
                 **kwargs: Any) -> np.ndarray:
    """
    Compute nodal forces on linear interval Lagrangian elements due to a
    uniform strain via analytical integration. Independent of the element
    length.

    Parameters
    ----------
    eps : float or np.ndarray, shape (nels)
        uniform strain.
    E : float or np.ndarray, shape (nels)
        Young's modulus.
    A : float or np.ndarray, shape (nels)
        cross-sectional area.

    Returns
    -------
    fe : np.ndarray, shape (nels,2,1)
        nodal forces.

    """
    f = np.atleast_1d(E*A*np.asarray(eps, dtype=float))
    return np.column_stack((-f,
                            f)).reshape(-1, 2, 1)
