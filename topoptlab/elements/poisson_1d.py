# SPDX-License-Identifier: GPL-3.0-or-later
from typing import Any

import numpy as np

def lk_poisson_1d(k: float | np.ndarray = 1.,
                  A: float | np.ndarray = 1.,
                  l: float | np.ndarray = 1.,
                  **kwargs: Any) -> np.ndarray:
    """
    Create element stiffness matrices for 1D Poisson with linear interval
    elements.

    Parameters
    ----------
    k : float or np.ndarray, shape (nels)
        heat conductivity.
    A : float or np.ndarray, shape (nels)
        cross-sectional area.
    l : float or np.ndarray, shape (nels)
        length of elements.

    Returns
    -------
    Ke : np.ndarray, shape (nels,2,2)
        element stiffness matrices.

    """
    k = np.atleast_1d(k*A/np.asarray(l, dtype=float))
    return np.column_stack((k, -k,
                            -k, k)).reshape(-1, 2, 2)

def lf_gradflux_1d(grad: float | np.ndarray,
                   k: float | np.ndarray = 1.,
                   A: float | np.ndarray = 1.,
                   **kwargs: Any) -> np.ndarray:
    """
    Compute nodal fluxes on linear interval elements due to a uniform
    gradient via analytical integration. Independent of the element length.

    Parameters
    ----------
    grad : float or np.ndarray, shape (nels)
        uniform gradient.
    k : float or np.ndarray, shape (nels)
        heat conductivity.
    A : float or np.ndarray, shape (nels)
        cross-sectional area.

    Returns
    -------
    fe : np.ndarray, shape (nels,2,1)
        nodal fluxes.

    """
    f = np.atleast_1d(k*A*np.asarray(grad, dtype=float))
    return np.column_stack((-f,
                            f)).reshape(-1, 2, 1)
