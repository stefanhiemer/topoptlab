# SPDX-License-Identifier: GPL-3.0-or-later
from typing import Any

import numpy as np

def lm_cubic_1d(u: np.ndarray,
                p: float | np.ndarray = 1.,
                A: float | np.ndarray = 1.,
                l: float | np.ndarray = 1.,
                **kwargs: Any) -> np.ndarray:
    """
    Create element matrices for a cubic monomial for scalar field in 1D with
    linear interval Lagrangian elements.

    Parameters
    ----------
    u : np.ndarray, shape (nels,2) or (2)
        nodal scalar field variable.
    p : float or np.ndarray, shape (nels)
        scalar prefactor.
    A : float or np.ndarray, shape (nels)
        cross-sectional area.
    l : float or np.ndarray, shape (nels)
        length of elements.

    Returns
    -------
    Ke : np.ndarray, shape (nels,2,2)
        element matrices.

    """
    u = np.atleast_2d(u)
    v = np.atleast_1d(p*A*np.asarray(l, dtype=float))
    return v[:,None,None]*np.column_stack(((6*u[:,0]**2 + 3*u[:,0]*u[:,1] + u[:,1]**2)/30,
                                           (3*u[:,0]**2 + 4*u[:,0]*u[:,1] + 3*u[:,1]**2)/60,
                                           (3*u[:,0]**2 + 4*u[:,0]*u[:,1] + 3*u[:,1]**2)/60,
                                           (u[:,0]**2 + 3*u[:,0]*u[:,1] + 6*u[:,1]**2)/30)).reshape(-1,2,2)
