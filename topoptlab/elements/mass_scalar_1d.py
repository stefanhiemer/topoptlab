# SPDX-License-Identifier: GPL-3.0-or-later
from typing import Any

import numpy as np

def lm_mass_1d(p: float | np.ndarray = 1.,
               A: float | np.ndarray = 1.,
               l: float | np.ndarray = 1.,
               **kwargs: Any) -> np.ndarray:
    """
    Create mass matrices for scalar field in 1D with linear interval
    Lagrangian elements.

    Parameters
    ----------
    p : float or np.ndarray, shape (nels)
        density of element.
    A : float or np.ndarray, shape (nels)
        cross-sectional area.
    l : float or np.ndarray, shape (nels)
        length of elements.

    Returns
    -------
    Ke : np.ndarray, shape (nels,2,2)
        element mass matrices.

    """
    m = np.atleast_1d(p*A*np.asarray(l, dtype=float)/6)
    return np.column_stack((2*m, m,
                            m, 2*m)).reshape(-1, 2, 2)
