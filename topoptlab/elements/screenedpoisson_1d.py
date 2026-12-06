# SPDX-License-Identifier: GPL-3.0-or-later
from typing import Any

import numpy as np

from topoptlab.elements.poisson_1d import lk_poisson_1d
from topoptlab.elements.mass_scalar_1d import lm_mass_1d

def lk_screened_poisson_1d(k: float | np.ndarray = 1.,
                           A: float | np.ndarray = 1.,
                           l: float | np.ndarray = 1.,
                           **kwargs: Any) -> np.ndarray:
    """
    Create element stiffness matrices for screened 1D Poisson with linear
    interval elements.

    Parameters
    ----------
    k : float or np.ndarray, shape (nels)
        analogous to heat conductivity. k is the squared filter radius if used
        for the 'Helmholtz' filter.
    A : float or np.ndarray, shape (nels)
        cross-sectional area.
    l : float or np.ndarray, shape (nels)
        length of elements.

    Returns
    -------
    Ke : np.ndarray, shape (nels,2,2)
        element stiffness matrices.

    """
    return lk_poisson_1d(k=k, A=A, l=l) + lm_mass_1d(p=1., A=A, l=l)
