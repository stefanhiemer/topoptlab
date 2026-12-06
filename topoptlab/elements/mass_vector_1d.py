# SPDX-License-Identifier: GPL-3.0-or-later
from typing import Any

import numpy as np

from topoptlab.elements.mass_scalar_1d import lm_mass_1d as _lm_mass_scalar_1d

def lm_mass_1d(p: float | np.ndarray = 1.,
               A: float | np.ndarray = 1.,
               l: float | np.ndarray = 1.,
               **kwargs: Any) -> np.ndarray:
    """
    Create mass matrices for vector field in 1D with linear interval
    Lagrangian elements. In 1D a vector field has only one component, so
    this is identical to the mass matrix of a scalar field.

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
    return _lm_mass_scalar_1d(p=p, A=A, l=l)
