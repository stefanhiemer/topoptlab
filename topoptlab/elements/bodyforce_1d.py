# SPDX-License-Identifier: GPL-3.0-or-later
from typing import Any

import numpy as np

def lf_bodyforce_1d(b: float | np.ndarray = 1.,
                    A: float | np.ndarray = 1.,
                    l: float | np.ndarray = 1.,
                    **kwargs: Any) -> np.ndarray:
    """
    Compute nodal forces on linear interval Lagrangian elements due to a
    uniform bodyforce (e. g. gravity) via analytical integration.

    Parameters
    ----------
    b : float or np.ndarray, shape (nels)
        body force (e. g. density*gravity_acceleration).
    A : float or np.ndarray, shape (nels)
        cross-sectional area.
    l : float or np.ndarray, shape (nels)
        length of elements.

    Returns
    -------
    fe : np.ndarray, shape (nels,2,1)
        nodal forces.

    """
    f = np.atleast_1d(b*A*np.asarray(l, dtype=float)/2)
    return np.column_stack((f,
                            f)).reshape(-1, 2, 1)
