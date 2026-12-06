# SPDX-License-Identifier: GPL-3.0-or-later
from typing import Any

import numpy as np

def fk_heatexp_1d(E: float | np.ndarray,
                  a: float | np.ndarray,
                  DeltaT: None | np.ndarray = None,
                  A: float | np.ndarray = 1.,
                  **kwargs: Any) -> np.ndarray:
    """
    Create force vector for 1D heat expansion with linear interval
    Lagrangian elements. This amounts to

    int_Omega B_T @ C_v @ alpha_v @ N_T @ dOmega DeltaT

    Independent of the element length.

    Parameters
    ----------
    E : float or np.ndarray, shape (nels)
        Young's modulus.
    a : float or np.ndarray, shape (nels)
        linear heat expansion coefficient.
    DeltaT : np.ndarray shape (nels,2) or (2) or None
        difference of nodal temperatures with respect to reference temperature.
    A : float or np.ndarray, shape (nels)
        cross-sectional area.

    Returns
    -------
    fe : np.ndarray, shape (nels,2,1) or (nels,2,2)
        nodal forces due to thermal expansion or matrix that returns forces by
        fe@DeltaT.

    """
    f = np.atleast_1d(E*a*A/2)
    fe = np.column_stack((-f, -f,
                          f, f)).reshape(-1, 2, 2)
    if DeltaT is None:
        return fe
    else:
        return fe@np.atleast_2d(DeltaT)[:,:,None]
