# SPDX-License-Identifier: GPL-3.0-or-later
from typing import Sequence

import numpy as np

# node labels for masked (non-rectangular) specimens
BATH = 0
SPECIMEN = 1
GLASS = 2

def cylinder_labels(shape: Sequence[int],
                    dx: float,
                    radius: float,
                    center: None | Sequence[float] = None,
                    glass_gap: None | float = None,
                    glass_axis: int = 1) -> np.ndarray:
    """
    Label the nodes of a regular grid for a cylindrical specimen that is
    immersed in a bath and wedged between two parallel glass walls.

    In 2D the specimen is a disk of the given radius. In 3D it is a cylinder
    whose axis is the last grid axis (the disk is extruded along it; the grid
    ends in that direction are closed, i.e. zero flux). If glass_gap is given,
    two parallel glass walls perpendicular to glass_axis are placed at
    center[glass_axis] +- glass_gap/2. Everything beyond the walls is glass and
    the specimen is clipped by the walls, so for glass_gap < 2*radius the
    specimen has two flat facets touching the glass. All other non-specimen
    nodes belong to the bath.

    Parameters
    ----------
    shape : sequence of int
        number of grid points per axis. len(shape) must be 2 or 3.
    dx : float
        lattice spacing.
    radius : float
        radius of the specimen.
    center : None or sequence of float
        center of the disk in physical coordinates (only the first two
        entries are used). Defaults to the center of the grid.
    glass_gap : None or float
        distance between the two glass walls. None means no glass.
    glass_axis : int
        axis perpendicular to the glass walls (0 or 1).

    Returns
    -------
    labels : np.ndarray of int, shape shape
        BATH, SPECIMEN or GLASS for every node.
    """
    shape = tuple(shape)
    coords = np.indices(shape) * dx
    if center is None:
        center = (np.array(shape[:2]) - 1) * dx / 2
    r2 = (coords[0] - center[0])**2 + (coords[1] - center[1])**2
    inside = r2 <= radius**2
    labels = np.full(shape, BATH, dtype=int)
    if glass_gap is not None:
        beyond = np.abs(coords[glass_axis] - center[glass_axis]) > glass_gap / 2
        labels[beyond] = GLASS
        inside &= ~beyond
    labels[inside] = SPECIMEN
    return labels
