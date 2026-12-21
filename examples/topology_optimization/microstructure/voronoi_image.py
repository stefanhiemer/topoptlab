# SPDX-License-Identifier: GPL-3.0-or-later
"""
Create a Voronoi microstructure image, e.g. as input for two-point
correlations and other statistical descriptors.

Cell centres are placed uniformly at random (Poisson-Voronoi tessellation)
in a periodic square, distances use the minimum image convention, so the
tessellation is periodic. Two structures are available:

    - "walls": the cell walls are phase 1 (white), the cell interiors phase 0
      (black), like a 2D closed-cell foam. A pixel x in the cell of centre
      c_1 belongs to a wall if its distance to the nearest cell boundary

          min_j (|x - c_j|^2 - |x - c_1|^2) / (2 |c_j - c_1|)

      (distance to the perpendicular bisector of c_1 and c_j) is smaller
      than thickness/2. The walls have the width thickness everywhere, also
      for centres close to each other.
    - "grains": every cell is randomly assigned to phase 1 with probability
      volfrac, otherwise to phase 0, like a two-phase polycrystal. The volume
      fraction is only reached in expectation.

The output follows examples/fdm/cahnhilliard_image.py:

    - a greyscale PNG with one pixel per grid point (phi=1 -> white, phi=0 ->
      black). The PNG has 4 identical channels (RGBA), so take one channel
      when reading it back, e.g. plt.imread(file)[..., 0],
    - a .npy file with phi as float array.

Row 0 of the array is row 0 (top) of the PNG.

Usage:
    python voronoi_image.py [n] [n_cells] [mode] [thickness/volfrac] [seed] [file]
"""
import sys

import numpy as np
import matplotlib.pyplot as plt


def voronoi_image(grid_size: int = 128,
                  n_cells: int = 30,
                  mode: str = "walls",
                  thickness: float = 2.,
                  volfrac: float = 0.5,
                  seed: int = 0,
                  file: str = "voronoi_microstructure"
                  ) -> np.ndarray:
    """
    Create a periodic Voronoi microstructure and store it as greyscale image
    and as numpy array.

    Parameters
    ----------
    grid_size : int
        pixels per side.
    n_cells : int
        number of Voronoi cells.
    mode : str
        "walls" (cell walls are phase 1) or "grains" (cells randomly assigned
        to the phases).
    thickness : float
        wall thickness in pixels. Only used for mode "walls".
    volfrac : float
        probability of a cell to belong to phase 1. Only used for mode
        "grains".
    seed : int
        random seed.
    file : str
        file name without extension.

    Returns
    -------
    phi : np.ndarray of shape (grid_size,grid_size)
        phase indicator in {0,1}.
    """
    rng = np.random.default_rng(seed)
    centres = rng.uniform(0., grid_size, (n_cells, 2))
    # pixel centres (row, column)
    pixels = np.indices((grid_size, grid_size)).reshape(2, -1).T + 0.5
    # displacement from each centre to the pixels with the minimum image
    # convention for periodic boundaries. Loops over the cells keep the
    # memory at the number of pixels.
    def displacement(centre):
        d = pixels - centre
        return d - grid_size * np.round(d / grid_size)
    # nearest centre
    d1 = np.full(pixels.shape[0], np.inf)
    v1 = np.zeros(pixels.shape)
    label = np.zeros(pixels.shape[0], dtype=int)
    for i, centre in enumerate(centres):
        v = displacement(centre)
        dist = np.hypot(v[:, 0], v[:, 1])
        closest = dist < d1
        d1[closest] = dist[closest]
        v1[closest] = v[closest]
        label[closest] = i
    #
    if mode == "walls":
        # distance to the nearest cell boundary (perpendicular bisector
        # between the own centre and any other centre). c_j - c_1 = v_1 - v_j
        # with the displacements of the same periodic images.
        boundary = np.full(pixels.shape[0], np.inf)
        for i, centre in enumerate(centres):
            v = displacement(centre)
            dist2 = (v**2).sum(axis=1)
            sep = np.hypot(*(v1 - v).T)
            other = label != i
            boundary[other] = np.minimum(boundary[other],
                                         (dist2[other] - d1[other]**2) / \
                                         (2 * sep[other]))
        phi = (boundary < thickness / 2).astype(np.float64)
    elif mode == "grains":
        phases = (rng.random(n_cells) < volfrac).astype(np.float64)
        phi = phases[label]
    else:
        raise ValueError(f"Unknown mode {mode!r}. Use 'walls' or 'grains'.")
    phi = phi.reshape(grid_size, grid_size)
    #
    plt.imsave(file + ".png",
               phi,
               cmap="gray",
               vmin=0.,
               vmax=1.)
    np.save(file + ".npy", phi)
    return phi


if __name__ == "__main__":
    #
    n = 128
    n_cells = 30
    mode = "walls"
    thickness = 2.
    volfrac = 0.5
    seed = 0
    file = "voronoi_microstructure"
    #
    if len(sys.argv) > 1:
        n = int(sys.argv[1])
    if len(sys.argv) > 2:
        n_cells = int(sys.argv[2])
    if len(sys.argv) > 3:
        mode = sys.argv[3]
    if len(sys.argv) > 4:
        if mode == "walls":
            thickness = float(sys.argv[4])
        else:
            volfrac = float(sys.argv[4])
    if len(sys.argv) > 5:
        seed = int(sys.argv[5])
    if len(sys.argv) > 6:
        file = sys.argv[6]
    #
    voronoi_image(grid_size=n, n_cells=n_cells, mode=mode,
                  thickness=thickness, volfrac=volfrac, seed=seed, file=file)
