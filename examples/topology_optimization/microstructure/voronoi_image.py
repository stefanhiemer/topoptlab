# SPDX-License-Identifier: GPL-3.0-or-later
"""
Create a Voronoi microstructure image, e.g. as input for two-point
correlations and other statistical descriptors.

Cell centres are placed uniformly at random (Poisson-Voronoi tessellation)
in a periodic square. Every pixel belongs to the cell of the nearest centre
with respect to the (possibly anisotropic) distance

    d(x, c)^2 = (x - c)^T M (x - c),    M = I - (1 - 1/aspect^2) e e^T

where e is the unit vector at the angle angle (counter-clockwise from the
horizontal image axis). aspect > 1 elongates the cells by about aspect along
e, aspect = 1 gives the isotropic tessellation. The cell boundaries are still
straight lines. All 9 periodic images of each centre are considered, so the
tessellation is periodic also for strong anisotropy. Two structures are
available:

    - "walls": the cell walls are phase 1 (white), the cell interiors phase 0
      (black), like a 2D closed-cell foam. A pixel x in the cell of centre
      c_1 belongs to a wall if its Euclidean distance to the nearest cell
      boundary

          min_j (d(x, c_j)^2 - d(x, c_1)^2) / (2 |M (c_j - c_1)|)

      is smaller than thickness/2. The walls have the width thickness
      everywhere, also for centres close to each other.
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
    python voronoi_image.py [n] [n_cells] [mode] [thickness/volfrac] [seed] [file] [aspect] [angle]

e.g. cells elongated by 3 along the horizontal axis
    python voronoi_image.py 128 30 walls 2 0 voronoi_anisotropic 3 0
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
                  file: str = "voronoi_microstructure",
                  aspect: float = 1.,
                  angle: float = 0.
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
    aspect : float
        elongation of the cells along the direction given by angle. 1 gives
        isotropic cells.
    angle : float
        direction of elongation in degrees, counter-clockwise from the
        horizontal image axis.

    Returns
    -------
    phi : np.ndarray of shape (grid_size,grid_size)
        phase indicator in {0,1}.
    """
    rng = np.random.default_rng(seed)
    centres = rng.uniform(0., grid_size, (n_cells, 2))
    # pixel centres (row, column)
    pixels = np.indices((grid_size, grid_size)).reshape(2, -1).T + 0.5
    # metric of the anisotropic distance. Direction of elongation in (row,
    # column) coordinates, rows point downwards in the image.
    e = np.array([-np.sin(np.radians(angle)), np.cos(np.radians(angle))])
    M = np.eye(2) - (1. - 1. / aspect**2) * np.outer(e, e)
    # displacements from the 9 periodic images of a centre to the pixels.
    # Loops over the cells keep the memory at the number of pixels.
    shifts = grid_size * np.array([[i, j] for i in (-1, 0, 1)
                                          for j in (-1, 0, 1)])
    def displacements(centre):
        for k, shift in enumerate(shifts):
            yield k, pixels - centre - shift
    # nearest centre (cell label and periodic image)
    d1 = np.full(pixels.shape[0], np.inf)
    v1 = np.zeros(pixels.shape)
    label = np.zeros(pixels.shape[0], dtype=int)
    image = np.zeros(pixels.shape[0], dtype=int)
    for i, centre in enumerate(centres):
        for k, v in displacements(centre):
            dist2 = np.einsum("ni,ij,nj->n", v, M, v)
            closest = dist2 < d1
            d1[closest] = dist2[closest]
            v1[closest] = v[closest]
            label[closest] = i
            image[closest] = k
    #
    if mode == "walls":
        # Euclidean distance to the nearest cell boundary (straight line
        # between the own centre and any other centre or periodic image,
        # also of the own centre). c_j - c_1 = v_1 - v_j.
        boundary = np.full(pixels.shape[0], np.inf)
        for i, centre in enumerate(centres):
            for k, v in displacements(centre):
                dist2 = np.einsum("ni,ij,nj->n", v, M, v)
                grad = np.linalg.norm((v1 - v) @ M, axis=1)
                other = (label != i) | (image != k)
                boundary[other] = np.minimum(boundary[other],
                                             (dist2[other] - d1[other]) / \
                                             (2 * grad[other]))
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
    aspect = 1.
    angle = 0.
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
    if len(sys.argv) > 7:
        aspect = float(sys.argv[7])
    if len(sys.argv) > 8:
        angle = float(sys.argv[8])
    #
    voronoi_image(grid_size=n, n_cells=n_cells, mode=mode,
                  thickness=thickness, volfrac=volfrac, seed=seed, file=file,
                  aspect=aspect, angle=angle)
