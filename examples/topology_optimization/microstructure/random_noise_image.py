# SPDX-License-Identifier: GPL-3.0-or-later
"""
Create a random noise microstructure image, e.g. as input for two-point
correlations and other statistical descriptors.

White Gaussian noise is smoothed with a periodic Gaussian kernel of standard
deviation sigma (in pixels, via FFT) to give a Gaussian random field with a
length scale. The field is either

    - thresholded at the quantile that gives the volume fraction volfrac
      (binary two-phase structure). sigma = 0 gives uncorrelated pixels.
    - mapped to grey values in [0,1] via the normal cumulative distribution
      function, shifted such that the expected mean is volfrac.

The output follows examples/fdm/cahnhilliard_image.py:

    - a greyscale PNG with one pixel per grid point (phi=1 -> white, phi=0 ->
      black). The PNG has 4 identical channels (RGBA), so take one channel
      when reading it back, e.g. plt.imread(file)[..., 0],
    - a .npy file with phi as float array.

Row 0 of the array is row 0 (top) of the PNG. The field is periodic,
consistent with FFT based correlations.

Usage:
    python random_noise_image.py [n] [sigma] [volfrac] [seed] [threshold] [file]
"""
import sys

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import ndtr, ndtri


def random_noise_image(grid_size: int = 128,
                       sigma: float = 3.,
                       volfrac: float = 0.5,
                       seed: int = 0,
                       threshold: bool = True,
                       file: str = "random_noise_microstructure"
                       ) -> np.ndarray:
    """
    Create a periodic random noise microstructure and store it as greyscale
    image and as numpy array.

    Parameters
    ----------
    grid_size : int
        pixels per side.
    sigma : float
        standard deviation of the Gaussian smoothing kernel in pixels. 0 means
        no smoothing (uncorrelated pixels).
    volfrac : float
        volume fraction of phase 1 (white). Exact for the thresholded image,
        expected value for the grey image.
    seed : int
        random seed.
    threshold : bool
        if True, return a binary image, otherwise grey values in [0,1].
    file : str
        file name without extension.

    Returns
    -------
    phi : np.ndarray of shape (grid_size,grid_size)
        phase indicator in [0,1].
    """
    rng = np.random.default_rng(seed)
    field = rng.standard_normal((grid_size, grid_size))
    # periodic Gaussian smoothing: Fourier transform of the Gaussian kernel
    # with standard deviation sigma (frequencies in cycles per pixel)
    if sigma > 0:
        k = np.fft.fftfreq(grid_size)
        k2 = k[:, None]**2 + k[None, :]**2
        field = np.fft.ifft2(np.fft.fft2(field) * \
                             np.exp(-2 * (np.pi * sigma)**2 * k2)).real
    # standardize
    field = (field - field.mean()) / field.std()
    if threshold:
        phi = (field > np.quantile(field, 1. - volfrac)).astype(np.float64)
    else:
        # E[Phi(z + a)] = Phi(a/sqrt(2)) for z ~ N(0,1)
        phi = ndtr(field + np.sqrt(2.) * ndtri(volfrac))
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
    sigma = 3.
    volfrac = 0.5
    seed = 0
    threshold = True
    file = "random_noise_microstructure"
    #
    if len(sys.argv) > 1:
        n = int(sys.argv[1])
    if len(sys.argv) > 2:
        sigma = float(sys.argv[2])
    if len(sys.argv) > 3:
        volfrac = float(sys.argv[3])
    if len(sys.argv) > 4:
        seed = int(sys.argv[4])
    if len(sys.argv) > 5:
        threshold = bool(int(sys.argv[5]))
    if len(sys.argv) > 6:
        file = sys.argv[6]
    #
    random_noise_image(grid_size=n, sigma=sigma, volfrac=volfrac, seed=seed,
                       threshold=threshold, file=file)
