# SPDX-License-Identifier: GPL-3.0-or-later
"""
Compare the two-point correlations S2_11(d) of phase 1 (white) of several
microstructure images (e.g. created by examples/fdm/cahnhilliard_image.py,
random_noise_image.py and voronoi_image.py).

S2 is calculated via the Wiener-Khinchin theorem (periodic boundaries), as in
correlations_cahnhilliard.py. Plotted are per image the microstructure and the
S2 map (lag 0 at the centre), and for all images together the radial average
of S2 and its normalized form

    (S2(r) - phi^2) / (phi - phi^2)

which is 1 at r = 0 and 0 for uncorrelated points, so structures with
different volume fractions phi can be compared.

Usage:
    python compare_two_point_corr.py [file1.png file2.png ...]
"""
import sys

import numpy as np
import matplotlib.pyplot as plt


def two_point_map(img: np.ndarray) -> np.ndarray:
    """
    Periodic two-point correlation map of the image via FFT.

    Parameters
    ----------
    img : np.ndarray, shape (nely,nelx)
        phase indicator of phase 1 in [0,1].

    Returns
    -------
    S2_map : np.ndarray, shape (nely,nelx)
        two-point correlation, lag 0 at the centre.
    """
    X = np.fft.rfft2(img)
    return np.fft.fftshift(np.fft.irfft2(np.conj(X) * X, s=img.shape) / \
                           img.size)


def radial_average(S2_map: np.ndarray) -> np.ndarray:
    """
    Radial average of a centred two-point correlation map up to half the
    smaller side length.

    Parameters
    ----------
    S2_map : np.ndarray, shape (nely,nelx)
        two-point correlation, lag 0 at the centre.

    Returns
    -------
    S2_r : np.ndarray, shape (rmax+1)
        radially averaged S2 for |d| = 0, 1, ..., rmax pixels.
    """
    nely, nelx = S2_map.shape
    dy, dx = np.indices(S2_map.shape)
    r = np.hypot(dy - nely // 2, dx - nelx // 2).round().astype(int)
    S2_r = np.bincount(r.ravel(), S2_map.ravel()) / np.bincount(r.ravel())
    return S2_r[:min(nely, nelx) // 2 + 1]


def compare(files: list[str],
            output: str = "two_point_corr_comparison.png") -> None:
    """
    Plot microstructures, S2 maps and radial averages of several images.

    Parameters
    ----------
    files : list of str
        greyscale PNGs written by matplotlib (RGBA with identical channels).
    output : str
        file name of the figure.

    Returns
    -------
    None
    """
    n = len(files)
    fig = plt.figure(figsize=(3.2 * n, 10.))
    grid = fig.add_gridspec(3, 2 * n)
    ax_r = fig.add_subplot(grid[2, :n])
    ax_n = fig.add_subplot(grid[2, n:])
    for i, file in enumerate(files):
        img = plt.imread(file)
        if img.ndim == 3:
            img = img[..., 0]
        img = img.astype(np.float64)
        phi = img.mean()
        S2_map = two_point_map(img)
        S2_r = radial_average(S2_map)
        name = file.rsplit("/", 1)[-1].removesuffix(".png")
        #
        ax = fig.add_subplot(grid[0, 2 * i:2 * i + 2])
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{name}\n$\\phi$ = {phi:.3f}", fontsize=9)
        ax.axis("off")
        ax = fig.add_subplot(grid[1, 2 * i:2 * i + 2])
        im = ax.imshow(S2_map, cmap="viridis")
        ax.set_title(r"$S_2^{11}(\mathbf{d})$", fontsize=9)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        #
        line, = ax_r.plot(S2_r, label=name)
        ax_r.axhline(phi**2, ls=":", c=line.get_color(), lw=0.8)
        ax_n.plot((S2_r - phi**2) / (phi - phi**2), label=name)
    #
    ax_r.set_xlabel("|d| (pixels)")
    ax_r.set_ylabel(r"$S_2^{11}$")
    ax_r.set_title(r"radial average (dotted: $\phi^2$)")
    ax_r.legend(fontsize=8)
    ax_n.axhline(0., c="gray", lw=0.8)
    ax_n.set_xlabel("|d| (pixels)")
    ax_n.set_ylabel(r"$(S_2^{11} - \phi^2)/(\phi - \phi^2)$")
    ax_n.set_title("normalized")
    ax_n.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.show()
    return


if __name__ == "__main__":
    #
    files = ["cahnhilliard_microstructure.png",
             "cahnhilliard_droplets.png",
             "random_noise_microstructure.png",
             "voronoi_microstructure.png",
             "voronoi_anisotropic.png"]
    if len(sys.argv) > 1:
        files = sys.argv[1:]
    #
    compare(files=files)
