# SPDX-License-Identifier: GPL-3.0-or-later
"""
Inverse homogenization for heat conduction in 2D: design a periodic unit cell
whose homogenized conductivity tensor CH matches a target CH0 for a given
volume fraction along the lines of

Andreassen, Erik, and Casper Schousboe Andreasen. "How to determine
composite material properties using numerical homogenization."
Computational Materials Science 83 (2014): 488-495.

The unit cell is loaded by a uniform unit temperature gradient per spatial
direction (one load case each) with periodic boundary conditions and the
temperature of a single node fixed.

Usage
-----
    python heat_conduction_2d.py [nelx] [nely] [volfrac] [rmin]
"""
import sys
import numpy as np

from topoptlab.topology_opt.driver import main
from topoptlab.fem_solvers.heat_equation import HeatEquation
from topoptlab.example_bc.heat_conduction import singlenode
from topoptlab.objectives import inverse_homogenization_flux_control
from topoptlab.filter.density_filter import DensityFilter
from topoptlab.material_interpolation import simp, simp_dx

if __name__ == "__main__":
    nelx = 50
    nely = 50
    volfrac = 0.2
    rmin = 2.5
    #
    if len(sys.argv) > 1:
        nelx = int(sys.argv[1])
    if len(sys.argv) > 2:
        nely = int(sys.argv[2])
    if len(sys.argv) > 3:
        volfrac = float(sys.argv[3])
    if len(sys.argv) > 4:
        rmin = float(sys.argv[4])
    ndim = 2
    # target conductivity tensor. NaN marks entries that do not matter. The
    # Hashin-Shtrikman upper bound for volfrac 0.5 and a void phase is 1/3.
    CH0 = np.array([[0.25, 0.],
                    [0., 0.25]])
    # imposed element field u0 = x_e @ grad of the unit gradients on the
    # (unit) reference element
    xe = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])/2
    u0 = xe @ np.eye(ndim)
    # initial guess: soft circular inclusion in the center to break the
    # symmetry of the homogeneous cell
    elx, ely = np.divmod(np.arange(nelx*nely), nely)
    r = np.hypot(elx + 0.5 - nelx/2, ely + 0.5 - nely/2)
    x0 = np.where(r < min(nelx, nely)/4, volfrac/2, volfrac)
    x0 *= volfrac/x0.mean()
    # interpolation of the conductivity. Must agree with the solver, as the
    # objective interpolates the conductivity itself.
    matinterpol_kw = {"eps": 1e-9, "penal": 3.}
    #
    main(nelx=nelx, nely=nely, volfrac=volfrac,
         problems=[HeatEquation],
         bcs=singlenode,
         solver_kw={"material_kw": {"heat conductivity": 1.0},
                    "sources_kw": {"gradient_uniform": np.eye(ndim)},
                    "pbc": True},
         obj_func=inverse_homogenization_flux_control,
         obj_kw={"u0": u0, "CH0": CH0, "results": {}},
         matinterpol=simp,
         matinterpol_dx=simp_dx,
         matinterpol_kw=matinterpol_kw,
         initial_guess={"x": x0[:, None]},
         rmin=rmin,
         ft=DensityFilter,
         filter_kw={"pbc": True},
         filter_mode="matrix",
         optimizer="mma",
         nouteriter=300,
         output_kw={"file": "inverse_homogenization_heat_2d",
                    "display": True,
                    "export": False,
                    "write_log": True,
                    "profile": False,
                    "verbosity": 20,
                    "output_movie": False,
                    "save_pdf": True})
