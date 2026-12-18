# SPDX-License-Identifier: GPL-3.0-or-later
"""
Inverse homogenization for linear elasticity in 2D: design the lightest
periodic unit cell whose homogenized stiffness tensor CH (Voigt notation,
plane stress) equals a target CH0, i. e.

    min_x  volume fraction
    s.t.   CH[i,j] = CH0[i,j]  for the six independent entries.

The homogenized tensor is computed along the lines of

Andreassen, Erik, and Casper Schousboe Andreasen. "How to determine
composite material properties using numerical homogenization."
Computational Materials Science 83 (2014): 488-495.

The unit cell is loaded by a uniform unit strain per Voigt component
(eps_xx, eps_yy, gamma_xy; one load case each) with periodic boundary
conditions and the displacements of a single node fixed.

Target and material data follow the continuum example of Fig. 8 in

Sigmund, Ole. "Materials with prescribed constitutive parameters: an
inverse homogenization problem." International Journal of Solids and
Structures 31.17 (1994): 2313-2329.

There the element thickness is the design variable (stiffness linear in the
design, bounds 0.01 and 30), E = 0.91 and nu = 0.3 (plane stress, so that
E_1111 = 1 per unit thickness) and the weight (mean thickness of the unit
cell) of the result is 4.77. Normalizing the thickness by its maximum gives
the solid Young's modulus 0.91*30, no penalization (penal = 1), the lower
bound eps = 0.01/30 and the volume fraction 4.77/30 of the paper's result.
Unlike in the paper, the two entries CH[0,2] and CH[1,2] are kept as
constraints instead of enforcing the symmetry of the design about both
axes, and MMA is used instead of an optimality criteria method. MMA splits
each equality constraint into two inequalities with tolerance eps_constr.

The settings below (uniform start with 10 % noise that is mirror symmetric
about both axes of the cell, move limit 0.05, tight convergence tolerance,
no filter) were found by a small parameter study. As the start and the
target are symmetric, the sensitivities and thus the design stay symmetric
about both axes, which mimics the symmetry enforcement of the paper (there
CH[0,2] and CH[1,2] are not constrained but the design is made symmetric).
With the default move limit 0.2, starts with an inclusion or a density
filter the constraints are typically not met (the target needs thin,
hinge-like connections). As the cell is periodic, the final design is
shifted such that its center of mass lies in the center of the image
(saved as <file>_centered.pdf).

Usage
-----
    python linear_elasticity_2d.py [nelx] [nely]
"""
import sys
import numpy as np
import matplotlib.pyplot as plt

from topoptlab.convergence_criteria import max_design_change

from topoptlab.topology_opt.driver import main
from topoptlab.fem_solvers.linear_elasticity import LinearElasticity
from topoptlab.example_bc.lin_elast import singlenode
from topoptlab.objectives import vol_frac, homogenized_tensor_entry
from topoptlab.material_interpolation import simp, simp_dx
from topoptlab.utils import map_eltoimg, map_imgtoel

def center_periodic(img: np.ndarray) -> np.ndarray:
    """
    Shift the image of a periodic unit cell such that its center of mass
    (circular mean per axis) lies in the center of the image.

    Parameters
    ----------
    img : np.ndarray, shape (nely,nelx)
        image of the element densities.

    Returns
    -------
    img : np.ndarray, shape (nely,nelx)
        periodically shifted image.
    """
    for axis in range(2):
        n = img.shape[axis]
        mass = img.sum(axis=1-axis)
        angle = 2*np.pi*(np.arange(n) + 0.5)/n
        com = np.angle((mass*np.exp(1j*angle)).sum()) % (2*np.pi)
        shift = int(np.round((n-1)/2 - (com*n/(2*np.pi) - 0.5)))
        img = np.roll(img, shift, axis=axis)
    return img

if __name__ == "__main__":
    nelx = 12
    nely = 12
    # volume fraction of the initial guess (that of the paper's result)
    volfrac0 = 4.77/30.
    # tolerance of the equality constraints
    eps_constr = 1e-3
    # move limit of MMA
    move = 0.05
    # seed of the random perturbation of the initial guess
    seed = 0
    #
    if len(sys.argv) > 1:
        nelx = int(sys.argv[1])
    if len(sys.argv) > 2:
        nely = int(sys.argv[2])
    # material of the solid phase (Sigmund 1994: E = 0.91, maximum
    # thickness 30)
    material_kw = {"Young's modulus": 0.91*30., "Poisson's ratio": 0.3}
    # target stiffness tensor in Voigt notation
    CH0 = np.array([[1., 0.48, 0.],
                    [0.48, 0.25, 0.],
                    [0., 0., 0.02]])
    # imposed element displacements u0 of the unit strains eps_xx, eps_yy,
    # gamma_xy on the (unit) reference element, dofs ordered (ux, uy) per
    # node
    xe = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])/2
    x, y, zero = xe[:, 0], xe[:, 1], np.zeros(xe.shape[0])
    u0 = np.column_stack([np.column_stack([x, zero]).ravel(),
                          np.column_stack([zero, y]).ravel(),
                          np.column_stack([y/2, x/2]).ravel()])
    # initial guess: uniform with 10 % random perturbation that is mirror
    # symmetric about both axes of the cell
    rng = np.random.default_rng(seed)
    noise = rng.uniform(-1, 1, (nely, nelx))
    noise = (noise + noise[::-1] + noise[:, ::-1] + noise[::-1, ::-1])/4
    x0 = np.clip(volfrac0*(1 + 0.1*map_imgtoel(noise, nelx=nelx, nely=nely)),
                 0., 1.)
    # interpolation of the stiffness: linear in the thickness, minimum
    # thickness 0.01 of the maximum 30. Must agree with the solver, as the
    # objective interpolates the stiffness itself.
    matinterpol_kw = {"eps": 0.01/30., "penal": 1.}
    # one equality constraint per independent entry of CH
    constraints = [{"name": f"CH{i}{j}",
                    "func": homogenized_tensor_entry,
                    "type": "eq",
                    "value": CH0[i, j],
                    "eps": eps_constr,
                    "kw": {"u0": u0, "entry": (i, j)}}
                   for i, j in zip(*np.triu_indices(3))]
    #
    _, _, xPhys, _ = main(nelx=nelx, nely=nely, volfrac=None,
         problems=[LinearElasticity],
         bcs=singlenode,
         solver_kw={"material_kw": material_kw,
                    "body_forces_kw": {"strain_uniform": np.eye(3)},
                    "pbc": True},
         obj_func=vol_frac,
         obj_kw={},
         constraints=constraints,
         matinterpol=simp,
         matinterpol_dx=simp_dx,
         matinterpol_kw=matinterpol_kw,
         initial_guess={"x": x0[:, None]},
         # no filter
         rmin=1.,
         ft=-1,
         optimizer="mma",
         optimizer_kw={"move": move},
         nouteriter=1000,
         convergence_kw={"conv_tol": 1e-4,
                         "change_func": max_design_change},
         output_kw={"file": "inverse_homogenization_elasticity_2d",
                    "display": True,
                    "export": False,
                    "write_log": True,
                    "profile": False,
                    "verbosity": 20,
                    "output_movie": False,
                    "save_pdf": True})
    # final design shifted periodically to the center of the image
    img = center_periodic(map_eltoimg(xPhys[:, 0], nelx=nelx, nely=nely))
    fig, ax = plt.subplots()
    ax.imshow(-img, cmap="gray", interpolation="none", vmin=-1, vmax=0)
    ax.axis("off")
    fig.savefig("inverse_homogenization_elasticity_2d_centered.pdf",
                bbox_inches="tight")
