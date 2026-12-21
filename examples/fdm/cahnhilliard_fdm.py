# SPDX-License-Identifier: GPL-3.0-or-later
from multiprocessing import Pool

import numpy as np
import matplotlib.pyplot as plt

from topoptlab.fdm.stencils import laplacian_2d,laplacian_3d

def cahn_hilliard_fdm(ndim=2, grid_size=128,
                      dx=1.0, dt=0.01,
                      gamma=1.0, M=1.0,
                      n_steps=1000,
                      display=True,
                      seed=0,
                      c0=0.,
                      dtype=np.float32):
    """
    Solves the Cahn-Hilliard equation using finite differences via operator 
    split and explicit time integration.

    Parameters
    ----------
    ndim : int
        ndimensionality of problem.
    grid_size : int
        grid points in each ndimension.
    dx : float
        spatial step size.
    dt : float
        time step size.
    gamma : float 
        interfacial width
    M : float 
        mobility 
    n_steps : int 
        number of time steps
    display : bool
        if True, plot the concentration field during the simulation (2D).
    seed : int
        random seed for the initial condition.
    c0 : float
        mean concentration (conserved). c0 = 0 (critical quench) gives a
        bicontinuous structure, off-critical values inside the spinodal
        (|c0| < 1/sqrt(3)) droplets of the minority phase.
    dtype : type
        floating point type of the fields.

    Returns
    -------
    c : np.ndarray of shape (grid_size)*ndim
        final concentration.

    """
    # fetch laplacian operator
    if ndim == 2:
        laplacian = laplacian_2d
    elif ndim == 3:
        laplacian = laplacian_3d
    # set random seed
    np.random.seed(seed)
    # grid and initial condition
    if ndim == 2:
        c = np.random.rand(grid_size, grid_size) * 0.01
    elif ndim == 3:
        c = np.random.rand(grid_size, grid_size, grid_size) * 0.01
    else:
        raise ValueError("Only 2D and 3D cases are supported.")
    c = (c - c.mean() + c0).astype(dtype)
    # time-stepping loop
    mu = np.zeros(c.shape,dtype=dtype)
    for step in np.arange(n_steps):
        # compute chemical potential
        mu[:] =  c**3 - c - gamma * laplacian(f=c,dx=dx)
        # update concentration
        c[:] += dt * M * laplacian(f=mu,dx=dx)
        # plot concentration field for 2D
        if ndim == 2 and (step+1) % (n_steps // 100) == 0 and display:
            plt.imshow(c, cmap='RdBu', origin='lower')
            plt.colorbar(label='Concentration')
            plt.title(f"Step {step}")
            plt.pause(0.001)
            plt.clf()
        if (step+1) % (n_steps // 100) == 0:
            print("time.: {0:.10f} min(c).: {1:.10f} max(c).: {2:.10f} volfrac.: {3:.10f}".format(
                         dt*(step+1), c.min(), c.max(), np.mean(c) * dx**ndim))
    #
    print("final time.: {0:.10f} min(c).: {1:.10f} max(c).: {2:.10f} volfrac.: {3:.10f}".format(
                 dt*(step+1), c.min(), c.max(), np.mean(c) * dx**ndim))
    # final plot concentration field
    if ndim == 2 and display:
        plt.imshow(c, cmap='RdBu', origin='lower')
        plt.colorbar(label='Concentration')
        plt.title("Final Step")
        plt.show()
    elif ndim == 3:
        print("Simulation complete. Use 3D visualization tools to analyze results.")

    return c
    
if __name__ == "__main__":
    #
    ndim = 2
    n = 64
    display=True
    #
    import sys
    if len(sys.argv)>1:
        ndim = int(sys.argv[1])
    if len(sys.argv)>2:
        n = int(sys.argv[2])
    if len(sys.argv)>3:
        display = bool(int(sys.argv[3]))
    # 
    cahn_hilliard_fdm(ndim=ndim, grid_size=n,
                     dx=1., dt=0.02,
                     gamma=0.5, M=1.,
                     n_steps=int(1e4),
                     display=display)
