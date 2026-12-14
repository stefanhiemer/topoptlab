# SPDX-License-Identifier: GPL-3.0-or-later
from typing import Dict, Tuple

import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt

from topoptlab.fdm.labels import SPECIMEN, cylinder_labels
from topoptlab.fdm.masked_operators import (assemble_masked_operators,
                                            masked_to_grid)
from topoptlab.optimizer.gradient_descent import gradient_descent
from topoptlab.log_utils import SimpleLogger
from topoptlab.utils import default_outputkw


def analytic_c_t(ndim: int,
                 grid_size: int,
                 dx: float,
                 dt: float,
                 t_obs: int,
                 D_true: float) -> np.ndarray:
    """
    Analytic target concentration for a unit peak at x=0 diffusing over time.

    Uses the method-of-images half-space Gaussian, valid when the diffusion
    length sqrt(4*D*T) is much smaller than the domain length (grid_size-1)*dx.
    The dx prefactor ensures sum(c_t) = 1, consistent with FDM mass conservation
    for an initial condition c[0]=1 at the boundary.

    Parameters
    ----------
    ndim : int
        dimensionality of problem.
    grid_size : int
        grid points in each dimension.
    dx : float
        lattice spacing.
    dt : float
        time step size.
    t_obs : int
        observation time step.
    D_true : float
        true diffusion coefficient used to generate the target.

    Returns
    -------
    c_t : np.ndarray shape (grid_size,)*ndim
        target concentration field at time t_obs * dt.
    """
    x = np.arange(grid_size) * dx
    T = t_obs * dt
    c_t_1d = (dx / np.sqrt(np.pi * D_true * T)) * np.exp(-x**2 / (4 * D_true * T))
    return c_t_1d.reshape([grid_size] + [1] * (ndim - 1)) * np.ones(ndim * [grid_size])


def system(ops: Dict,
           D: float,
           k: float,
           c_bath: float) -> Tuple[sp.csr_matrix, np.ndarray]:
    """
    Linear right hand side dc/dt = J c + b of isotropic diffusion on the
    specimen with Dirichlet bath faces and leaky glass faces:

        J = D L - diag(k/dx * n_glass),   b = c_bath (D L_off + k/dx * n_glass).

    Parameters
    ----------
    ops : dict
        output of assemble_masked_operators.
    D : float
        diffusion coefficient.
    k : float
        leak (mass transfer) coefficient at the glass faces.
    c_bath : float
        bath concentration.

    Returns
    -------
    J : sp.csr_matrix shape (n,n)
        system matrix (also the Jacobian).
    b : np.ndarray shape (n)
        constant part.
    """
    leak = k / ops["dx"] * ops["n_glass"]
    return (D * ops["L"] - sp.diags(leak)).tocsr(), c_bath * (D * ops["L_off"] + leak)


def simulate(ops: Dict,
             c0: np.ndarray,
             D: float,
             k: float,
             c_bath: float,
             dt: float,
             n_steps: int) -> np.ndarray:
    """
    Explicit Euler time integration c_{n+1} = c_n + dt (J c_n + b).

    Parameters
    ----------
    ops : dict
        output of assemble_masked_operators.
    c0 : np.ndarray shape (n)
        initial concentration on the specimen nodes.
    D : float
        diffusion coefficient.
    k : float
        leak coefficient at the glass faces.
    c_bath : float
        bath concentration.
    dt : float
        time step size.
    n_steps : int
        number of time steps.

    Returns
    -------
    c : np.ndarray shape (n_steps+1, n)
        trajectory.
    """
    J, b = system(ops, D, k, c_bath)
    c = np.zeros((n_steps + 1, ops["n"]), dtype=c0.dtype)
    c[0] = c0
    for step in range(n_steps):
        c[step + 1] = c[step] + dt * (J @ c[step] + b)
    return c


def objective_and_gradient(ops: Dict,
                           D: float,
                           k: float,
                           c0: np.ndarray,
                           c_t: np.ndarray,
                           c_bath: float,
                           dt: float,
                           t_obs: int) -> Tuple[float, float, float, np.ndarray]:
    """
    Mean squared error of the concentration at time step t_obs and its
    gradient w.r.t. D and k by the discrete adjoint of explicit Euler:

        lam_{t_obs} = 2/N (c_{t_obs} - c_t)
        dobj/dD    += dt lam_{n+1}^T (L c_n + c_bath L_off)
        dobj/dk    += dt lam_{n+1}^T (n_glass/dx (c_bath - c_n))
        lam_n       = lam_{n+1} + dt J^T lam_{n+1}

    Parameters
    ----------
    ops : dict
        output of assemble_masked_operators.
    D : float
        diffusion coefficient.
    k : float
        leak coefficient at the glass faces.
    c0 : np.ndarray shape (n)
        initial concentration.
    c_t : np.ndarray shape (n)
        target concentration on the specimen nodes.
    c_bath : float
        bath concentration.
    dt : float
        time step size.
    t_obs : int
        time step index of the observation.

    Returns
    -------
    obj : float
        mean squared error.
    dD : float
        derivative w.r.t. D.
    dk : float
        derivative w.r.t. k.
    c : np.ndarray shape (t_obs+1, n)
        forward trajectory.
    """
    c = simulate(ops, c0, D, k, c_bath, dt, t_obs)
    J, _ = system(ops, D, k, c_bath)
    JT = J.T.tocsr()
    N = ops["n"]
    r = c[t_obs] - c_t
    obj = (r**2).sum() / N
    lam = (2. / N) * r
    dD, dk = 0., 0.
    for nt in range(t_obs - 1, -1, -1):
        dD += dt * lam @ (ops["L"] @ c[nt] + c_bath * ops["L_off"])
        dk += dt * lam @ (ops["n_glass"] / ops["dx"] * (c_bath - c[nt]))
        lam = lam + dt * (JT @ lam)
    return obj, dD, dk, c


def heat_eq_fdm(ops: Dict,
                c0: np.ndarray,
                c_t: np.ndarray,
                dt: float,
                t_obs: int,
                c_bath: float = 1.,
                D0: float = 1.,
                Dmin: float = 0.,
                Dmax: float = 10.,
                k0: float = 0.,
                fit_leak: bool = False,
                kmin: float = 0.,
                kmax: float = 10.,
                n_iter: int = 200,
                display: bool = True,
                output_kw: Dict = default_outputkw()):
    """
    Calibrates a scalar diffusion coefficient (and optionally the leak
    coefficient of the glass faces) for the diffusion equation on a masked
    specimen by minimizing sum((c(t_obs) - c_t)**2) / N via adjoint-based
    gradient descent.

    Parameters
    ----------
    ops : dict
        output of assemble_masked_operators.
    c0 : np.ndarray shape (n)
        initial concentration on the specimen nodes.
    c_t : np.ndarray shape (n)
        target concentration on the specimen nodes at observation time t_obs.
    dt : float
        time step size.
    t_obs : int
        time step index at which the observation is made.
    c_bath : float
        bath concentration.
    D0 : float
        initial diffusion coefficient.
    Dmin : float
        lower bound for diffusion coefficient.
    Dmax : float
        upper bound for diffusion coefficient.
    k0 : float
        initial (or fixed, if fit_leak is False) leak coefficient.
    fit_leak : bool
        if True, the leak coefficient is a design variable as well.
    kmin : float
        lower bound for the leak coefficient.
    kmax : float
        upper bound for the leak coefficient.
    n_iter : int
        number of optimization iterations.
    display : bool
        activate plotting during optimization.
    output_kw : dict
        logging output keywords.

    Returns
    -------
    c : np.ndarray shape (n)
        concentration at t_obs for the final parameters.
    D : float
        optimized diffusion coefficient.
    k : float
        (optimized) leak coefficient.
    hist : list
        (D, k) at each iteration.
    """
    log = SimpleLogger(file=output_kw["file"],
                       verbosity=output_kw["verbosity"])
    log.info(f"number of spatial dimensions: {len(ops['shape'])}")
    log.info("grid: " + " x ".join(str(s) for s in ops["shape"]))
    log.info(f"specimen nodes: {ops['n']}, glass faces: {int(ops['n_glass'].sum())}")
    # design variables
    x = np.array([D0, k0] if fit_leak else [D0], dtype=float)
    xmin = np.array([Dmin, kmin] if fit_leak else [Dmin])
    xmax = np.array([Dmax, kmax] if fit_leak else [Dmax])
    xold, dobjold = None, None
    hist = []
    #
    if display and len(ops["shape"]) == 2:
        plt.ion()
        fig, ax_c = plt.subplots()
        img_c = ax_c.imshow(masked_to_grid(ops, c0), cmap='hot', origin='lower',
                            vmin=0., vmax=max(c_t.max(), c_bath))
        ax_c.tick_params(axis='both', which='both',
                         bottom=False, left=False,
                         labelbottom=False, labelleft=False)
        ax_c.set_title("c")
    for iteration in np.arange(n_iter):
        D = x[0]
        k = x[1] if fit_leak else k0
        # explicit Euler is stable if dt * spectral radius(J) <= 2 (Gershgorin)
        J, _ = system(ops, D, k, c_bath)
        if dt * abs(J).sum(axis=1).max() > 2.:
            log.info("WARNING: time step may violate the stability limit.")
        obj, dD, dk, c = objective_and_gradient(ops, D, k, c0, c_t, c_bath,
                                                dt, t_obs)
        dobj = np.array([dD, dk] if fit_leak else [dD])
        #
        if display and len(ops["shape"]) == 2:
            img_c.set_array(masked_to_grid(ops, c[-1]))
            fig.canvas.draw()
            plt.pause(0.001)
        log.info("it.: {0} obj.: {1:.10f} D.: {2:.6f} k.: {3:.6f} |grad|.: {4:.2e}".format(
                 iteration, obj, D, k, np.linalg.norm(dobj)))
        if np.linalg.norm(dobj) < 1e-10:
            break
        xnew = gradient_descent(x=x, dobj=dobj, xmin=xmin, xmax=xmax,
                                xold=xold, dobjold=dobjold)
        xold, dobjold = x.copy(), dobj.copy()
        x = xnew
        hist.append((x[0], x[1] if fit_leak else k0))
    #
    if display:
        plt.close()
    D = x[0]
    k = x[1] if fit_leak else k0
    return simulate(ops, c0, D, k, c_bath, dt, t_obs)[-1], D, k, hist


if __name__ == "__main__":
    import sys
    output_kw = default_outputkw()
    output_kw["file"] = "heateq"
    ndim = 2
    n = 64
    dx = 0.5
    dt = 1e-2
    n_steps = 400
    D_true = 2.
    k_true = 0.2
    display = True
    geometry = "cylinder"
    if len(sys.argv) > 1:
        ndim = int(sys.argv[1])
    if len(sys.argv) > 2:
        n = int(sys.argv[2])
    if len(sys.argv) > 3:
        display = bool(int(sys.argv[3]))
    if len(sys.argv) > 4:
        geometry = sys.argv[4]          # "cylinder" or "square"
    if geometry not in ("cylinder", "square"):
        raise ValueError(f"geometry must be 'cylinder' or 'square', got {geometry}.")
    if ndim == 1:
        geometry = "square"
    shape = ndim * [n]
    if geometry == "square":
        # closed box, unit peak on the x=0 face, analytic half-space target
        labels = np.full(shape, SPECIMEN)
        c0_grid = np.zeros(shape)
        c0_grid[0] = 1.
        c_bath = 0.
        fit_leak = False
        ops = assemble_masked_operators(labels, dx)
        c0 = c0_grid.flat[ops["spec_inds"]]
        c_t = analytic_c_t(ndim=ndim, grid_size=n, dx=dx, dt=dt,
                           t_obs=n_steps, D_true=D_true).flat[ops["spec_inds"]]
    else:
        # dry cylindrical specimen in a bath, wedged between two glass walls
        radius = 0.4 * (n - 1) * dx
        labels = cylinder_labels(shape, dx, radius=radius, glass_gap=1.6 * radius)
        c_bath = 1.
        fit_leak = True
        ops = assemble_masked_operators(labels, dx)
        c0 = np.zeros(ops["n"])
        c_t = simulate(ops, c0, D_true, k_true, c_bath, dt, n_steps)[-1]
    c_found, D_found, k_found, hist = heat_eq_fdm(ops=ops, c0=c0, c_t=c_t,
                                                  dt=dt, t_obs=n_steps,
                                                  c_bath=c_bath,
                                                  D0=1.0, Dmin=0.1, Dmax=5.0,
                                                  k0=0.05, fit_leak=fit_leak,
                                                  kmin=0., kmax=2.,
                                                  n_iter=200,
                                                  display=display,
                                                  output_kw=output_kw)
    print(f"D_true:  {D_true:.6f}   D_found: {D_found:.6f}")
    if fit_leak:
        print(f"k_true:  {k_true:.6f}   k_found: {k_found:.6f}")
    if ndim == 2 and display:
        fig, axs = plt.subplots(1, 3, figsize=(12, 4))
        for ax, field, title in ((axs[0], c_t, f"c_t  (D_true={D_true})"),
                                 (axs[1], c_found, "c found")):
            ax.imshow(masked_to_grid(ops, field), cmap='hot', origin='lower')
            ax.set_title(title)
            ax.tick_params(axis='both', which='both',
                           bottom=False, left=False,
                           labelbottom=False, labelleft=False)
        hist = np.array(hist)
        axs[2].plot(hist[:, 0], label="D found")
        axs[2].axhline(D_true, color='r', linestyle='--', label=f"D true = {D_true}")
        if fit_leak:
            axs[2].plot(hist[:, 1], label="k found")
            axs[2].axhline(k_true, color='C1', linestyle='--', label=f"k true = {k_true}")
        axs[2].set_xlabel("iteration")
        axs[2].legend()
        plt.tight_layout()
        plt.show()
        input("Press any key...")
