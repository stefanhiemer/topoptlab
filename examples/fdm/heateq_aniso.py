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


def system(ops: Dict,
           D: np.ndarray,
           k: float,
           c_bath: float) -> Tuple[sp.csr_matrix, np.ndarray]:
    """
    Linear right hand side dc/dt = J c + b of anisotropic diffusion
    div(D grad c) on the specimen with Dirichlet bath faces and leaky glass
    faces:

        J = sum_ab D_ab K_ab - diag(k/dx * n_glass),
        b = c_bath (sum_ab D_ab K_off_ab + k/dx * n_glass).

    Parameters
    ----------
    ops : dict
        output of assemble_masked_operators.
    D : np.ndarray shape (ndim,ndim)
        diffusion tensor.
    k : float
        leak coefficient at the glass faces.
    c_bath : float
        bath concentration.

    Returns
    -------
    J : sp.csr_matrix shape (n,n)
        system matrix (also the Jacobian).
    b : np.ndarray shape (n)
        constant part.
    """
    ndim = D.shape[0]
    leak = k / ops["dx"] * ops["n_glass"]
    J = -sp.diags(leak)
    b = c_bath * leak
    for a in range(ndim):
        for bb in range(ndim):
            J = J + D[a, bb] * ops["K"][a][bb]
            b = b + c_bath * D[a, bb] * ops["K_off"][a][bb]
    return J.tocsr(), b


def simulate(ops: Dict,
             c0: np.ndarray,
             D: np.ndarray,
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
    D : np.ndarray shape (ndim,ndim)
        diffusion tensor.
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
                           D: np.ndarray,
                           k: float,
                           c0: np.ndarray,
                           c_t: np.ndarray,
                           c_bath: float,
                           dt: float,
                           t_obs: int) -> Tuple[float, np.ndarray, float, np.ndarray]:
    """
    Mean squared error of the concentration at time step t_obs and its
    gradient w.r.t. every entry of D (treated as independent) and k by the
    discrete adjoint of explicit Euler:

        lam_{t_obs} = 2/N (c_{t_obs} - c_t)
        dobj/dD_ab += dt lam_{n+1}^T (K_ab c_n + c_bath K_off_ab)
        dobj/dk    += dt lam_{n+1}^T (n_glass/dx (c_bath - c_n))
        lam_n       = lam_{n+1} + dt J^T lam_{n+1}

    Parameters
    ----------
    ops : dict
        output of assemble_masked_operators.
    D : np.ndarray shape (ndim,ndim)
        diffusion tensor.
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
    dD : np.ndarray shape (ndim,ndim)
        derivative w.r.t. the entries of D.
    dk : float
        derivative w.r.t. k.
    c : np.ndarray shape (t_obs+1, n)
        forward trajectory.
    """
    ndim = D.shape[0]
    c = simulate(ops, c0, D, k, c_bath, dt, t_obs)
    J, _ = system(ops, D, k, c_bath)
    JT = J.T.tocsr()
    N = ops["n"]
    r = c[t_obs] - c_t
    obj = (r**2).sum() / N
    lam = (2. / N) * r
    dD = np.zeros((ndim, ndim))
    dk = 0.
    for nt in range(t_obs - 1, -1, -1):
        for a in range(ndim):
            for b in range(ndim):
                dD[a, b] += dt * lam @ (ops["K"][a][b] @ c[nt]
                                        + c_bath * ops["K_off"][a][b])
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
    Calibrates a symmetric anisotropic diffusion tensor (and optionally the
    leak coefficient of the glass faces) on a masked specimen by minimizing
    sum((c(t_obs) - c_t)**2) / N via adjoint-based gradient descent.

    The design variables are the upper triangle of D (D_ab = D_ba), because
    the antisymmetric part of a constant tensor does not enter
    div(D grad c) and is therefore not identifiable. The gradient w.r.t. an
    off-diagonal design variable is dobj/dD_ab + dobj/dD_ba.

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
        initial value on the diagonal of the diffusion tensor.
    Dmin : float
        lower bound for the diagonal entries.
    Dmax : float
        upper bound for the diagonal entries. Off-diagonal entries are bound
        to [-Dmax, Dmax].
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
    D : np.ndarray shape (ndim,ndim)
        optimized diffusion tensor.
    k : float
        (optimized) leak coefficient.
    D_hist : list of np.ndarray
        diffusion tensor at each iteration.
    """
    ndim = len(ops["shape"])
    log = SimpleLogger(file=output_kw["file"],
                       verbosity=output_kw["verbosity"])
    log.info(f"number of spatial dimensions: {ndim}")
    log.info("grid: " + " x ".join(str(s) for s in ops["shape"]))
    log.info(f"specimen nodes: {ops['n']}, glass faces: {int(ops['n_glass'].sum())}")
    # design variables: upper triangle of D (+ k)
    iu = np.triu_indices(ndim)
    diag = iu[0] == iu[1]
    x = np.where(diag, D0, 0.)
    xmin = np.where(diag, Dmin, -Dmax)
    xmax = np.full(x.shape, Dmax)
    if fit_leak:
        x, xmin, xmax = np.append(x, k0), np.append(xmin, kmin), np.append(xmax, kmax)
    xold, dobjold = None, None
    D_hist = []
    #
    if display and ndim == 2:
        plt.ion()
        fig, ax_c = plt.subplots()
        img_c = ax_c.imshow(masked_to_grid(ops, c0), cmap='hot', origin='lower',
                            vmin=0., vmax=max(c_t.max(), c_bath))
        ax_c.tick_params(axis='both', which='both',
                         bottom=False, left=False,
                         labelbottom=False, labelleft=False)
        ax_c.set_title("c")
    for iteration in np.arange(n_iter):
        D = np.zeros((ndim, ndim))
        D[iu] = x[:len(iu[0])]
        D = D + np.triu(D, 1).T
        k = x[-1] if fit_leak else k0
        # explicit Euler is stable if dt * spectral radius(J) <= 2 (Gershgorin)
        J, _ = system(ops, D, k, c_bath)
        if dt * abs(J).sum(axis=1).max() > 2.:
            log.info("WARNING: time step may violate the stability limit.")
        obj, dD, dk, c = objective_and_gradient(ops, D, k, c0, c_t, c_bath,
                                                dt, t_obs)
        dobj = (dD + dD.T - np.diag(np.diag(dD)))[iu]
        if fit_leak:
            dobj = np.append(dobj, dk)
        #
        if display and ndim == 2:
            img_c.set_array(masked_to_grid(ops, c[-1]))
            fig.canvas.draw()
            plt.pause(0.001)
        log.info("it.: {0} obj.: {1:.10f} D: {2} k.: {3:.6f} |grad|.: {4:.2e}".format(
                 iteration, obj,
                 np.array2string(D[iu], precision=4, separator=', '),
                 k, np.linalg.norm(dobj)))
        if np.linalg.norm(dobj) < 1e-10:
            break
        xnew = gradient_descent(x=x, dobj=dobj, xmin=xmin, xmax=xmax,
                                xold=xold, dobjold=dobjold)
        xold, dobjold = x.copy(), dobj.copy()
        x = xnew
        D_hist.append(D.copy())
    #
    if display:
        plt.close()
    D = np.zeros((ndim, ndim))
    D[iu] = x[:len(iu[0])]
    D = D + np.triu(D, 1).T
    k = x[-1] if fit_leak else k0
    return simulate(ops, c0, D, k, c_bath, dt, t_obs)[-1], D, k, D_hist


if __name__ == "__main__":
    import sys
    output_kw = default_outputkw()
    output_kw["file"] = "heateq_aniso"
    ndim = 2
    n = 64
    dx = 0.5
    dt = 1e-2
    n_steps = 400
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
        D_true = np.array([[2.]])
    elif ndim == 2:
        D_true = np.array([[2., 0.5], [0.5, 1.5]])
    else:
        D_true = np.array([[2., 0.3, 0.1], [0.3, 1.5, 0.2], [0.1, 0.2, 1.]])
    shape = ndim * [n]
    if geometry == "square":
        # closed box with a point source in the center
        labels = np.full(shape, SPECIMEN)
        c0_grid = np.zeros(shape)
        c0_grid[tuple([n // 2] * ndim)] = 1.
        c_bath, k_true, fit_leak = 0., 0., False
    else:
        # dry cylindrical specimen in a bath, wedged between two glass walls
        radius = 0.4 * (n - 1) * dx
        labels = cylinder_labels(shape, dx, radius=radius, glass_gap=1.6 * radius)
        c0_grid = np.zeros(shape)
        c_bath, fit_leak = 1., True
    ops = assemble_masked_operators(labels, dx)
    c0 = c0_grid.flat[ops["spec_inds"]]
    c_t = simulate(ops, c0, D_true, k_true, c_bath, dt, n_steps)[-1]
    c_found, D_found, k_found, D_hist = heat_eq_fdm(ops=ops, c0=c0, c_t=c_t,
                                                    dt=dt, t_obs=n_steps,
                                                    c_bath=c_bath,
                                                    D0=1.0, Dmin=0.1, Dmax=5.0,
                                                    k0=0.05, fit_leak=fit_leak,
                                                    kmin=0., kmax=2.,
                                                    n_iter=300,
                                                    display=display,
                                                    output_kw=output_kw)
    print(f"D_true:\n{D_true}")
    print(f"D_found:\n{D_found}")
    if fit_leak:
        print(f"k_true:  {k_true:.6f}   k_found: {k_found:.6f}")
    if ndim == 2 and display:
        fig, axs = plt.subplots(1, 3, figsize=(12, 4))
        for ax, field, title in ((axs[0], c_t, "c_t"),
                                 (axs[1], c_found, "c found")):
            ax.imshow(masked_to_grid(ops, field), cmap='hot', origin='lower')
            ax.set_title(title)
            ax.tick_params(axis='both', which='both',
                           bottom=False, left=False,
                           labelbottom=False, labelleft=False)
        D_hist = np.array(D_hist)
        for i, (a, b) in enumerate(zip(*np.triu_indices(ndim))):
            axs[2].plot(D_hist[:, a, b], color=f"C{i}", label=f"D[{a},{b}] found")
            axs[2].axhline(D_true[a, b], color=f"C{i}", linestyle='--')
        axs[2].set_xlabel("iteration")
        axs[2].legend()
        plt.tight_layout()
        plt.show()
        input("Press any key...")
