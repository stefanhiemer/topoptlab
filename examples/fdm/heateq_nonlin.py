# SPDX-License-Identifier: GPL-3.0-or-later
from typing import Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt

from topoptlab.fdm.labels import SPECIMEN, BATH, cylinder_labels
from topoptlab.fdm.masked_operators import (assemble_masked_operators,
                                            masked_to_grid)
from topoptlab.fdm.diffusion import (masked_nonlinear_diffusion,
                                     masked_nonlinear_diffusion_adjoint)
from topoptlab.optimizer.gradient_descent import gradient_descent
from topoptlab.log_utils import SimpleLogger
from topoptlab.utils import default_outputkw


def _eval_D(theta: np.ndarray, c: np.ndarray) -> np.ndarray:
    """D(c; theta) = sum_k theta[k] * c^k."""
    D = np.zeros_like(c)
    for k, tk in enumerate(theta):
        D = D + tk * c**k
    return D


def _eval_Dprime(theta: np.ndarray, c: np.ndarray) -> np.ndarray:
    """dD/dc = sum_{k>=1} k * theta[k] * c^(k-1)."""
    Dp = np.zeros_like(c)
    for k, tk in enumerate(theta):
        if k > 0:
            Dp = Dp + k * tk * c**(k - 1)
    return Dp


def rhs(ops: Dict,
        c: np.ndarray,
        theta: np.ndarray,
        k: float,
        c_bath: float) -> np.ndarray:
    """
    Right hand side dc/dt = div(D(c) grad c) + k/dx n_glass (c_bath - c).

    Parameters
    ----------
    ops : dict
        output of assemble_masked_operators.
    c : np.ndarray shape (n)
        concentration on the specimen nodes.
    theta : np.ndarray shape (n_terms)
        polynomial coefficients of D(c).
    k : float
        leak coefficient at the glass faces.
    c_bath : float
        bath concentration.

    Returns
    -------
    R : np.ndarray shape (n)
        time derivative of c.
    """
    return masked_nonlinear_diffusion(ops, c, c_bath,
                                      _eval_D(theta, c),
                                      _eval_D(theta, np.array(c_bath))) \
        + k / ops["dx"] * ops["n_glass"] * (c_bath - c)


def simulate(ops: Dict,
             c0: np.ndarray,
             theta: np.ndarray,
             k: float,
             c_bath: float,
             dt: float,
             n_steps: int) -> np.ndarray:
    """
    Explicit Euler time integration c_{n+1} = c_n + dt R(c_n).

    Parameters
    ----------
    ops : dict
        output of assemble_masked_operators.
    c0 : np.ndarray shape (n)
        initial concentration on the specimen nodes.
    theta : np.ndarray shape (n_terms)
        polynomial coefficients of D(c).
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
    c = np.zeros((n_steps + 1, ops["n"]), dtype=c0.dtype)
    c[0] = c0
    for step in range(n_steps):
        c[step + 1] = c[step] + dt * rhs(ops, c[step], theta, k, c_bath)
    return c


def adjoint_sweep(ops: Dict,
                  c: np.ndarray,
                  theta: np.ndarray,
                  k: float,
                  c_bath: float,
                  dt: float,
                  seeds: Dict[int, np.ndarray]) -> Tuple[np.ndarray, float]:
    """
    Discrete adjoint of explicit Euler for c_{n+1} = c_n + dt R(c_n; theta, k).
    The adjoint vector lam_n = d obj / d c_n is propagated backwards,

        lam_n = seed_n + lam_{n+1} + dt (dR/dc(c_n))^T lam_{n+1},

    and the parameter gradients are accumulated as

        dobj/dtheta_j += dt lam_{n+1}^T div(c_n^j grad c_n)
        dobj/dk       += dt lam_{n+1}^T n_glass/dx (c_bath - c_n).

    Parameters
    ----------
    ops : dict
        output of assemble_masked_operators.
    c : np.ndarray shape (n_steps+1, n)
        forward trajectory.
    theta : np.ndarray shape (n_terms)
        polynomial coefficients of D(c).
    k : float
        leak coefficient at the glass faces.
    c_bath : float
        bath concentration.
    dt : float
        time step size.
    seeds : dict
        time step index -> d obj / d c_n (explicit dependence of the
        objective on the state at that time step).

    Returns
    -------
    dtheta : np.ndarray shape (n_terms)
        derivative w.r.t. theta.
    dk : float
        derivative w.r.t. k.
    """
    n_steps = max(seeds)
    leak = k / ops["dx"] * ops["n_glass"]
    lam = seeds[n_steps].copy()
    dtheta = np.zeros(theta.shape[0])
    dk = 0.
    D_bath = _eval_D(theta, np.array(c_bath))
    for nt in range(n_steps - 1, -1, -1):
        cn = c[nt]
        # parameter derivatives (R is linear in the nodal values of D)
        for j in range(theta.shape[0]):
            dtheta[j] += dt * lam @ masked_nonlinear_diffusion(ops, cn, c_bath,
                                                               cn**j, c_bath**j)
        dk += dt * lam @ (ops["n_glass"] / ops["dx"] * (c_bath - cn))
        # propagate adjoint
        JTlam = masked_nonlinear_diffusion_adjoint(ops, cn, c_bath,
                                                   _eval_D(theta, cn), D_bath,
                                                   _eval_Dprime(theta, cn), lam)
        lam = lam + dt * (JTlam - leak * lam)
        if nt in seeds:
            lam = lam + seeds[nt]
    return dtheta, dk


def objective_and_gradient(ops: Dict,
                           theta: np.ndarray,
                           k: float,
                           c0: np.ndarray,
                           c_t: np.ndarray,
                           c_bath: float,
                           dt: float,
                           t_obs: int) -> Tuple[float, np.ndarray, float, np.ndarray]:
    """
    Mean squared error of the concentration at t_obs, sum((c - c_t)**2) / N,
    and its gradient w.r.t. theta and k.

    Parameters
    ----------
    ops : dict
        output of assemble_masked_operators.
    theta : np.ndarray shape (n_terms)
        polynomial coefficients of D(c).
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
    dtheta : np.ndarray shape (n_terms)
        derivative w.r.t. theta.
    dk : float
        derivative w.r.t. k.
    c : np.ndarray shape (t_obs+1, n)
        forward trajectory.
    """
    c = simulate(ops, c0, theta, k, c_bath, dt, t_obs)
    N = ops["n"]
    r = c[t_obs] - c_t
    obj = (r**2).sum() / N
    dtheta, dk = adjoint_sweep(ops, c, theta, k, c_bath, dt,
                               seeds={t_obs: (2. / N) * r})
    return obj, dtheta, dk, c


def objective_and_gradient_mass(ops: Dict,
                                theta: np.ndarray,
                                k: float,
                                c0: np.ndarray,
                                mass_obs: np.ndarray,
                                obs_steps: np.ndarray,
                                c_bath: float,
                                dt: float,
                                mass_factor: float = 1.
                                ) -> Tuple[float, np.ndarray, float, np.ndarray]:
    """
    Squared error of the total specimen mass at the observation steps,

        M_i = mass_factor dx^ndim sum(c_{t_i}),   obj = sum_i (M_i - M_obs_i)^2,

    and its gradient w.r.t. theta and k. The adjoint seed at t_i is the
    uniform vector 2 (M_i - M_obs_i) mass_factor dx^ndim.

    Parameters
    ----------
    ops : dict
        output of assemble_masked_operators.
    theta : np.ndarray shape (n_terms)
        polynomial coefficients of D(c).
    k : float
        leak coefficient at the glass faces.
    c0 : np.ndarray shape (n)
        initial concentration.
    mass_obs : np.ndarray shape (n_obs)
        measured mass.
    obs_steps : np.ndarray of int shape (n_obs)
        time step indices of the measurements (unique).
    c_bath : float
        bath concentration.
    dt : float
        time step size.
    mass_factor : float
        converts dx^ndim sum(c) to physical mass.

    Returns
    -------
    obj : float
        squared mass error.
    dtheta : np.ndarray shape (n_terms)
        derivative w.r.t. theta.
    dk : float
        derivative w.r.t. k.
    mass_sim : np.ndarray shape (n_obs)
        simulated mass.
    """
    vol = mass_factor * ops["dx"]**len(ops["shape"])
    c = simulate(ops, c0, theta, k, c_bath, dt, int(obs_steps.max()))
    mass_sim = vol * c[obs_steps].sum(axis=1)
    obj = ((mass_sim - mass_obs)**2).sum()
    seeds = {int(t): np.full(ops["n"], 2. * (m - mo) * vol)
             for t, m, mo in zip(obs_steps, mass_sim, mass_obs)}
    dtheta, dk = adjoint_sweep(ops, c, theta, k, c_bath, dt, seeds)
    return obj, dtheta, dk, mass_sim


def heat_eq_fdm(ops: Dict,
                c0: np.ndarray,
                dt: float,
                c_bath: float = 1.,
                c_t: None | np.ndarray = None,
                t_obs: None | int = None,
                mass_obs: None | np.ndarray = None,
                obs_steps: None | np.ndarray = None,
                mass_factor: float = 1.,
                theta0: List[float] = [1.],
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
    Calibrates the polynomial diffusion coefficient D(c) = sum_j theta_j c^j
    (and optionally the leak coefficient of the glass faces) of

        dc/dt = div(D(c) grad c)

    on a masked specimen via adjoint-based gradient descent. Either the
    concentration field at t_obs (c_t, t_obs) or the total mass at several
    time steps (mass_obs, obs_steps) is fitted.

    Parameters
    ----------
    ops : dict
        output of assemble_masked_operators.
    c0 : np.ndarray shape (n)
        initial concentration on the specimen nodes.
    dt : float
        time step size.
    c_bath : float
        bath concentration.
    c_t : None or np.ndarray shape (n)
        target concentration on the specimen nodes at t_obs.
    t_obs : None or int
        time step index of the concentration observation.
    mass_obs : None or np.ndarray shape (n_obs)
        measured total mass.
    obs_steps : None or np.ndarray of int shape (n_obs)
        time step indices of the mass measurements.
    mass_factor : float
        converts dx^ndim sum(c) to physical mass.
    theta0 : list of float
        initial polynomial coefficients [theta_0, theta_1, ...].
    Dmin : float
        lower bound applied per coefficient.
    Dmax : float
        upper bound applied per coefficient.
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
    theta : np.ndarray shape (n_terms)
        optimized polynomial coefficients.
    k : float
        (optimized) leak coefficient.
    hist : list of np.ndarray
        design variables at each iteration.
    """
    mode = "field" if c_t is not None else "mass"
    ndim = len(ops["shape"])
    n_terms = len(theta0)
    log = SimpleLogger(file=output_kw["file"], verbosity=output_kw["verbosity"])
    log.info(f"number of spatial dimensions: {ndim}")
    log.info("grid: " + " x ".join(str(s) for s in ops["shape"]))
    log.info(f"specimen nodes: {ops['n']}, glass faces: {int(ops['n_glass'].sum())}")
    log.info(f"objective: {mode}")
    # design variables
    x = np.array(list(theta0) + ([k0] if fit_leak else []), dtype=float)
    xmin = np.array([Dmin] * n_terms + ([kmin] if fit_leak else []))
    xmax = np.array([Dmax] * n_terms + ([kmax] if fit_leak else []))
    xold, dobjold = None, None
    hist = []
    #
    if display and ndim == 2:
        plt.ion()
        fig, axs = plt.subplots(1, 2, figsize=(10, 4))
        img_c = axs[0].imshow(masked_to_grid(ops, c0), cmap='hot', origin='lower',
                              vmin=0., vmax=max(c_bath, 1.))
        axs[0].tick_params(axis='both', which='both',
                           bottom=False, left=False,
                           labelbottom=False, labelleft=False)
        axs[0].set_title("c")
        if mode == "mass":
            axs[1].plot(obs_steps * dt, mass_obs, 'k--', label='observed')
            line_sim, = axs[1].plot(obs_steps * dt, np.zeros_like(mass_obs),
                                    'r-', label='simulated')
            axs[1].set_xlabel("time")
            axs[1].set_ylabel("mass")
            axs[1].legend()
    for iteration in np.arange(n_iter):
        theta = x[:n_terms]
        k = x[-1] if fit_leak else k0
        if mode == "field":
            obj, dtheta, dk, c = objective_and_gradient(ops, theta, k, c0, c_t,
                                                        c_bath, dt, t_obs)
        else:
            obj, dtheta, dk, mass_sim = objective_and_gradient_mass(
                ops, theta, k, c0, mass_obs, obs_steps, c_bath, dt, mass_factor)
        dobj = np.append(dtheta, dk) if fit_leak else dtheta
        #
        if display and ndim == 2:
            if mode == "field":
                img_c.set_array(masked_to_grid(ops, c[-1]))
            else:
                line_sim.set_ydata(mass_sim)
            fig.canvas.draw()
            plt.pause(0.001)
        log.info("it.: {0} obj.: {1:.10f} theta: {2} k.: {3:.6f} |grad|: {4:.2e}".format(
            iteration, obj,
            np.array2string(theta, precision=4, separator=', '),
            k, np.linalg.norm(dobj)))
        if np.linalg.norm(dobj) < 1e-10:
            break
        xnew = gradient_descent(x=x, dobj=dobj, xmin=xmin, xmax=xmax,
                                xold=xold, dobjold=dobjold)
        xold, dobjold = x.copy(), dobj.copy()
        x = xnew
        hist.append(x.copy())
    if display:
        plt.close()
    return x[:n_terms], (x[-1] if fit_leak else k0), hist


if __name__ == "__main__":
    import sys
    output_kw = default_outputkw()
    output_kw["file"] = "heateq_nonlin"
    ndim = 2
    n = 64
    dx = 0.5
    dt = 1e-2
    n_steps = 400
    display = True
    mode = "field"
    geometry = "cylinder"
    theta_true = np.array([1.5, 0.5])
    k_true = 0.2
    if len(sys.argv) > 1:
        ndim = int(sys.argv[1])
    if len(sys.argv) > 2:
        n = int(sys.argv[2])
    if len(sys.argv) > 3:
        display = bool(int(sys.argv[3]))
    if len(sys.argv) > 4:
        mode = sys.argv[4]          # "field" or "mass"
    if len(sys.argv) > 5:
        geometry = sys.argv[5]      # "cylinder" or "square"
    if mode not in ("field", "mass"):
        raise ValueError(f"mode must be 'field' or 'mass', got {mode}.")
    if geometry not in ("cylinder", "square"):
        raise ValueError(f"geometry must be 'cylinder' or 'square', got {geometry}.")
    if ndim == 1:
        geometry = "square"
    shape = ndim * [n]
    c0_grid = np.zeros(shape)
    c_bath = 1.
    if geometry == "square" and mode == "field":
        # closed box with a point source at the origin corner
        labels = np.full(shape, SPECIMEN)
        c0_grid[tuple([0] * ndim)] = 1.
        c_bath, k_true, fit_leak = 0., 0., False
    elif geometry == "square":
        # square specimen, all faces in the bath
        labels = np.full(shape, BATH)
        labels[tuple([slice(1, -1)] * ndim)] = SPECIMEN
        k_true, fit_leak = 0., False
    else:
        # dry cylindrical specimen in a bath, wedged between two glass walls
        radius = 0.4 * (n - 1) * dx
        labels = cylinder_labels(shape, dx, radius=radius, glass_gap=1.6 * radius)
        # a single uptake curve hardly separates rim diffusion from the leak
        # through the glass (flat valley in (theta, k)), so k is only fitted
        # for field observations and taken as known for mass observations.
        fit_leak = mode == "field"
    ops = assemble_masked_operators(labels, dx)
    c0 = c0_grid.flat[ops["spec_inds"]]
    c_true = simulate(ops, c0, theta_true, k_true, c_bath, dt, n_steps)
    if mode == "field":
        kw = dict(c_t=c_true[-1], t_obs=n_steps)
    else:
        obs_steps = np.linspace(10, n_steps, 20, dtype=int)
        mass_obs = dx**ndim * c_true[obs_steps].sum(axis=1)
        kw = dict(mass_obs=mass_obs, obs_steps=obs_steps)
    theta_found, k_found, hist = heat_eq_fdm(ops=ops, c0=c0, dt=dt,
                                             c_bath=c_bath,
                                             theta0=[1.0, 0.0],
                                             Dmin=0.0, Dmax=5.0,
                                             k0=0.05 if fit_leak else k_true,
                                             fit_leak=fit_leak,
                                             kmin=0., kmax=2.,
                                             n_iter=300, display=display,
                                             output_kw=output_kw, **kw)
    print(f"theta_true:  {theta_true}")
    print(f"theta_found: {theta_found}")
    if fit_leak:
        print(f"k_true:  {k_true:.6f}   k_found: {k_found:.6f}")
    if ndim == 2 and display:
        c_found = simulate(ops, c0, theta_found, k_found, c_bath, dt, n_steps)
        fig, axs = plt.subplots(1, 3, figsize=(12, 4))
        axs[0].imshow(masked_to_grid(ops, c_true[-1]), cmap='hot', origin='lower')
        axs[0].set_title("c true")
        axs[1].imshow(masked_to_grid(ops, c_found[-1]), cmap='hot', origin='lower')
        axs[1].set_title("c found")
        for ax in axs[:2]:
            ax.tick_params(axis='both', which='both',
                           bottom=False, left=False,
                           labelbottom=False, labelleft=False)
        hist = np.array(hist)
        for j in range(len(theta_true)):
            axs[2].plot(hist[:, j], color=f'C{j}', label=f"theta[{j}] found")
            axs[2].axhline(theta_true[j], color=f'C{j}', linestyle='--')
        if fit_leak:
            axs[2].plot(hist[:, -1], color='C9', label="k found")
            axs[2].axhline(k_true, color='C9', linestyle='--')
        axs[2].set_xlabel("iteration")
        axs[2].legend()
        plt.tight_layout()
        plt.show()
        input("Press any key...")
