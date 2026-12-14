import os
import importlib.util

import numpy as np
import pytest

from topoptlab.fdm.labels import SPECIMEN, BATH, cylinder_labels
from topoptlab.fdm.masked_operators import assemble_masked_operators


def _load_example(name):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "examples", "fdm", name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ops(geometry, ndim=2, n=12, dx=0.5):
    shape = ndim * [n]
    if geometry == "cylinder":
        radius = 0.4 * (n - 1) * dx
        labels = cylinder_labels(shape, dx, radius=radius,
                                 glass_gap=1.6 * radius)
    elif geometry == "square_bath":
        labels = np.full(shape, BATH)
        labels[tuple([slice(1, -1)] * ndim)] = SPECIMEN
    else:
        labels = np.full(shape, SPECIMEN)
    return assemble_masked_operators(labels, dx)


def _initial(ops, rng):
    return 0.5 * rng.random(ops["n"])


def _fd(f, x, h=1e-6):
    return (f(x + h) - f(x - h)) / (2 * h)


@pytest.mark.parametrize("geometry, ndim", [("cylinder", 2),
                                            ("cylinder", 3),
                                            ("square_bath", 2),
                                            ("closed", 2)])
def test_iso(geometry, ndim):
    ex = _load_example("heateq")
    rng = np.random.default_rng(0)
    ops = _ops(geometry, ndim=ndim, n=8 if ndim == 3 else 12)
    c0 = _initial(ops, rng)
    c_t = rng.random(ops["n"])
    args = dict(c0=c0, c_t=c_t, c_bath=1., dt=1e-2, t_obs=20)
    D, k = 1.3, 0.4
    _, dD, dk, _ = ex.objective_and_gradient(ops, D, k, **args)
    fD = _fd(lambda x: ex.objective_and_gradient(ops, x, k, **args)[0], D)
    fk = _fd(lambda x: ex.objective_and_gradient(ops, D, x, **args)[0], k)
    assert np.isclose(dD, fD, rtol=1e-6, atol=1e-12)
    assert np.isclose(dk, fk, rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("geometry", ["cylinder", "square_bath", "closed"])
def test_aniso(geometry):
    ex = _load_example("heateq_aniso")
    rng = np.random.default_rng(1)
    ops = _ops(geometry)
    c0 = _initial(ops, rng)
    c_t = rng.random(ops["n"])
    args = dict(c0=c0, c_t=c_t, c_bath=1., dt=1e-2, t_obs=20)
    D = np.array([[1.3, 0.3], [0.2, 0.9]])
    k = 0.4
    _, dD, dk, _ = ex.objective_and_gradient(ops, D, k, **args)
    for a in range(2):
        for b in range(2):
            def f(x):
                Dp = D.copy()
                Dp[a, b] = x
                return ex.objective_and_gradient(ops, Dp, k, **args)[0]
            assert np.isclose(dD[a, b], _fd(f, D[a, b]), rtol=1e-6, atol=1e-12)
    fk = _fd(lambda x: ex.objective_and_gradient(ops, D, x, **args)[0], k)
    assert np.isclose(dk, fk, rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("geometry", ["cylinder", "square_bath", "closed"])
@pytest.mark.parametrize("objective", ["field", "mass"])
def test_nonlin(geometry, objective):
    ex = _load_example("heateq_nonlin")
    rng = np.random.default_rng(2)
    ops = _ops(geometry)
    c0 = _initial(ops, rng)
    theta = np.array([1.2, 0.4, -0.3])
    k = 0.4
    if objective == "field":
        c_t = rng.random(ops["n"])
        args = dict(c0=c0, c_t=c_t, c_bath=1., dt=1e-2, t_obs=20)
        fun = ex.objective_and_gradient
    else:
        obs_steps = np.array([0, 5, 12, 20])
        args = dict(c0=c0, mass_obs=rng.random(4), obs_steps=obs_steps,
                    c_bath=1., dt=1e-2)
        fun = ex.objective_and_gradient_mass
    _, dtheta, dk, _ = fun(ops, theta, k, **args)
    for j in range(theta.shape[0]):
        def f(x):
            tp = theta.copy()
            tp[j] = x
            return fun(ops, tp, k, **args)[0]
        assert np.isclose(dtheta[j], _fd(f, theta[j]), rtol=1e-6, atol=1e-12)
    fk = _fd(lambda x: fun(ops, theta, x, **args)[0], k)
    assert np.isclose(dk, fk, rtol=1e-6, atol=1e-12)
