# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np

from topoptlab.problem_solver import ProblemSolver

def evaluate_properties(property_specs: dict,
                        xPhys: np.ndarray,
                        interpol_kw: dict = {},
                        default_props: list[str] = []
                        ) -> tuple[dict, dict]:
    """
    Evaluate the material interpolation of all properties and their
    derivatives with regard to xPhys.

    The call-time keywords of each property are collected in the order

        1. defaults of the property spec,
        2. keywords without property name in ``interpol_kw`` (e. g.
           ``{"eps": 1e-3, "penal": 3.}``), only for ``default_props``,
        3. keywords for this property in ``interpol_kw`` (e. g.
           ``{"k": {"penal": 4.}}``),

    where later ones override earlier ones.

    A property may depend on other properties (e. g. the product of
    stiffness and heat expansion coefficient depends on the stiffness). Then
    its spec contains ``"depends": {arg: name}`` and func / func_dx are
    additionally called with ``props={arg: props[name]}`` and
    ``props_dx={arg: props_dx[name]}``. func_dx must return the total
    derivative with regard to xPhys. Dependent properties are evaluated after
    all independent ones (one level of dependency).

    Parameters
    ----------
    property_specs : dict
        ``{name: {"func": callable, "func_dx": callable,
        "depends": dict (optional), **call_kw}}``.
    xPhys : np.ndarray, shape (nel,1)
        physical design variables.
    interpol_kw : dict
        runtime overrides of the interpolation keywords.
    default_props : list of str
        properties to which keywords without property name apply.

    Returns
    -------
    props : dict
        ``{name: np.ndarray of shape (nel,1)}``.
    props_dx : dict
        ``{name: np.ndarray of shape (nel,1)}``, derivatives with regard to
        xPhys.

    """
    #
    flat_kw = {k: v for k, v in interpol_kw.items() if not isinstance(v, dict)}
    #
    props, props_dx = {}, {}
    # independent properties first, then the dependent ones
    names = [n for n, s in property_specs.items() if "depends" not in s] + \
            [n for n, s in property_specs.items() if "depends" in s]
    #
    for name in names:
        spec = property_specs[name]
        kw = {k: v for k, v in spec.items() \
              if k not in ("func", "func_dx", "depends")}
        if name in default_props:
            kw.update(flat_kw)
        if name in interpol_kw:
            kw.update(interpol_kw[name])
        if "depends" in spec:
            kw["props"] = {arg: props[n] for arg, n in spec["depends"].items()}
            kw["props_dx"] = {arg: props_dx[n] \
                              for arg, n in spec["depends"].items()}
        props[name] = spec["func"](xPhys=xPhys, **kw)
        props_dx[name] = spec["func_dx"](xPhys=xPhys, **kw)
    return props, props_dx

def collect_properties(problems: list,
                       xPhys: np.ndarray,
                       interpol_kw: list) -> tuple[dict, dict]:
    """
    Evaluate the material properties of all solvers that declare
    ``property_specs`` (solvers without, e. g. black box solvers, interpolate
    internally and are skipped).

    Parameters
    ----------
    problems : list
        problem groups. Each entry is either a single ``ProblemSolver`` or a
        list of solvers.
    xPhys : np.ndarray, shape (nel,1)
        physical design variables.
    interpol_kw : list
        one entry per problem group: a ``dict`` (shared by all solvers of the
        group) or a list of dicts (one per solver).

    Returns
    -------
    props : dict
        ``{name: np.ndarray of shape (nel,1)}``.
    props_dx : dict
        ``{name: np.ndarray of shape (nel,1)}``.

    """
    props, props_dx = {}, {}
    for problem, ikw in zip(problems, interpol_kw):
        if isinstance(problem, ProblemSolver):
            solvers, ikws = [problem], [ikw]
        elif isinstance(ikw, list):
            solvers, ikws = problem, ikw
        else:
            solvers, ikws = problem, [ikw]*len(problem)
        for solver, kw in zip(solvers, ikws):
            if not hasattr(solver, "property_specs"):
                continue
            p, p_dx = evaluate_properties(property_specs=solver.property_specs,
                                          xPhys=xPhys,
                                          interpol_kw=kw,
                                          default_props=solver.default_interpol_props)
            props.update(p)
            props_dx.update(p_dx)
    return props, props_dx
