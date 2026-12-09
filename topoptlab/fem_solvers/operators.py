# SPDX-License-Identifier: GPL-3.0-or-later
"""
Operators (terms of weak forms) for the generic FEM solver.

An operator is a dictionary that describes one term of a weak form:

    {"name": str,
     "type": "matrix" or "rhs",
     "row": str,
     "col": None or str,
     "func": callable,
     "kw": dict,
     "props": dict,
     "interpol": dict,
     "scaling": bool}

"name" is used for logging. "type" decides whether the term contributes to
the system matrix (e. g. conduction, mass) or to the right hand side
(e. g. volumetric sources). "row" and "col" are the names of the fields of
test and trial functions. "col" is None for right hand side terms. "func"
creates the element contribution(s) and is called with the keywords
``ndim``, ``l`` and ``**kw``. "props" maps the roles of the operator (e. g.
"conductivity") to the global name of the material property in the
optimization (e. g. "k"). "interpol" contains the default interpolation
(``func``, ``func_dx`` and call-time keywords) for each role. If "scaling" is
True, the operator is linear in its property

    K_e = p_e * K_e0

and "func" returns the reference element contribution K_e0 of shape
(1, n_edof, n_edof) for matrices or (1, n_edof, n_col) for right hand sides
(first dimension may also be the number of elements for element-wise
reference contributions). n_col is either 1 (same contribution for all load
cases) or the number of load cases (one contribution per load case).
If "scaling" is False, "func" is called each time with the additional
keywords ``props`` (dict of the per-element property values of the roles of
the operator) and ``state`` (current iterate of the fields of the solver at
the elements, ``{fieldname: np.ndarray of shape (nel,n_edof_field,n_rhs)}``;
linear operators ignore it) and returns the element contributions and their derivatives
with regard to each role, i. e. ``(Ke, {role: dKe})``.
The interpolation of a role may depend on other material properties via
``"depends"`` (see topoptlab.topology_opt.properties.evaluate_properties).

The same operator can be used in different solvers (e. g. conduction for
heat conduction, Darcy flow or electrostatics) by choosing different field
and property names.

Operators are terms of the FEMSolver. The solver keeps one list of terms per
category (e. g. "core", "source", "boundary", "constraint"), the categories
are defined by the physics of the solver. Additional keys of a term (filled
with defaults by ``canonicalize_term``):

    "kind" : "element" (operators in this module), "nodal" or "dirichlet"
             (boundary condition terms, see
             topoptlab.fem_solvers.bc_routines.bc_terms).
    "computed" : set, subset of {"design", "state", "load", "time"}. The
             term is re-evaluated only if one of them changed, otherwise it
             is cached. Empty set: computed once. Default {"design"} if the
             term has material properties, else set(). "state" marks a
             nonlinear term (type "matrix", single load case): "func" gets
             the keywords ``state`` and ``linearization`` ("newton" or
             "picard") and returns the tangent or secant together with the
             internal force, i. e. ``(Ke0, fe0)`` if "scaling" (linear in
             its property, K_e = p_e K_e0(u), f_e = p_e f_e0(u)) and
             ``(Ke, fe, {role: dfe})`` otherwise, with fe of shape
             (nel,n_edof_row) (see FEMSolver.collect_terms).
    "dt_order" : int, order of the time derivative the term multiplies
             (0 stiffness/conduction, 1 capacity/damping, 2 mass).
             Default 0.
"""
from typing import Any

import numpy as np

from topoptlab.elements.poisson_2d import lk_poisson_aniso_2d,\
                                       lf_gradflux_aniso_2d
from topoptlab.elements.poisson_3d import lk_poisson_aniso_3d,\
                                       lf_gradflux_aniso_3d
from topoptlab.elements.mass_scalar_2d import lm_mass_2d
from topoptlab.elements.mass_scalar_3d import lm_mass_3d
from topoptlab.elements.linear_elasticity_2d import lk_linear_elast_aniso_2d,\
                                                    lf_strain_aniso_2d
from topoptlab.elements.linear_elasticity_3d import lk_linear_elast_aniso_3d,\
                                                    lf_strain_aniso_3d
from topoptlab.elements.bodyforce_2d import lf_bodyforce_2d
from topoptlab.elements.bodyforce_3d import lf_bodyforce_3d
from topoptlab.elements.heatexpansion_2d import fk_heatexp_aniso_2d
from topoptlab.elements.heatexpansion_3d import fk_heatexp_aniso_3d
from topoptlab.material_interpolation import simp, simp_dx

def conduction_matrix(ndim: int,
                      l: np.ndarray,
                      k: np.ndarray,
                      **kwargs: Any) -> np.ndarray:
    """
    Reference element matrix of the conduction (anisotropic Laplace) operator

        int grad(v) . k grad(u) dOmega

    for bilinear quadrilateral / trilinear hexahedral elements.

    Parameters
    ----------
    ndim : int
        number of spatial dimensions.
    l : np.ndarray, shape (ndim)
        side lengths of element.
    k : np.ndarray, shape (ndim,ndim)
        reference conductivity tensor.

    Returns
    -------
    Ke0 : np.ndarray, shape (1,n_edof,n_edof)
        reference element matrix.

    """
    if ndim == 2:
        return lk_poisson_aniso_2d(k=k, l=l)[None]
    elif ndim == 3:
        return lk_poisson_aniso_3d(k=k, l=l)[None]
    else:
        raise NotImplementedError("Conduction operator only for ndim 2 and 3.")

def source_vector(ndim: int,
                  l: np.ndarray,
                  h: float,
                  **kwargs: Any) -> np.ndarray:
    """
    Reference element vector of a constant volumetric source

        int v h dOmega

    for bilinear quadrilateral / trilinear hexahedral elements. Uses the
    partition of unity: int N_i dOmega = sum_j int N_i N_j dOmega, i. e. the
    row sums of the scalar mass matrix.

    Parameters
    ----------
    ndim : int
        number of spatial dimensions.
    l : np.ndarray, shape (ndim)
        side lengths of element.
    h : float
        reference source strength.

    Returns
    -------
    fe0 : np.ndarray, shape (1,n_edof,1)
        reference element vector.

    """
    if ndim == 2:
        Me = lm_mass_2d(p=1., l=l)
    elif ndim == 3:
        Me = lm_mass_3d(p=1., l=l)
    else:
        raise NotImplementedError("Source operator only for ndim 2 and 3.")
    return h * Me.sum(axis=1)[None, :, None]

def conduction_operator(field: str,
                        k: np.ndarray,
                        conductivity: str = "k",
                        interpol: None | dict = None) -> dict:
    """
    Conduction operator -div(k grad(u)) for a scalar field. Used e. g. for
    heat conduction (u=T), Darcy flow (u=p) and electrostatics (u=phi).

    Parameters
    ----------
    field : str
        name of the field.
    k : np.ndarray, shape (ndim,ndim)
        reference conductivity tensor.
    conductivity : str
        global name of the property that scales the conductivity.
    interpol : None or dict
        default interpolation of the conductivity (keys "func", "func_dx" and
        call-time keywords). If None, SIMP with eps=1e-9 and penal=3.

    Returns
    -------
    operator : dict
        operator dictionary (see module docstring).

    """
    if interpol is None:
        interpol = {"func": simp, "func_dx": simp_dx,
                    "eps": 1e-9, "penal": 3.}
    return {"name": "conduction",
            "type": "matrix",
            "row": field,
            "col": field,
            "func": conduction_matrix,
            "kw": {"k": k},
            "props": {"conductivity": conductivity},
            "interpol": {"conductivity": interpol},
            "scaling": True}

def source_operator(field: str,
                    h: float,
                    source: str = "h",
                    interpol: None | dict = None) -> dict:
    """
    Volumetric source term for a scalar field. Used e. g. for heat sources.

    Parameters
    ----------
    field : str
        name of the field.
    h : float
        reference source strength.
    source : str
        global name of the property that scales the source.
    interpol : None or dict
        default interpolation of the source (keys "func", "func_dx" and
        call-time keywords). If None, linear in the design (SIMP with eps=0
        and penal=1), i. e. the source is only present in material.

    Returns
    -------
    operator : dict
        operator dictionary (see module docstring).

    """
    if interpol is None:
        interpol = {"func": simp, "func_dx": simp_dx,
                    "eps": 0., "penal": 1.}
    return {"name": "source",
            "type": "rhs",
            "row": field,
            "col": None,
            "func": source_vector,
            "kw": {"h": h},
            "props": {"source": source},
            "interpol": {"source": interpol},
            "scaling": True}

def gradient_vector(ndim: int,
                    l: np.ndarray,
                    k: np.ndarray,
                    grad: np.ndarray,
                    **kwargs: Any) -> np.ndarray:
    """
    Reference element load vectors of a prescribed uniform gradient of a
    scalar field (e. g. temperature)

        int grad(v) . k . grad0 dOmega

    for bilinear quadrilateral / trilinear hexahedral elements. Scalar
    equivalent of strain_vector.

    Parameters
    ----------
    ndim : int
        number of spatial dimensions.
    l : np.ndarray, shape (ndim)
        side lengths of element.
    k : np.ndarray, shape (ndim,ndim)
        reference conductivity tensor.
    grad : np.ndarray, shape (ndim) or (ndim,n_lc)
        uniform gradient, one column per load case.

    Returns
    -------
    fe0 : np.ndarray, shape (1,n_edof,n_lc)
        reference element vectors.

    """
    if grad.ndim == 1:
        grad = grad[:, None]
    if ndim == 2:
        lf_gradflux = lf_gradflux_aniso_2d
    elif ndim == 3:
        lf_gradflux = lf_gradflux_aniso_3d
    else:
        raise NotImplementedError("Gradient operator only for ndim 2 and 3.")
    return np.concatenate([lf_gradflux(grad=grad[:, i], k=k, l=l) \
                           for i in np.arange(grad.shape[1])], axis=1)[None]

def gradient_operator(field: str,
                      k: np.ndarray,
                      grad: np.ndarray,
                      conductivity: str = "k",
                      interpol: None | dict = None) -> dict:
    """
    Load due to a prescribed uniform gradient of a scalar field (e. g.
    temperature). Scales with the conductivity. Scalar equivalent of
    strain_operator, used e. g. for homogenization.

    Parameters
    ----------
    field : str
        name of the scalar field.
    k : np.ndarray, shape (ndim,ndim)
        reference conductivity tensor.
    grad : np.ndarray, shape (ndim) or (ndim,n_lc)
        uniform gradient, one column per load case.
    conductivity : str
        global name of the property that scales the conductivity.
    interpol : None or dict
        default interpolation of the conductivity. If None, SIMP with
        eps=1e-9 and penal=3.

    Returns
    -------
    operator : dict
        operator dictionary (see module docstring).

    """
    if interpol is None:
        interpol = {"func": simp, "func_dx": simp_dx,
                    "eps": 1e-9, "penal": 3.}
    return {"name": "gradient",
            "type": "rhs",
            "row": field,
            "col": None,
            "func": gradient_vector,
            "kw": {"k": k, "grad": grad},
            "props": {"conductivity": conductivity},
            "interpol": {"conductivity": interpol},
            "scaling": True}

def mass_matrix(ndim: int,
                l: np.ndarray,
                c: float,
                nnode_dof: int,
                **kwargs: Any) -> np.ndarray:
    """
    Reference element mass matrix

        c int v . u dOmega

    for bilinear quadrilateral / trilinear hexahedral elements and fields
    with nnode_dof components per node (node major ordering).

    Parameters
    ----------
    ndim : int
        number of spatial dimensions.
    l : np.ndarray, shape (ndim)
        side lengths of element.
    c : float
        reference coefficient.
    nnode_dof : int
        number of degrees of freedom per node of test and trial field.

    Returns
    -------
    Me0 : np.ndarray, shape (1,n_edof,n_edof)
        reference element matrix.

    """
    if ndim == 2:
        Me = lm_mass_2d(p=1., l=l)
    elif ndim == 3:
        Me = lm_mass_3d(p=1., l=l)
    else:
        raise NotImplementedError("Mass operator only for ndim 2 and 3.")
    return c * np.kron(Me, np.eye(nnode_dof))[None]

def mass_operator(row: str,
                  col: str,
                  c: float,
                  nnode_dof: int = 1,
                  coefficient: str = "c",
                  interpol: None | dict = None) -> dict:
    """
    Mass operator c v . u between test field ``row`` and trial field ``col``
    (both with the same number of components). Used e. g. for reactions,
    heat exchange between two fields (row != col) or later for the time
    derivative of transient problems.

    Parameters
    ----------
    row : str
        name of the field of the test function.
    col : str
        name of the field of the trial function.
    c : float
        reference coefficient.
    nnode_dof : int
        number of degrees of freedom per node of test and trial field.
    coefficient : str
        global name of the property that scales the coefficient.
    interpol : None or dict
        default interpolation of the coefficient (keys "func", "func_dx" and
        call-time keywords). If None, linear in the design (SIMP with eps=0
        and penal=1).

    Returns
    -------
    operator : dict
        operator dictionary (see module docstring).

    """
    if interpol is None:
        interpol = {"func": simp, "func_dx": simp_dx,
                    "eps": 0., "penal": 1.}
    return {"name": "mass",
            "type": "matrix",
            "row": row,
            "col": col,
            "func": mass_matrix,
            "kw": {"c": c, "nnode_dof": nnode_dof},
            "props": {"coefficient": coefficient},
            "interpol": {"coefficient": interpol},
            "scaling": True}

def elasticity_matrix(ndim: int,
                      l: np.ndarray,
                      c: np.ndarray,
                      **kwargs: Any) -> np.ndarray:
    """
    Reference element stiffness matrix of linear elasticity

        int eps(v) : c : eps(u) dOmega

    for bilinear quadrilateral / trilinear hexahedral elements.

    Parameters
    ----------
    ndim : int
        number of spatial dimensions.
    l : np.ndarray, shape (ndim)
        side lengths of element.
    c : np.ndarray, shape (nvoigt,nvoigt)
        reference stiffness tensor in Voigt notation.

    Returns
    -------
    Ke0 : np.ndarray, shape (1,n_edof,n_edof)
        reference element matrix.

    """
    if ndim == 2:
        return lk_linear_elast_aniso_2d(c=c, l=l)[None]
    elif ndim == 3:
        return lk_linear_elast_aniso_3d(c=c, l=l)[None]
    else:
        raise NotImplementedError("Elasticity operator only for ndim 2 and 3.")

def strain_vector(ndim: int,
                  l: np.ndarray,
                  c: np.ndarray,
                  eps: np.ndarray,
                  **kwargs: Any) -> np.ndarray:
    """
    Reference element load vectors of a prescribed uniform strain (eigenstrain)

        int eps(v) : c : eps0 dOmega

    for bilinear quadrilateral / trilinear hexahedral elements.

    Parameters
    ----------
    ndim : int
        number of spatial dimensions.
    l : np.ndarray, shape (ndim)
        side lengths of element.
    c : np.ndarray, shape (nvoigt,nvoigt)
        reference stiffness tensor in Voigt notation.
    eps : np.ndarray, shape (nvoigt) or (nvoigt,n_lc)
        uniform strain in Voigt notation, one column per load case.

    Returns
    -------
    fe0 : np.ndarray, shape (1,n_edof,n_lc)
        reference element vectors.

    """
    if eps.ndim == 1:
        eps = eps[:, None]
    if ndim == 2:
        lf_strain = lf_strain_aniso_2d
    elif ndim == 3:
        lf_strain = lf_strain_aniso_3d
    else:
        raise NotImplementedError("Strain operator only for ndim 2 and 3.")
    return np.concatenate([lf_strain(eps=eps[:, i], c=c, l=l) \
                           for i in np.arange(eps.shape[1])], axis=1)[None]

def bodyforce_vector(ndim: int,
                     l: np.ndarray,
                     b: np.ndarray,
                     **kwargs: Any) -> np.ndarray:
    """
    Reference element load vector of a constant body force (e. g. gravity)

        int v . b dOmega

    for bilinear quadrilateral / trilinear hexahedral elements.

    Parameters
    ----------
    ndim : int
        number of spatial dimensions.
    l : np.ndarray, shape (ndim)
        side lengths of element.
    b : np.ndarray, shape (ndim)
        reference body force density.

    Returns
    -------
    fe0 : np.ndarray, shape (1,n_edof,1)
        reference element vector.

    """
    if ndim == 2:
        return lf_bodyforce_2d(b=b, l=l)[None]
    elif ndim == 3:
        return lf_bodyforce_3d(b=b, l=l)[None]
    else:
        raise NotImplementedError("Body force operator only for ndim 2 and 3.")

def heatexpansion_vector(ndim: int,
                         l: np.ndarray,
                         c: np.ndarray,
                         a: np.ndarray,
                         delta_T: float,
                         **kwargs: Any) -> np.ndarray:
    """
    Reference element load vector of thermal expansion due to a uniform
    temperature change

        int eps(v) : c : a delta_T dOmega

    for bilinear quadrilateral / trilinear hexahedral elements. Uses the
    partition of unity of the temperature shape functions, i. e. the row sums
    of the thermal expansion coupling matrix.

    Parameters
    ----------
    ndim : int
        number of spatial dimensions.
    l : np.ndarray, shape (ndim)
        side lengths of element.
    c : np.ndarray, shape (nvoigt,nvoigt)
        reference stiffness tensor in Voigt notation.
    a : np.ndarray, shape (ndim,ndim) or (nel,ndim,ndim)
        thermal expansion tensor, either uniform or per element.
    delta_T : float
        uniform temperature change.

    Returns
    -------
    fe0 : np.ndarray, shape (1,n_edof,1) or (nel,n_edof,1)
        reference element vector(s).

    """
    if ndim == 2:
        fk_heatexp = fk_heatexp_aniso_2d
    elif ndim == 3:
        fk_heatexp = fk_heatexp_aniso_3d
    else:
        raise NotImplementedError("Heat expansion operator only for ndim 2 and 3.")
    if a.ndim == 2:
        a = a[None]
    KeT = np.stack([fk_heatexp(c=c, a=a[i], l=l) \
                    for i in np.arange(a.shape[0])])
    return KeT.sum(axis=-1, keepdims=True) * delta_T

def elasticity_operator(field: str,
                        c: np.ndarray,
                        stiffness: str = "E",
                        interpol: None | dict = None) -> dict:
    """
    Linear elasticity operator -div(c : eps(u)).

    Parameters
    ----------
    field : str
        name of the displacement field.
    c : np.ndarray, shape (nvoigt,nvoigt)
        reference stiffness tensor in Voigt notation.
    stiffness : str
        global name of the property that scales the stiffness.
    interpol : None or dict
        default interpolation of the stiffness (keys "func", "func_dx" and
        call-time keywords). If None, SIMP with eps=1e-9 and penal=3.

    Returns
    -------
    operator : dict
        operator dictionary (see module docstring).

    """
    if interpol is None:
        interpol = {"func": simp, "func_dx": simp_dx,
                    "eps": 1e-9, "penal": 3.}
    return {"name": "elasticity",
            "type": "matrix",
            "row": field,
            "col": field,
            "func": elasticity_matrix,
            "kw": {"c": c},
            "props": {"stiffness": stiffness},
            "interpol": {"stiffness": interpol},
            "scaling": True}

def strain_operator(field: str,
                    c: np.ndarray,
                    eps: np.ndarray,
                    stiffness: str = "E",
                    interpol: None | dict = None) -> dict:
    """
    Load due to a prescribed uniform strain (eigenstrain). Scales with the
    stiffness.

    Parameters
    ----------
    field : str
        name of the displacement field.
    c : np.ndarray, shape (nvoigt,nvoigt)
        reference stiffness tensor in Voigt notation.
    eps : np.ndarray, shape (nvoigt) or (nvoigt,n_lc)
        uniform strain in Voigt notation, one column per load case.
    stiffness : str
        global name of the property that scales the stiffness.
    interpol : None or dict
        default interpolation of the stiffness. If None, SIMP with eps=1e-9
        and penal=3.

    Returns
    -------
    operator : dict
        operator dictionary (see module docstring).

    """
    if interpol is None:
        interpol = {"func": simp, "func_dx": simp_dx,
                    "eps": 1e-9, "penal": 3.}
    return {"name": "strain",
            "type": "rhs",
            "row": field,
            "col": None,
            "func": strain_vector,
            "kw": {"c": c, "eps": eps},
            "props": {"stiffness": stiffness},
            "interpol": {"stiffness": interpol},
            "scaling": True}

def bodyforce_operator(field: str,
                       b: np.ndarray,
                       density: str = "rho",
                       interpol: None | dict = None) -> dict:
    """
    Load due to a constant body force (e. g. gravity) that scales with the
    density.

    Parameters
    ----------
    field : str
        name of the displacement field.
    b : np.ndarray, shape (ndim)
        reference body force density.
    density : str
        global name of the property that scales the body force.
    interpol : None or dict
        default interpolation of the density. If None, linear in the design
        (SIMP with eps=0 and penal=1).

    Returns
    -------
    operator : dict
        operator dictionary (see module docstring).

    """
    if interpol is None:
        interpol = {"func": simp, "func_dx": simp_dx,
                    "eps": 0., "penal": 1.}
    return {"name": "bodyforce",
            "type": "rhs",
            "row": field,
            "col": None,
            "func": bodyforce_vector,
            "kw": {"b": b},
            "props": {"density": density},
            "interpol": {"density": interpol},
            "scaling": True}

def heatexpansion_operator(field: str,
                           c: np.ndarray,
                           a: np.ndarray,
                           delta_T: float,
                           interpol: dict,
                           expansion: str = "E_alpha") -> dict:
    """
    Load due to thermal expansion by a uniform temperature change. Scales
    with the product of stiffness and heat expansion coefficient.

    Parameters
    ----------
    field : str
        name of the displacement field.
    c : np.ndarray, shape (nvoigt,nvoigt)
        reference stiffness tensor in Voigt notation.
    a : np.ndarray, shape (ndim,ndim) or (nel,ndim,ndim)
        thermal expansion tensor, either uniform or per element.
    delta_T : float
        uniform temperature change.
    interpol : dict
        default interpolation of the product of stiffness and heat expansion
        coefficient (keys "func", "func_dx", optionally "depends", and
        call-time keywords), e. g. stiffness_heatexpcoeff in
        linear_elasticity.py.
    expansion : str
        global name of the property that scales the thermal expansion load.

    Returns
    -------
    operator : dict
        operator dictionary (see module docstring).

    """
    return {"name": "heatexpansion",
            "type": "rhs",
            "row": field,
            "col": None,
            "func": heatexpansion_vector,
            "kw": {"c": c, "a": a, "delta_T": delta_T},
            "props": {"expansion": expansion},
            "interpol": {"expansion": interpol},
            "scaling": True}

def canonicalize_term(term: dict) -> dict:
    """
    Fill the defaults of the keys "kind", "computed" and "dt_order" of a
    term (see module docstring).

    Parameters
    ----------
    term : dict
        term (operator) dictionary.

    Returns
    -------
    term : dict
        new dictionary with defaults filled in.
    """
    return {"kind": "element",
            "computed": {"design"} if term.get("props") else set(),
            "dt_order": 0,
            **term}
