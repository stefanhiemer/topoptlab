# SPDX-License-Identifier: GPL-3.0-or-later
from functools import partial
from typing import Any
from collections.abc import Callable

import numpy as np

from topoptlab.fem_solvers.fem_solver import FEMSolver
from topoptlab.fem_solvers.operators import conduction_operator, source_operator
from topoptlab.log_utils import BaseLogger, EmptyLogger, log_material_properties
from topoptlab.material_tensors import isotropic, orthotropic
from topoptlab.utils import identity


class HeatEquation(FEMSolver):
    """
    Solver for the heat equation 

       ρc_p ( ∂T/∂t + (u · ∇)T) − ∇ · (k∇T ) = τ : ε + ρh.

    So far we are restricted to stationary heat conduction with an optional
    volumetric heat source:

       -∇ ·( k(x) ∇ T ) = h(x)  on Omega,  T = T_D  on Gamma_D.

    Parameters
    ----------
    mesh : dict
        mesh information as created by
        topoptlab.topology_opt.mesh.create_mesh. So far only the regular
        mesh type "uniform" with quadrilateral (2D) / hexahedral (3D)
        elements.
    bc : callable
        boundary conditions. Returns ``(T0, f, fixed, free, springs)`` given
        ``(nelx, nely, nelz, ndof)``.
    transient : bool
        transient heat equation. Not yet implemented.
    convection : bool
        convection by a given velocity field. Not yet implemented.
    viscous_heating : bool
        frictional heating τ : ε. Not yet implemented.
    volumetric_source : bool
        activates a volumetric heat source with the strength
        ``"heat source"`` in ``material_kw``. The source is scaled by the
        material property ``source_name``.
    order : int
        polynomial order of element. Only 1 implemented.
    assembly_mode : str
        "full" or "lower" (exploits symmetry).
    calculate_reactions : bool
        compute the heat loads at the Dirichlet nodes (the heat that has to
        be supplied through the boundary condition to keep the prescribed
        temperature, positive into the domain), returned as
        ``"<fieldname>_react"``.
    interpol_kw : dict
        per property overrides of the default interpolation, e. g.
        ``{"k": {"func": ramp, "func_dx": ramp_dx, "q": 3.}}``.
    material_kw : dict or list of dict
        material properties. Recognised keys:
          - isotropic   : ``{"heat conductivity": k}``
          - orthotropic : ``{"heat conductivity x": ...,
                             "heat conductivity y": ...}`` (3D adds z)
          - triclinic   : ``{"heat conductivity tensor": k}``
        and if required by the active terms
          - ``"density"`` and ``"heat capacity"`` (transient, convection)
          - ``"heat source"`` (volumetric_source)
    fieldname : str
        name of the temperature field.
    conductivity_name : str
        global name of the property that scales the conductivity.
    source_name : str
        global name of the property that scales the heat source.
    logger : None or BaseLogger
        logger.

    """

    def __init__(self,
                 mesh: dict,
                 bc: Callable,
                 transient: bool = False,
                 convection: bool = False,
                 viscous_heating: bool = False,
                 volumetric_source: bool = False,
                 order: int = 1,
                 assembly_mode: str = "full",
                 calculate_reactions: bool = True,
                 interpol_kw: dict = {},
                 material_kw: dict | list[dict] = {"heat conductivity": 1.0},
                 fieldname: str = "T",
                 conductivity_name: str = "k",
                 source_name: str = "h",
                 logger: None | BaseLogger = None,
                 **kwargs: Any) -> None:
        #
        logger = logger or EmptyLogger()
        #
        ndim = mesh["ndim"]
        if mesh["element_type"] not in ["quadrilateral", "hexahedron"]:
            raise NotImplementedError("No element for element_type="
                                      f"{mesh['element_type']!r}.")
        # material properties
        if isinstance(material_kw, dict):
            material_kw = [material_kw]
        if len(material_kw) != 1:
            raise NotImplementedError("Multi-material heat conduction not yet supported.")
        self.material_kw = material_kw
        self.ndim = ndim
        self.fieldname = fieldname
        self.transient = transient
        self.convection = convection
        self.viscous_heating = viscous_heating
        self.volumetric_source = volumetric_source
        self.log_material_properties(logger=logger)
        #
        if transient:
            raise NotImplementedError("Transient heat equation not yet implemented.")
        if convection:
            raise NotImplementedError("Convection not yet implemented.")
        if viscous_heating:
            raise NotImplementedError("Viscous heating not yet implemented.")
        # terms of the weak form per category
        terms = {"core": [conduction_operator(field=fieldname,
                                              k=self.k[0],
                                              conductivity=conductivity_name)],
                 "source": []}
        if volumetric_source:
            terms["source"].append(source_operator(field=fieldname,
                                                   h=self.h[0],
                                                   source=source_name))
        #
        super().__init__(mesh=mesh,
                         bc=bc,
                         terms=terms,
                         fields=[{"name": fieldname, "nnode_dof": 1,
                                  "order": order}],
                         assembly_mode=assembly_mode,
                         calculate_reactions=calculate_reactions,
                         interpol_kw=interpol_kw,
                         default_interpol_props=[conductivity_name],
                         logger=logger)
        return

    def log_material_properties(self,
                                logger: None | BaseLogger = None) -> dict:
        """
        Parse, validate, log and cache the material properties from
        ``self.material_kw``. Sets ``self.symmetry`` to the most general
        symmetry class of the heat conductivity across all materials
        (``"isotropic"`` < ``"orthotropic"`` < ``"triclinic"``) and
        ``self.k`` to the list of conductivity tensors. Depending on the
        active terms also ``self.rho`` and ``self.c_p`` (density and heat
        capacity for transient / convection) and ``self.h`` (heat source).

        Parameters
        ----------
        logger : None or BaseLogger
            logger.

        Returns
        -------
        props : dict
            ``{"conductivity": {"symmetry": str, "materials": list}}`` and
            for the active terms ``{"density": ..., "heat capacity": ...,
            "heat source": ...}`` with ``{"materials": list}``.

        """
        #
        logger = logger or EmptyLogger()
        logger.info("Material Properties for FEM HeatEquation solver for "
                    f"field {self.fieldname}")
        # converter_functions[mat_sym_idx][effective_sym_idx](**prop)
        converter_functions = [[partial(isotropic, ndim=self.ndim),
                                partial(isotropic, ndim=self.ndim),
                                partial(isotropic, ndim=self.ndim)],
                               [None,
                                orthotropic,
                                orthotropic],
                               [None, None, identity]]
        props, symmetry = log_material_properties(
                               material_kw=self.material_kw,
                               symmetries=["isotropic",
                                           "orthotropic",
                                           "triclinic"],
                               names=[["heat conductivity"],
                                      ["heat conductivity x",
                                       "heat conductivity y",
                                       "heat conductivity z"][:self.ndim],
                                      ["heat conductivity tensor"]],
                               arg_names=[["k"],
                                          ["kx", "ky", "kz"][:self.ndim],
                                          ["x"]],
                               converter_functions=converter_functions,
                               logger=logger)
        self.symmetry = symmetry
        self.k = props
        result = {"conductivity": {"symmetry": symmetry,
                                   "materials": props}}
        # scalar properties of the active terms
        scalar_props = []
        if self.transient or self.convection:
            scalar_props += [("density", "rho"), ("heat capacity", "c_p")]
        if self.volumetric_source:
            scalar_props += [("heat source", "h")]
        for prop_name, attr in scalar_props:
            props, _ = log_material_properties(
                               material_kw=self.material_kw,
                               symmetries=["isotropic"],
                               names=[[prop_name]],
                               arg_names=[["x"]],
                               converter_functions=[[identity]],
                               logger=logger)
            setattr(self, attr, props)
            result[prop_name] = {"materials": props}
        return result
