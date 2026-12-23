# SPDX-License-Identifier: GPL-3.0-or-later
from functools import partial
from typing import Any
from collections.abc import Callable

import numpy as np

from topoptlab.fem_solvers.fem_solver import FEMSolver
from topoptlab.fem import create_edofMat_from_nodes
from topoptlab.elements.bilinear_quadrilateral import create_edofMat as create_edofMat2d
from topoptlab.elements.trilinear_hexahedron import create_edofMat as create_edofMat3d
from topoptlab.elements.bilinear_quadrilateral import apply_pbc as apply_pbc2d
from topoptlab.elements.trilinear_hexahedron import apply_pbc as apply_pbc3d
from topoptlab.fem_solvers.operators import conduction_operator, source_operator,\
                                         gradient_operator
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
    sources_kw : dict
        optional keys:
          - ``"volumetric"``: float. Strength of a constant volumetric heat
            source. Scales with the property ``source_name``.
          - ``"gradient_uniform"``: np.ndarray, shape (ndim) or
            (ndim, n_lc). Prescribed uniform temperature gradient, one column
            per load case (e. g. for homogenization). Scales with the
            conductivity.
    pbc : bool or tuple of bool
        periodic boundary conditions per spatial direction (a single bool
        applies to all directions). Implemented by re-labelling the degrees
        of freedom of the opposite boundary nodes, so only for regular
        meshes.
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
                 order: int = 1,
                 assembly_mode: str = "full",
                 calculate_reactions: bool = True,
                 interpol_kw: dict = {},
                 material_kw: dict | list[dict] = {"heat conductivity": 1.0},
                 sources_kw: dict = {},
                 pbc: bool | tuple[bool, ...] = False,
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
        # _create_edofMat builds the edofMat for irregular meshes too, but
        # boundary conditions and terms (element size l) are still restricted
        # to the uniform grid
        if mesh["type"] != "uniform":
            raise NotImplementedError(f"Mesh type {mesh['type']!r} not yet "
                                      "supported.")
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
        self.pbc = (pbc,)*ndim if isinstance(pbc, bool) else tuple(pbc)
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
        if "volumetric" in sources_kw:
            terms["source"].append(source_operator(field=fieldname,
                                                   h=sources_kw["volumetric"],
                                                   source=source_name))
        if "gradient_uniform" in sources_kw:
            terms["source"].append(gradient_operator(field=fieldname,
                                               k=self.k[0],
                                               grad=sources_kw["gradient_uniform"],
                                               conductivity=conductivity_name))
        #
        super().__init__(mesh=mesh,
                         bc=bc,
                         terms=terms,
                         fields=[{"name": fieldname, "ncomp": 1,
                                  "order": order}],
                         assembly_mode=assembly_mode,
                         calculate_reactions=calculate_reactions,
                         interpol_kw=interpol_kw,
                         default_interpol_props=[conductivity_name],
                         logger=logger)
        return

    def _create_edofMat(self,
                        field: dict) -> np.ndarray:
        """
        edofMat of a field of this solver (Lagrange, order 1, C0 on
        quadrilaterals / hexahedra). Regular meshes use the create_edofMat
        routines of the elements plus periodic boundary conditions by
        re-labelling, irregular meshes the node numbers of the mesh. See
        FEMSolver._create_edofMat.
        """
        if (field["family"], field["order"], field["continuity"]) != \
           ("lagrange", 1, "C0"):
            raise NotImplementedError("Only Lagrange elements of order 1 "
                                      "with C0 continuity.")
        if self.regular:
            create_edofMat = {2: create_edofMat2d,
                              3: create_edofMat3d}[self.ndim]
            # create edofMat
            edofMat = create_edofMat(nelx=self.nelx,
                                     nely=self.nely,
                                     nelz=self.nelz,
                                     nnode_dof=field["ncomp"])[0]
            # periodic boundary conditions by re-labelling
            if any(self.pbc):
                apply_pbc = {2: apply_pbc2d,
                             3: apply_pbc3d}[self.ndim]
                edofMat = apply_pbc(edofMat=edofMat,
                                    pbc=self.pbc,
                                    nelx=self.nelx,
                                    nely=self.nely,
                                    nelz=self.nelz,
                                    nnode_dof=field["ncomp"])
        else:
            if any(self.pbc):
                raise NotImplementedError("Periodic boundary conditions on "
                                          "irregular meshes need their own "
                                          "routine.")
            edofMat = create_edofMat_from_nodes(nodes=self.mesh["elnodes"],
                                                nnode_dof=field["ncomp"])
        return edofMat

    def _numbering_options(self) -> dict:
        """
        Periodic boundary conditions by re-labelling, if any. See
        FEMSolver._numbering_options.
        """
        return {"pbc": self.pbc} if any(self.pbc) else {}

    def log_material_properties(self,
                                logger: None | BaseLogger = None) -> dict:
        """
        Parse, validate, log and cache the material properties from
        ``self.material_kw``. Sets ``self.symmetry`` to the most general
        symmetry class of the heat conductivity across all materials
        (``"isotropic"`` < ``"orthotropic"`` < ``"triclinic"``) and
        ``self.k`` to the list of conductivity tensors. Depending on the
        active terms also ``self.rho`` and ``self.c_p`` (density and heat
        capacity for transient / convection).

        Parameters
        ----------
        logger : None or BaseLogger
            logger.

        Returns
        -------
        props : dict
            ``{"conductivity": {"symmetry": str, "materials": list}}`` and
            for the active terms ``{"density": ..., "heat capacity": ...}``
            with ``{"materials": list}``.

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
