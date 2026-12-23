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
from topoptlab.fem_solvers.operators import elasticity_operator, \
                                            strain_operator, \
                                            bodyforce_operator, \
                                            heatexpansion_operator
from topoptlab.stiffness_tensors import isotropic_2d, isotropic_3d, \
                                        orthotropic_2d, orthotropic_3d
from topoptlab.material_interpolation import heatexpcoeff_binary_iso, \
                                             heatexpcoeff_binary_iso_dx
from topoptlab.log_utils import BaseLogger, EmptyLogger, log_material_properties
from topoptlab.utils import identity


def stiffness_heatexpcoeff(xPhys: np.ndarray,
                           props: dict,
                           eps: float,
                           Ks: float,
                           **kwargs: Any) -> np.ndarray:
    """
    Return scale factor for the thermal expansion load of a binary isotropic
    material (solid and void) as product of the interpolated stiffness and
    the Rosen-Hashin interpolated heat expansion coefficient (see
    heatexpcoeff_binary_iso) with

        K = props["stiffness"] * Ks,  Kmin = eps * Ks,  Kmax = Ks,
        amin = 0, amax = 1.

    Parameters
    ----------
    xPhys : np.ndarray, shape (n,1)
        physical design variables.
    props : dict
        ``{"stiffness": np.ndarray of shape (n,1)}``, interpolated stiffness
        scale factor.
    eps : float
        stiffness scale factor of the void.
    Ks : float
        bulk modulus of the solid.

    Returns
    -------
    scale : np.ndarray, shape (n,1)
        scale factor to multiply with the thermal expansion load.

    """
    scale_C = props["stiffness"]
    scale_a = heatexpcoeff_binary_iso(xPhys=xPhys,
                                      K=scale_C*Ks,
                                      Kmin=eps*Ks,
                                      Kmax=Ks,
                                      amin=0., amax=1.)
    return scale_C * scale_a

def stiffness_heatexpcoeff_dx(xPhys: np.ndarray,
                              props: dict,
                              props_dx: dict,
                              eps: float,
                              Ks: float,
                              **kwargs: Any) -> np.ndarray:
    """
    Return the total derivative of stiffness_heatexpcoeff with regard to
    xPhys.

    Parameters
    ----------
    xPhys : np.ndarray, shape (n,1)
        physical design variables.
    props : dict
        ``{"stiffness": np.ndarray of shape (n,1)}``, interpolated stiffness
        scale factor.
    props_dx : dict
        ``{"stiffness": np.ndarray of shape (n,1)}``, its derivative with
        regard to xPhys.
    eps : float
        stiffness scale factor of the void.
    Ks : float
        bulk modulus of the solid.

    Returns
    -------
    scale_dx : np.ndarray, shape (n,1)
        derivative of the scale factor.

    """
    scale_C = props["stiffness"]
    scale_C_dx = props_dx["stiffness"]
    scale_a = heatexpcoeff_binary_iso(xPhys=xPhys,
                                      K=scale_C*Ks,
                                      Kmin=eps*Ks,
                                      Kmax=Ks,
                                      amin=0., amax=1.)
    scale_a_dx = heatexpcoeff_binary_iso_dx(xPhys=xPhys,
                                            K=scale_C*Ks,
                                            dKdx=scale_C_dx*Ks,
                                            Kmin=eps*Ks,
                                            Kmax=Ks,
                                            amin=0., amax=1.)
    return scale_C_dx * scale_a + scale_C * scale_a_dx

class LinearElasticity(FEMSolver):
    """
    Solver for linear elasticity:

        ρ ∂**2 u / ∂t**2  = ∇ · τ + f_b

        τ = C : ε

    where f_b describes body forces. So far we are restricted to stationary
    linear elasticity

       -div( C(x) : eps(u) ) = f  on Omega,   u = u_D  on Gamma_D

    with optional loads due to a prescribed uniform strain, body forces
    (e. g. gravity) and thermal expansion by a uniform temperature change.

    Linear elasticity is a preset of the FEMSolver: it parses the material
    properties and creates the operators. The material properties are
    interpolated outside of the solver from the specs in ``property_specs``.

    Parameters
    ----------
    mesh : dict
        mesh information as created by
        topoptlab.topology_opt.mesh.create_mesh. So far only the regular
        mesh type "uniform" with quadrilateral (2D) / hexahedral (3D)
        elements.
    bc : callable
        boundary conditions. Returns ``(u0, f, fixed, free, springs)`` given
        ``(nelx, nely, nelz, ndof)``.
    transient : bool
        elastodynamics. Not yet implemented.
    thermal_expansion : bool
        activates thermal expansion (see ``thermal_expansion_kw``).
    plane_stress : bool
        if True (default), use plane-stress formulation (2D only).
    order : int
        polynomial order of element. Only 1 implemented.
    pbc : bool or tuple of bool
        periodic boundary conditions per spatial direction (a single bool
        applies to all directions). Implemented by re-labelling the degrees
        of freedom of the opposite boundary nodes, so only for regular
        meshes.
    assembly_mode : str
        "full" or "lower" (exploits symmetry).
    interpol_kw : dict
        per property overrides of the default interpolation, e. g.
        ``{"E": {"func": ramp, "func_dx": ramp_dx, "q": 3.}}``.
    material_kw : dict or list of dict
        material properties. Recognised key sets:
          - isotropic   : ``{"Young's modulus": E, "Poisson's ratio": nu}``
          - orthotropic : ``{"Young's modulus x": ..., "Young's modulus y": ...,
                             "Poisson's ratio xy": ..., "shear modulus xy": ...}``
                         (3D adds z-components)
          - anisotropic : ``{"stiffness tensor": C}``
    thermal_expansion_kw : None or dict
        Required keys:
          - ``"thermal expansion tensor"``: np.ndarray, shape ``(ndim, ndim)``
            or ``(nel, ndim, ndim)`` for per-element expansion.
          - ``"delta_T"``: float. Uniform temperature change. A temperature
            field of a coupled solver is not yet supported.
        For isotropic materials the heat expansion coefficient is interpolated
        by Rosen-Hashin from the interpolated stiffness (see
        stiffness_heatexpcoeff), otherwise the load scales with the
        stiffness.
    body_forces_kw : dict
        optional keys:
          - ``"strain_uniform"``: np.ndarray, shape (nvoigt) or
            (nvoigt, n_lc). Prescribed uniform strain, one column per load
            case. Scales with the stiffness.
          - ``"density_coupled"``: np.ndarray, shape (ndim). Body force
            density (e. g. gravity). Scales with the density.
    fieldname : str
        name of the displacement field.
    stiffness_name : str
        global name of the property that scales the stiffness.
    expansion_name : str
        global name of the property that scales the thermal expansion load.
    density_name : str
        global name of the property that scales the body force.
    logger : None or BaseLogger
        logger.

    """

    def __init__(self,
                 mesh: dict,
                 bc: Callable,
                 transient: bool = False,
                 thermal_expansion: bool = False,
                 plane_stress: bool = True,
                 order: int = 1,
                 pbc: bool | tuple[bool, ...] = False,
                 assembly_mode: str = "full",
                 interpol_kw: dict = {},
                 material_kw: dict | list[dict] = {"Young's modulus": 1.0,
                                                   "Poisson's ratio": 0.3},
                 thermal_expansion_kw: None | dict = None,
                 body_forces_kw: dict = {},
                 fieldname: str = "u",
                 stiffness_name: str = "E",
                 expansion_name: str = "E_alpha",
                 density_name: str = "rho",
                 logger: None | BaseLogger = None,
                 **kwargs: Any) -> None:
        #
        logger = logger or EmptyLogger()
        #
        if transient:
            raise NotImplementedError("Elastodynamics not yet implemented.")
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
            raise NotImplementedError("Multi-material elasticity not yet supported.")
        self.material_kw = material_kw
        self.ndim = ndim
        self.plane_stress = plane_stress
        self.fieldname = fieldname
        self.pbc = (pbc,)*ndim if isinstance(pbc, bool) else tuple(pbc)
        self.log_material_properties(logger=logger)
        # terms of the weak form per category
        terms = {"core": [elasticity_operator(field=fieldname,
                                              c=self.C[0],
                                              stiffness=stiffness_name)],
                 "source": []}
        default_interpol_props = [stiffness_name]
        if "strain_uniform" in body_forces_kw:
            terms["source"].append(strain_operator(field=fieldname,
                                             c=self.C[0],
                                             eps=body_forces_kw["strain_uniform"],
                                             stiffness=stiffness_name))
        if "density_coupled" in body_forces_kw:
            terms["source"].append(bodyforce_operator(field=fieldname,
                                                b=body_forces_kw["density_coupled"],
                                                density=density_name))
        if thermal_expansion:
            if thermal_expansion_kw is None:
                raise ValueError("thermal_expansion=True requires thermal_expansion_kw.")
            if "delta_T" not in thermal_expansion_kw:
                raise NotImplementedError("Thermal expansion by a temperature "
                                          "field of a coupled solver not yet "
                                          "supported.")
            # isotropic: stiffness times Rosen-Hashin interpolated heat
            # expansion coefficient, which depends on the interpolated
            # stiffness. Otherwise the load scales with the stiffness.
            if self.symmetry == "isotropic":
                E = self.material_kw[0]["Young's modulus"]
                nu = self.material_kw[0]["Poisson's ratio"]
                interpol = {"func": stiffness_heatexpcoeff,
                            "func_dx": stiffness_heatexpcoeff_dx,
                            "depends": {"stiffness": stiffness_name},
                            "eps": terms["core"][0]["interpol"]["stiffness"]["eps"],
                            "Ks": E / (3.0 * (1.0 - 2.0 * nu))}
                default_interpol_props.append(expansion_name)
            else:
                interpol = terms["core"][0]["interpol"]["stiffness"]
                expansion_name = stiffness_name
            terms["source"].append(heatexpansion_operator(field=fieldname,
                                                    c=self.C[0],
                                                    a=thermal_expansion_kw["thermal expansion tensor"],
                                                    delta_T=thermal_expansion_kw["delta_T"],
                                                    interpol=interpol,
                                                    expansion=expansion_name))
        #
        super().__init__(mesh=mesh,
                         bc=bc,
                         terms=terms,
                         fields=[{"name": fieldname, "ncomp": ndim,
                                  "order": order}],
                         assembly_mode=assembly_mode,
                         interpol_kw=interpol_kw,
                         default_interpol_props=default_interpol_props,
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
        Parse, validate, log and cache the stiffness tensors from
        ``self.material_kw``. Sets ``self.symmetry`` to the most general
        symmetry class across all materials (``"isotropic"`` <
        ``"orthotropic"`` < ``"anisotropic"``) and ``self.C`` to the list of
        stiffness tensors in Voigt notation.

        Parameters
        ----------
        logger : None or BaseLogger
            logger.

        Returns
        -------
        props : dict
            ``{"stiffness": {"symmetry": str, "materials": list}}``.

        """
        #
        logger = logger or EmptyLogger()
        logger.info("Material Properties for FEM LinearElasticity solver for "
                    f"field {self.fieldname}")
        # stiffness related properties
        n_shear = int(((self.ndim + 1) * self.ndim) / 2) - self.ndim
        symmetries = ["isotropic", "orthotropic", "anisotropic"]
        prop_names = [["Young's modulus",
                       "Poisson's ratio",
                       "shear modulus",
                       "bulk modulus",
                       "Lamé's first parameter",
                       "P-wave modulus"],
                      ["Young's modulus x", "Young's modulus y", "Young's modulus z"][:self.ndim] +
                      ["Poisson's ratio xy", "Poisson's ratio xz", "Poisson's ratio yz"][:n_shear] +
                      ["shear modulus xy", "shear modulus xz", "shear modulus yz"][:n_shear],
                      ["stiffness tensor"]]
        arg_names = [["E", "nu"],
                     ["Ex", "Ey", "Ez"][:self.ndim] +
                     ["nu_xy", "nu_xz", "nu_yz"][:n_shear] +
                     ["G_xy", "G_xz", "G_yz"][:n_shear],
                     ["x"]]
        if self.ndim == 2:
            converter_functions = [[partial(isotropic_2d,
                                            plane_stress=self.plane_stress),
                                    partial(isotropic_2d,
                                            plane_stress=self.plane_stress),
                                    partial(isotropic_2d,
                                            plane_stress=self.plane_stress)],
                                   [None,
                                    partial(orthotropic_2d,
                                            plane_stress=self.plane_stress),
                                    partial(orthotropic_2d,
                                            plane_stress=self.plane_stress)],
                                   [None,
                                    None,
                                    identity]]
        else:
            converter_functions = [[isotropic_3d,
                                    isotropic_3d,
                                    isotropic_3d],
                                   [None,
                                    orthotropic_3d,
                                    orthotropic_3d],
                                   [None,
                                    None,
                                    identity]]
        #
        props, symmetry = log_material_properties(
                               material_kw=self.material_kw,
                               symmetries=symmetries,
                               names=prop_names,
                               arg_names=arg_names,
                               converter_functions=converter_functions,
                               logger=logger)
        #
        self.symmetry = symmetry
        self.C = props
        return {"stiffness": {"symmetry": symmetry,
                              "materials": props}}
