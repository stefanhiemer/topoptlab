# SPDX-License-Identifier: GPL-3.0-or-later
from typing import Any
from collections.abc import Callable, Iterator

import numpy as np

from topoptlab.problem_solver import ProblemSolver
from topoptlab.fem import create_matrixinds
from topoptlab.fem_solvers.discretization import (create_dof_layout,
                                                  join_fields,
                                                  split_fields,
                                                  create_assembly_structure,
                                                  assemble_global_matrix)
from topoptlab.fem_solvers.bc_routines import (split_dirichlet,
                                               convert_matrix,
                                               canonicalize_bc,
                                               create_constraints,
                                               bc_terms)
from topoptlab.fem_solvers.operators import canonicalize_term
from topoptlab.solve_linsystem import solve_lin
from topoptlab.log_utils import BaseLogger, EmptyLogger

ALL_CHANGES = frozenset({"design", "state", "load", "time"})

class FEMSolver(ProblemSolver):
    """
    Generic finite element solver for one or several fields solved together
    (monolithically). The problem is split into chunks:

    The constructor only declares the problem (fields, terms and their
    discretizations in ``discretizations``), no arrays are built. Everything
    else is set up once by ``discretize`` (see ProblemSolver), so the
    minimal setup is ``Solver(...).discretize()``:

    - discretization (``setup_discretization``): edofMat per field created
      by the solver (``_create_edofMat``) or taken over from another solver
      with the identical discretization, DOF layout of all fields,
      matrix indices per block and assembly structure (see
      topoptlab.fem_solvers.discretization);
    - boundary conditions (``setup_bc``): static constraint structure
      (Dirichlet partition) plus boundary condition terms;
    - terms (``setup_terms``): reference element contributions of scaling
      terms, interpolation specs of the material properties.

    Pipeline per evaluation:

    1. ``collect_terms``: evaluate the terms of all categories (cached
       according to their "computed" key) at the current iterate ``u``,
    2. ``assemble_system``: scatter into the global matrix (tangent or
       secant), the external loads and the internal forces,
    3. ``apply_constraints``: split into free and Dirichlet blocks,
    4. ``solve_discrete_system``: solve (so far stationary). Linear problems
       take one linearized step, nonlinear problems (a term has "state" in
       its "computed" set) iterate with ``_nonlinear_solve``,
    5. ``derived_quantities``: e. g. reactions.

    ``assemble`` runs 1-3, ``solve`` runs 4-5 (the ProblemSolver
    interface). ``adjoint`` and ``sensitivity`` reuse the evaluated terms.
    Solvers with special iteration schemes override
    ``solve_discrete_system`` and use stages 1-3, ``_linearized_step`` and
    ``_nonlinear_solve`` as building blocks.

    All terms are written in residual form R(u) = f_int(u) - f_ext = 0. For
    linear terms f_int = K_e u_e, nonlinear terms return their internal force
    together with the tangent (linearization "newton") or the secant
    (linearization "picard"), see topoptlab.fem_solvers.operators.

    Terms are given as one list per category (e. g. "core", "source",
    "boundary", "constraint"); the categories are defined by the physics of
    the solver (preset). Element terms are the operators of
    topoptlab.fem_solvers.operators, the boundary conditions add nodal and
    Dirichlet terms (see topoptlab.fem_solvers.bc_routines.bc_terms).

    The degrees of freedom are ordered in blocks by field, i. e. the global
    vector is [u_0, u_1, ...] where u_i are the degrees of freedom of the
    i-th field in ``fields``. Likewise the element degrees of freedom are
    ordered in blocks by field. A term contributes to the block of its
    "row" (test function) and "col" (trial function) field. ``split`` and
    ``join`` convert between global vectors and dictionaries of fields.

    The material properties are not interpolated by the solver. They are
    evaluated outside (see topoptlab.topology_opt.properties) from the
    interpolation specs in ``property_specs``.

    Parameters
    ----------
    mesh : dict
        mesh information as created by
        topoptlab.topology_opt.mesh.create_mesh. Must contain "type",
        "regular", "ndim" and "element_type". So far only the regular mesh
        type "uniform" (additionally "nelx", "nely", "nelz", "l").
    bc : callable or dict
        boundary conditions. A callable is given ``(nelx, nely, nelz,
        ndof)`` and returns either the legacy tuple ``(u, f, fixed, free,
        springs)`` or a dict with the keys "u", "f", "fixed", "free",
        "robin", "springs" (see
        topoptlab.fem_solvers.bc_routines.canonicalize_bc).

        For several fields a dict ``{fieldname: callable}`` where each
        callable is given the number of degrees of freedom of its field and
        returns indices of its field. The number of load cases (columns) of
        all fields must either be equal or 1.
    terms : dict
        ``{category: list of terms}`` of the weak form, e. g.
        ``{"core": [conduction_operator(...)], "source":
        [source_operator(...)]}``.
    fields : list of dict
        fields solved for: ``{"name": str, "ncomp": int, "order": int,
        "family": str, "continuity": str}`` with "ncomp" the number of
        components of the field. Optional are "order" (default
        1), "family" (default "lagrange") and "continuity" ("C0" or "DG",
        default "C0"). The cell type comes from the mesh
        (``mesh["element_type"]``). Which combinations are available is
        decided by ``_create_edofMat`` of each solver. The first field is
        the main field of the solver (``fieldname``).
    assembly_mode : str
        "full" or "lower" (exploits symmetry of the whole system matrix).
    calculate_reactions : bool
        compute the reactions at the Dirichlet degrees of freedom
        r_d = K_df u_f + K_dd u_d - f_d, i. e. the load the boundary
        condition has to apply so that K u = f + r. Returned by ``solve`` as
        ``"<fieldname>_react"`` (zero at the free degrees of freedom).
    interpol_kw : dict
        per property overrides of the default interpolation of the terms,
        e. g. ``{"k": {"func": ramp, "func_dx": ramp_dx, "q": 3.}}``.
    default_interpol_props : list of str
        global names of the properties to which interpolation keywords
        without property name (e. g. ``{"eps": 1e-3, "penal": 3.}``) apply.
        The first one is the main property of the solver (its reference
        element matrix is stored in ``_KE0`` for the objective functions).
    logger : None or BaseLogger
        logger.

    """

    def __init__(self,
                 mesh: dict,
                 bc: Callable | dict,
                 terms: dict[str, list[dict]],
                 fields: list[dict],
                 assembly_mode: str = "full",
                 calculate_reactions: bool = False,
                 interpol_kw: dict = {},
                 default_interpol_props: list[str] = [],
                 logger: None | BaseLogger = None,
                 **kwargs: Any) -> None:
        #
        logger = logger or EmptyLogger()
        #
        self.fields = [{"order": 1,
                        "family": "lagrange",
                        "continuity": "C0", **field} \
                       for field in fields]
        self.fieldnames = [field["name"] for field in self.fields]
        self.fieldname = self.fieldnames[0]
        #
        self.mesh = mesh
        self.ndim = mesh["ndim"]
        self.assembly_mode = assembly_mode
        #
        self.calculate_reactions = calculate_reactions
        self.default_interpol_props = default_interpol_props
        self.terms = {category: [canonicalize_term(term) for term in term_list] \
                      for category, term_list in terms.items()}
        # only terms between fields of this solver. Coupling terms to fields
        # of other solvers need the coupling adjoint (see
        # solver_architecture_plan.md phase 4).
        for _, _, term in self._iter_terms():
            if term["row"] not in self.fieldnames or \
               term["col"] not in self.fieldnames + [None]:
                raise NotImplementedError(f"term {term['name']} couples "
                                          f"{term['row']} and {term['col']}. "
                                          "Coupling terms to fields of "
                                          "other solvers not yet supported.")
        # discretization of each field, used to find redundant indexing
        # between solvers (see topoptlab.problem_solver.communicate)
        self.discretizations = {field["name"]: {
                                    "discretization": "fem",
                                    "mesh": self.mesh,
                                    "domain": None,
                                    "element": (field["family"],
                                                field["order"],
                                                field["continuity"]),
                                    "numbering": self._numbering_options(),
                                    "ncomp": field["ncomp"]} \
                                for field in self.fields}
        # needed by discretize
        self._bc = bc
        self._interpol_kw = interpol_kw
        self._logger = logger
        self._discretized = False
        return

    def discretize(self,
                   shared: dict = {}) -> "FEMSolver":
        """
        Set up everything that depends on the discretization and does not
        change afterwards: indexing, DOF layout and assembly structure,
        boundary conditions and terms.

        Parameters
        ----------
        shared : dict
            ``{fieldname: (provider, provider_fieldname)}`` for fields whose
            edofMat is taken over from another (already discretized) solver
            or an earlier field of this solver (see
            topoptlab.problem_solver.communicate). All other edofMats are
            built by ``_create_edofMat``.

        Returns
        -------
        self : FEMSolver
            the solver itself.
        """
        self.setup_discretization(shared=shared)
        self.setup_bc(bc=self._bc)
        self.setup_terms(interpol_kw=self._interpol_kw)
        self.log_operators(logger=self._logger)
        # one tangent per load case would be needed
        self.nonlinear = any("state" in term["computed"] \
                             for _, _, term in self._iter_terms())
        if self.nonlinear and self.n_rhs != 1:
            raise NotImplementedError("Nonlinear terms only for a single load "
                                      "case.")
        #
        self._evaluated = {}
        self._terms = {}
        self._fact = None
        self._precond = None
        self._discretized = True
        return self

    # setup routines
    def _iter_terms(self,
                    kinds: tuple[str, ...] = ("element",
                                              "nodal",
                                              "dirichlet")
                    ) -> Iterator[tuple[str, int, dict]]:
        """
        Iterate over all terms of the given kinds.

        Parameters
        ----------
        kinds : tuple of str
            kinds of terms ("element", "nodal", "dirichlet").

        Yields
        ------
        category : str
            category of the term.
        i : int
            index of the term in its category.
        term : dict
            term (see topoptlab.fem_solvers.operators).

        """
        for category, term_list in self.terms.items():
            for i, term in enumerate(term_list):
                if term["kind"] in kinds:
                    yield category, i, term
        return

    def _create_edofMat(self,
                        field: dict) -> np.ndarray:
        """
        Create the element degree of freedom matrix of one field of this
        solver (field-local numbering). Depends on the mesh (regular or not,
        cell type), the field description (family, order, continuity, ncomp)
        and the numbering options (``_numbering_options``), so it is
        implemented by each solver. It must not depend on anything else, as
        fields with identical ``discretizations`` share the result. For
        regular meshes the create_edofMat routines of the elements are used,
        for irregular meshes topoptlab.fem.create_edofMat_from_nodes.

        Parameters
        ----------
        field : dict
            canonical field description (entry of ``self.fields``).

        Returns
        -------
        edofMat : np.ndarray of shape (nel,n_edof)
            element degree of freedom matrix of the field.
        """
        raise NotImplementedError

    def _numbering_options(self) -> dict:
        """
        Solver specific options that change the numbering of the degrees of
        freedom (e. g. periodic boundary conditions by re-labelling). Part
        of ``self.discretizations``, so every option ``_create_edofMat``
        reads must be returned here. Only options that deviate from the
        default numbering, so solvers without the option compare equal.

        Returns
        -------
        options : dict
            hashable values only.
        """
        return {}

    def setup_discretization(self,
                             shared: dict = {}) -> None:
        """
        Create the discretization for the mesh in ``self.mesh``: mesh size
        quantities (number of elements, on regular meshes also the element
        side lengths), edofMats of the fields (``_create_edofMat`` or taken
        over from the providers in ``shared``), DOF
        layout of all fields, matrix indices of the blocks of the system
        matrix occurring in the matrix terms and assembly structure (see
        topoptlab.fem_solvers.discretization).

        Parameters
        ----------
        shared : dict
            ``{fieldname: (provider, provider_fieldname)}``, see discretize.

        Returns
        -------
        None

        """
        self.nel = self.mesh["n_el"]
        self.regular = self.mesh["regular"]
        if self.regular:
            self.nelx = self.mesh["nelx"]
            self.nely = self.mesh["nely"]
            self.nelz = self.mesh["nelz"]
            # element side lengths, used by the operators to build the
            # elements. Irregular meshes need the node coordinates of each
            # element instead.
            self.l = self.mesh["l"]
        # edofMats per field, built or taken over (shared arrays must never
        # be modified in place). The provider may be this solver itself.
        self.edofMats = {}
        for field in self.fields:
            if field["name"] in shared:
                provider, provider_name = shared[field["name"]]
                self.edofMats[field["name"]] = provider.edofMats[provider_name]
            else:
                self.edofMats[field["name"]] = self._create_edofMat(field=field)
        self.layout = create_dof_layout(self.edofMats)
        self.ndof = self.layout["ndof"]
        self.field_ndof = self.layout["field_ndof"]
        self.edofMat = self.layout["edofMat"]
        self._globdofs_slices = self.layout["globdofs_slices"]
        self._el_slices = self.layout["el_slices"]
        # matrix indices of the blocks (row field, column field) that occur
        # in the matrix terms
        indices = {}
        for _, _, term in self._iter_terms(kinds=("element",)):
            block = (term["row"], term["col"])
            if term["type"] != "matrix" or block in indices:
                continue
            if term["row"] != term["col"]:
                raise NotImplementedError(f"term {term['name']}: off-diagonal "
                                          "blocks not yet supported "
                                          "(create_matrixinds only for "
                                          "square blocks).")
            indices[block] = create_matrixinds(self.edofMats[term["row"]],
                                               mode=self.assembly_mode)
        self.assembly = create_assembly_structure(indices=indices,
                                                  layout=self.layout,
                                                  mode=self.assembly_mode)
        return

    def setup_bc(self,
                 bc: Callable | dict) -> None:
        """
        Evaluate and canonicalize the boundary conditions of all fields.
        Creates the static constraint structure (``fixed``, ``free``), adds
        the boundary condition terms to the categories "source",
        "boundary" and "constraint" (see
        topoptlab.fem_solvers.bc_routines.bc_terms) and sets the initial
        state ``u`` and the nodal loads ``f`` (global numbering).

        Parameters
        ----------
        bc : callable or dict
            boundary conditions (see class docstring).

        Returns
        -------
        None

        """
        if callable(bc):
            bc = {self.fieldname: bc}
        bcs = {name: canonicalize_bc(bc[name](nelx=self.nelx,
                                              nely=self.nely,
                                              nelz=self.nelz,
                                              ndof=self.field_ndof[name]),
                                     ndof=self.field_ndof[name])
               for name in self.fieldnames}
        # fields with one column are broadcast to all load cases
        self.n_rhs = max(b["u"].shape[1] for b in bcs.values())
        self.constraints = create_constraints(bcs=bcs, layout=self.layout)
        self.fixed = self.constraints["fixed"]
        self.free = self.constraints["free"]
        for category, term_list in bc_terms(bcs=bcs,
                                            layout=self.layout,
                                            n_rhs=self.n_rhs).items():
            self.terms.setdefault(category, []).extend(term_list)
        # initial state (incl. Dirichlet values) and nodal loads
        self.u = np.zeros((self.ndof, self.n_rhs))
        self.f = np.zeros((self.ndof, self.n_rhs))
        for name, b in bcs.items():
            self.u[self._globdofs_slices[name]] = b["u"]
            self.f[self._globdofs_slices[name]] = b["f"]
        return

    def setup_terms(self, interpol_kw: dict) -> None:
        """
        Reference element contributions of the scaling element terms, the
        reference element matrix of the main property (``_KE0``, used by the
        objectives) and the interpolation specs of all material properties
        (``property_specs``).

        Parameters
        ----------
        interpol_kw : dict
            per property overrides of the default interpolation.

        Returns
        -------
        None

        """
        self._ref = {(category, i): term["func"](ndim=self.ndim, l=self.l,
                                                 **term["kw"]) \
                     for category, i, term in self._iter_terms(kinds=("element",)) \
                     if term["scaling"] and "state" not in term["computed"]}
        self._KE0 = None
        for category, i, term in self._iter_terms(kinds=("element",)):
            if term["type"] == "matrix" and term["scaling"] and \
               "state" not in term["computed"] and \
               self.default_interpol_props[0] in term["props"].values():
                self._KE0 = self._ref[(category, i)][0]
                break
        self.property_specs = {}
        for _, _, term in self._iter_terms(kinds=("element",)):
            for role, name in term["props"].items():
                spec = dict(term["interpol"][role])
                if name in interpol_kw:
                    spec.update(interpol_kw[name])
                self.property_specs[name] = spec
        return

    def log_operators(self,
                      logger: None | BaseLogger = None) -> None:
        """
        Log fields, terms per category and the interpolation of the material
        properties.

        Parameters
        ----------
        logger : None or BaseLogger
            logger.

        Returns
        -------
        None

        """
        logger = logger or EmptyLogger()
        lines = [f"Fields of {type(self).__name__}: {self.fields}",
                 "Terms:"]
        for category, term_list in self.terms.items():
            lines.append(f"  {category}:")
            for term in term_list:
                line = f"    {term['name']}: kind={term['kind']}, " \
                       f"type={term['type']}, row={term['row']}, " \
                       f"col={term['col']}, computed={sorted(term['computed'])}"
                if term["kind"] == "element":
                    line += f", props={term['props']}, " \
                            f"scaling={term['scaling']}"
                else:
                    line += f", ndofs={len(term['dofs'])}"
                lines.append(line)
        lines.append("Interpolation of material properties:")
        for name, spec in self.property_specs.items():
            call_kw = {k: v for k, v in spec.items() \
                       if k not in ("func", "func_dx", "depends")}
            if "depends" in spec:
                call_kw["depends"] = spec["depends"]
            lines.append(f"  {name}: func={spec['func'].__name__}, "
                         f"func_dx={spec['func_dx'].__name__}, "
                         f"default_kw={call_kw}")
        logger.info("\n".join(lines))
        return

    @property
    def default_interpol_kw(self) -> dict:
        """
        Interpolation keywords used by the driver as baseline before applying
        user overrides. Empty as the defaults are in ``property_specs``.

        Returns
        -------
        default_interpol_kw : dict
            empty dictionary.

        """
        return {}

    def join(self, fields: dict) -> np.ndarray:
        """
        Join the fields of this solver to one global vector (see
        topoptlab.fem_solvers.discretization.join_fields).

        Parameters
        ----------
        fields : dict
            ``{fieldname: np.ndarray of shape (ndof_field,n)}``. Missing
            fields of this solver are set to zero, other keys are ignored.

        Returns
        -------
        u : np.ndarray, shape (ndof,n)
            global vector.

        """
        return join_fields(layout=self.layout, fields=fields)

    def split(self, u: np.ndarray) -> dict:
        """
        Split a global vector into the fields of this solver (see
        topoptlab.fem_solvers.discretization.split_fields).

        Parameters
        ----------
        u : np.ndarray, shape (ndof,n)
            global vector.

        Returns
        -------
        fields : dict
            ``{fieldname: np.ndarray of shape (ndof_field,n)}``. Views of u.

        """
        return split_fields(layout=self.layout, u=u)
        
    # elements, global system and constraints

    def assemble(self,
                 state: dict = {},
                 parameters: dict = {},
                 solver_kw: dict = {},
                 lin_solver_kw: dict = {},
                 logger: None | BaseLogger = None,
                 ) -> dict:
        """
        Pipeline stages 1-3: evaluate the terms with the material properties
        in parameters["props"], assemble the global system and apply the
        constraints.

        Parameters
        ----------
        state : dict
            fields.
        parameters : dict
            design variables / problem parameters. Must contain "props".
        solver_kw : dict
            solver settings.
        lin_solver_kw : dict
            linear solver settings. Must contain "name".
        logger : None or BaseLogger
            logger.

        Returns
        -------
        system : dict
            see ``apply_constraints``.

        """
        evaluated = self.collect_terms(state=state,
                                       parameters=parameters)
        system = self.assemble_system(evaluated=evaluated,
                                      lin_solver_kw=lin_solver_kw)
        return self.apply_constraints(system=system,
                                      evaluated=evaluated,
                                      lin_solver_kw=lin_solver_kw)

    def collect_terms(self,
                      state: dict = {},
                      parameters: dict = {},
                      changed: frozenset = ALL_CHANGES,
                      linearization: str = "newton") -> dict:
        """
        Pipeline stage 1: evaluate all terms at the current iterate
        ``self.u``. A term is re-evaluated if it has not been evaluated yet
        or if its "computed" set intersects ``changed``; otherwise the cached
        evaluation is reused.

        Element terms that are not plain scaling terms get the iterate at the
        elements as keyword ``state``: ``{fieldname: np.ndarray of shape
        (nel,n_edof_field,n_rhs)}``. Nonlinear terms ("state" in "computed")
        additionally get ``linearization`` and return

        - scaling (linear in their property, K_e = p_e K_e0(u),
          f_e = p_e f_e0(u)): ``(Ke0, fe0)``,
        - otherwise: ``(Ke, fe, {role: dfe/dp})``

        with Ke of shape (nel,n_edof_row,n_edof_col) the tangent ("newton")
        or the secant ("picard") and fe of shape (nel,n_edof_row) the
        internal force.

        Parameters
        ----------
        state : dict
            fields. Reserved for fields of other solvers (coupling terms),
            not yet used. The fields of this solver are taken from ``self.u``.
        parameters : dict
            design variables / problem parameters. Must contain "props".
        changed : frozenset
            what changed since the last evaluation, subset of {"design",
            "state", "load", "time"}. Default: everything.
        linearization : str
            "newton" or "picard", passed to the nonlinear terms.

        Returns
        -------
        evaluated : dict
            ``{(category, index): {"values": ..., "fint": None or
            np.ndarray, "dvalues": None or {role: ...}}}``. Element terms:
            values of shape (nel,n_edof_row,n_edof_col) or
            (nel,n_edof_row,n_col), "fint" the internal force of nonlinear
            terms of shape (nel,n_edof_row,1) (None for linear terms, their
            internal force is K_e u_e), "dvalues" the derivatives of the
            element contribution (linear non-scaling terms) or of the
            internal force (nonlinear terms) with regard to the property of
            each role. Nodal and Dirichlet terms: their "values".

        """
        # iterate at the elements, gathered only if needed
        u_el = None
        for category, i, term in self._iter_terms():
            key = (category, i)
            if key in self._evaluated and not term["computed"] & changed:
                continue
            nonlinear = "state" in term["computed"]
            if term["kind"] == "element" and \
               (nonlinear or not term["scaling"]) and u_el is None:
                u_el = {name: u[self.edofMats[name]] \
                        for name, u in self.split(self.u).items()}
            if term["kind"] != "element":
                evaluated = {"values": term["values"],
                             "fint": None,
                             "dvalues": None}
            elif term["scaling"] and not nonlinear:
                # one property per scaling term
                name = list(term["props"].values())[0]
                evaluated = {"values": parameters["props"][name][:, 0, None, None] \
                                       * self._ref[key],
                             "fint": None,
                             "dvalues": None}
            elif term["scaling"]:
                (role, name), = term["props"].items()
                Ke0, fe0 = term["func"](ndim=self.ndim,
                                        l=self.l,
                                        state=u_el,
                                        linearization=linearization,
                                        **term["kw"])
                p = parameters["props"][name][:, 0]
                evaluated = {"values": p[:, None, None] * Ke0,
                             "fint": p[:, None, None] * fe0[:, :, None],
                             "dvalues": {role: fe0}}
            elif nonlinear:
                Ke, fe, dfe = term["func"](ndim=self.ndim,
                                           l=self.l,
                                           props={role: parameters["props"][name] \
                                                  for role, name in term["props"].items()},
                                           state=u_el,
                                           linearization=linearization,
                                           **term["kw"])
                evaluated = {"values": Ke,
                             "fint": fe[:, :, None],
                             "dvalues": dfe}
            else:
                values, dvalues = term["func"](ndim=self.ndim,
                                               l=self.l,
                                               props={role: parameters["props"][name] \
                                                      for role, name in term["props"].items()},
                                               state=u_el,
                                               **term["kw"])
                evaluated = {"values": values,
                             "fint": None,
                             "dvalues": dvalues}
            self._evaluated[key] = evaluated
        return self._evaluated

    def assemble_system(self,
                        evaluated: dict,
                        lin_solver_kw: dict) -> dict:
        """
        Pipeline stage 2: scatter the evaluated element and nodal terms into
        the global matrix (tangent or secant), the external loads and the
        internal forces at the current iterate. Dirichlet terms are handled
        by ``apply_constraints``.

        Parameters
        ----------
        evaluated : dict
            evaluated terms from ``collect_terms``.
        lin_solver_kw : dict
            linear solver settings. Must contain "name".

        Returns
        -------
        system : dict
            ``{"K": scipy.sparse.csc_array (ndof,ndof), "f": np.ndarray
            (ndof,n_rhs) external loads, "f_int": np.ndarray (ndof,n_rhs)
            internal forces}`` (global numbering, no constraints applied).
            The residual is R = f_int - f.

        """
        # TODO(irregular): one n_edof for all elements, i. e. one element type
        # for the whole mesh. Meshes with different element types need one
        # Kes array (and edofMat) per element type.
        n_edof = self.edofMat.shape[1]
        Kes = np.zeros((self.nel, n_edof, n_edof))
        f = np.zeros((self.ndof, self.n_rhs))
        nodal_dofs, nodal_values = [], []
        for category, i, term in self._iter_terms(kinds=("element", "nodal")):
            if term["dt_order"] != 0:
                raise NotImplementedError(f"term {term['name']}: time "
                                          "derivatives not yet supported.")
            values = evaluated[(category, i)]["values"]
            if term["kind"] == "element":
                rows = self._el_slices[term["row"]]
                if term["type"] == "matrix":
                    Kes[:, rows, self._el_slices[term["col"]]] += values
                elif term["type"] == "rhs":
                    # one column for all load cases or one per load case
                    edofs = self.edofMat[:, rows].flatten()
                    for j in np.arange(self.n_rhs):
                        np.add.at(f[:, j], edofs,
                                  values[:, :, min(j, values.shape[2]-1)].flatten())
                else:
                    raise ValueError(f"Unknown term type: {term['type']}")
            else:
                if term["type"] == "matrix":
                    nodal_dofs.append(term["dofs"])
                    nodal_values.append(values)
                else:
                    np.add.at(f, term["dofs"], values)
        self._terms = {"Kes": Kes}
        nodal = (np.concatenate(nodal_dofs), np.concatenate(nodal_values)) \
                if nodal_dofs else None
        K = assemble_global_matrix(structure=self.assembly,
                                   Kes=Kes,
                                   el_slices=self._el_slices,
                                   solver=lin_solver_kw["name"],
                                   nodal=nodal)
        return {"K": K,
                "f": f,
                "f_int": self.internal_force(evaluated=evaluated)}

    def internal_force(self, evaluated: dict) -> np.ndarray:
        """
        Internal forces f_int(u) at the current iterate ``self.u``: K_e u_e
        for linear element terms, the returned internal force for nonlinear
        element terms and h u for nodal matrix terms (Robin).

        Parameters
        ----------
        evaluated : dict
            evaluated terms from ``collect_terms``. The internal forces of
            nonlinear terms are those of the iterate they were evaluated at.

        Returns
        -------
        f_int : np.ndarray, shape (ndof,n_rhs)
            internal forces (global numbering).

        """
        u_el = self.u[self.edofMat]
        fint_el = np.zeros(u_el.shape)
        f_int = np.zeros(self.u.shape)
        for category, i, term in self._iter_terms(kinds=("element", "nodal")):
            if term["type"] != "matrix":
                continue
            ev = evaluated[(category, i)]
            if term["kind"] == "nodal":
                np.add.at(f_int, term["dofs"],
                          ev["values"][:, None] * self.u[term["dofs"]])
                continue
            rows = self._el_slices[term["row"]]
            if ev["fint"] is None:
                fint_el[:, rows] += ev["values"] @ u_el[:, self._el_slices[term["col"]]]
            else:
                fint_el[:, rows] += ev["fint"]
        for j in np.arange(self.u.shape[1]):
            f_int[:, j] += np.bincount(self.edofMat.ravel(),
                                       weights=fint_el[:, :, j].ravel(),
                                       minlength=self.ndof)
        return f_int

    def apply_constraints(self,
                          system: dict,
                          evaluated: dict,
                          lin_solver_kw: dict) -> dict:
        """
        Pipeline stage 3: split the global system into free and Dirichlet
        blocks and collect the Dirichlet values.

        Parameters
        ----------
        system : dict
            ``{"K", "f", "f_int"}`` from ``assemble_system``.
        evaluated : dict
            evaluated terms from ``collect_terms``.
        lin_solver_kw : dict
            linear solver settings. Must contain "name".

        Returns
        -------
        system : dict
            ``{"K": K_ff (linear solver format), "K_fd" (scipy), "f":
            external loads of all dofs, "f_int": internal forces of all dofs
            at the current iterate, "u_d": Dirichlet values shape
            (nfixed,n_rhs)}``. See ``split_dirichlet``.

        """
        # fill in dirichlet values
        u = np.zeros((self.ndof, self.n_rhs))
        for category, i, term in self._iter_terms(kinds=("dirichlet",)):
            u[term["dofs"]] = evaluated[(category, i)]["values"]
        # apply dirichlet boundary
        blocks = split_dirichlet(K=system["K"],
                                 free=self.free,
                                 fixed=self.fixed,
                                 blocks=("ff", "fd"),
                                 storage=self.assembly_mode)
        #
        return {"K": convert_matrix(K=blocks["ff"],
                                    solver=lin_solver_kw["name"]),
                "K_fd": blocks["fd"],
                "f": system["f"],
                "f_int": system["f_int"],
                "u_d": u[self.fixed]}
                
    # solution of the problem (linear, nonlinear)

    def solve(self,
              system: dict = {},
              state: dict = {},
              parameters: dict = {},
              solver_kw: dict = {},
              lin_solver_kw: dict = {},
              preconditioner_kw: dict = {},
              logger: None | BaseLogger = None,
              ) -> dict[str, Any]:
        """
        Pipeline stages 4-5: solve the discrete system and compute the
        derived quantities.

        Parameters
        ----------
        system : dict
            assembled system from ``assemble``.
        state : dict
            fields.
        parameters : dict
            design variables / problem parameters.
        solver_kw : dict
            solver settings.
        lin_solver_kw : dict
            linear solver settings. Must contain "name".
        preconditioner_kw : dict
            preconditioner settings. Must contain "name".
        logger : None or BaseLogger
            logger.

        Returns
        -------
        fields : dict
            ``{fieldname: np.ndarray of shape (ndof_field,n_rhs)}`` for each
            field plus the derived quantities (see ``derived_quantities``).

        """
        system = self.solve_discrete_system(system=system,
                                            state=state,
                                            parameters=parameters,
                                            solver_kw=solver_kw,
                                            lin_solver_kw=lin_solver_kw,
                                            preconditioner_kw=preconditioner_kw,
                                            logger=logger)
        fields = self.split(self.u)
        fields.update(self.derived_quantities(system=system))
        return fields

    def solve_discrete_system(self,
                              system: dict,
                              state: dict,
                              parameters: dict,
                              solver_kw: dict,
                              lin_solver_kw: dict,
                              preconditioner_kw: dict,
                              logger: None | BaseLogger = None) -> dict:
        """
        Pipeline stage 4: solve the discrete system for ``self.u`` and store
        the system of the solution (tangent at convergence) in
        ``self._system`` for the adjoint. Linear problems take one
        linearized step from the current iterate, nonlinear problems iterate
        with ``_nonlinear_solve``. So far stationary.

        Override this method for special iteration schemes and use the
        pipeline stages 1-3, ``_linearized_step`` and ``_nonlinear_solve``.

        Parameters
        ----------
        system : dict
            system from ``assemble``. Ignored by nonlinear problems that
            assemble at each iterate.
        state : dict
            fields.
        parameters : dict
            design variables / problem parameters. Must contain "props".
        solver_kw : dict
            solver settings, nonlinear iteration settings in
            ``solver_kw["nonlinear"]`` (see ``_nonlinear_solve``).
        lin_solver_kw : dict
            linear solver settings. Must contain "name".
        preconditioner_kw : dict
            preconditioner settings. Must contain "name".
        logger : None or BaseLogger
            logger.

        Returns
        -------
        system : dict
            system of the solution (see ``apply_constraints``).

        """
        if self.nonlinear:
            system = self._nonlinear_solve(state=state,
                                           parameters=parameters,
                                           solver_kw=solver_kw,
                                           lin_solver_kw=lin_solver_kw,
                                           preconditioner_kw=preconditioner_kw,
                                           logger=logger)
        else:
            self.u += self._linearized_step(system=system,
                                            lin_solver_kw=lin_solver_kw,
                                            preconditioner_kw=preconditioner_kw,
                                            logger=logger)
        self._system = system
        return system

    def _linearized_step(self,
                         system: dict,
                         lin_solver_kw: dict,
                         preconditioner_kw: dict,
                         logger: None | BaseLogger = None) -> np.ndarray:
        """
        One linearized step du from the current iterate u

            K_ff du_f = -R_f - K_fd du_d ,   du_d = u_d - u[fixed]

        with R = f_int - f and K the tangent (Newton) or the secant (Picard),
        depending on the linearization the system was assembled with. For a
        linear problem u + du is the solution. Caches the factorization and
        the preconditioner for the adjoint.

        Parameters
        ----------
        system : dict
            system at the current iterate (see ``apply_constraints``).
        lin_solver_kw : dict
            linear solver settings. Must contain "name".
        preconditioner_kw : dict
            preconditioner settings. Must contain "name".
        logger : None or BaseLogger
            logger.

        Returns
        -------
        du : np.ndarray, shape (ndof,n_rhs)
            increment of all degrees of freedom.

        """
        logger = logger or EmptyLogger()
        du = np.zeros(self.u.shape)
        du[self.fixed] = system["u_d"] - self.u[self.fixed]
        R_f = system["f_int"][self.free] - system["f"][self.free]
        du[self.free], self._fact, self._precond = solve_lin(
            K=system["K"],
            rhs=-R_f - system["K_fd"] @ du[self.fixed],
            rhs0=np.zeros(R_f.shape),
            solver=lin_solver_kw["name"],
            solver_kw={k: v for k, v in lin_solver_kw.items() if k != "name"},
            factorization=self._fact,
            preconditioner=preconditioner_kw["name"],
            preconditioner_kw={k: v for k, v in preconditioner_kw.items() \
                               if k != "name"},
            P=self._precond,
            logger=logger)
        return du

    def _nonlinear_solve(self,
                         state: dict,
                         parameters: dict,
                         solver_kw: dict,
                         lin_solver_kw: dict,
                         preconditioner_kw: dict,
                         logger: None | BaseLogger = None) -> dict:
        """
        Iterate u_{k+1} = u_k + relax du_k with linearized steps (see
        ``_linearized_step``) until the residual of the free degrees of
        freedom is small and the Dirichlet values are reached. Each iteration
        re-evaluates the state dependent terms and assembles at the current
        iterate. The linearization starts with Picard and switches to Newton
        after "newton_after_iter" iterations or once the relative residual
        drops below "newton_after_tol" (both 0 by default, i. e. Newton
        only). If the last iteration was not a Newton iteration, the tangent
        is assembled at the solution for the adjoint.

        Parameters
        ----------
        state : dict
            fields.
        parameters : dict
            design variables / problem parameters. Must contain "props".
        solver_kw : dict
            solver settings. ``solver_kw["nonlinear"]`` may contain
            "max_iter" (25), "atol" (1e-10), "rtol" (1e-8) for the criterion
            ||R_f|| <= atol + rtol ||R_f,0||, "relax" (1.),
            "newton_after_iter" (0) and "newton_after_tol" (0.).
        lin_solver_kw : dict
            linear solver settings. Must contain "name".
        preconditioner_kw : dict
            preconditioner settings. Must contain "name".
        logger : None or BaseLogger
            logger.

        Returns
        -------
        system : dict
            system at the solution assembled with the tangent (see
            ``apply_constraints``).

        """
        logger = logger or EmptyLogger()
        kw = {"max_iter": 25, "atol": 1e-10, "rtol": 1e-8, "relax": 1.,
              "newton_after_iter": 0, "newton_after_tol": 0.,
              **solver_kw.get("nonlinear", {})}
        linearization = "newton" if kw["newton_after_iter"] <= 0 else "picard"
        res0 = None
        for k in np.arange(kw["max_iter"] + 1):
            evaluated = self.collect_terms(state=state,
                                           parameters=parameters,
                                           changed=frozenset({"state"}),
                                           linearization=linearization)
            system = self.assemble_system(evaluated=evaluated,
                                          lin_solver_kw=lin_solver_kw)
            system = self.apply_constraints(system=system,
                                            evaluated=evaluated,
                                            lin_solver_kw=lin_solver_kw)
            # convergence check
            res = np.linalg.norm(system["f_int"][self.free] - \
                                 system["f"][self.free])
            res0 = res if res0 is None else res0
            logger.debug(f"nonlinear iteration {k} ({linearization}): "
                         f"|R_f| = {res:.6e}")
            if res <= kw["atol"] + kw["rtol"] * res0 and \
               np.array_equal(system["u_d"], self.u[self.fixed]):
                break
            if k == kw["max_iter"]:
                logger.warning(f"nonlinear iteration did not converge after "
                               f"{k} iterations: |R_f| = {res:.6e}")
                break
            # switch to newton
            if linearization == "picard" and \
               (k + 1 >= kw["newton_after_iter"] or \
                res <= kw["newton_after_tol"] * res0):
                linearization = "newton"
            du = self._linearized_step(system=system,
                                       lin_solver_kw=lin_solver_kw,
                                       preconditioner_kw=preconditioner_kw,
                                       logger=logger)
            du[self.free] *= kw["relax"]
            self.u += du
        # tangent at the solution for the adjoint
        if linearization != "newton":
            evaluated = self.collect_terms(state=state,
                                           parameters=parameters,
                                           changed=frozenset({"state"}),
                                           linearization="newton")
            system = self.apply_constraints(
                         system=self.assemble_system(evaluated=evaluated,
                                                     lin_solver_kw=lin_solver_kw),
                         evaluated=evaluated,
                         lin_solver_kw=lin_solver_kw)
        return system

    # secondary problems (adjoint, sensitivities)

    def adjoint(self,
                rhs: Any = None,
                state: dict = {},
                parameters: dict = {},
                solver_kw: dict = {},
                lin_solver_kw: dict = {},
                preconditioner_kw: dict = {},
                logger: None | BaseLogger = None,
                ) -> dict:
        """
        Solve the adjoint problem K^T lambda = rhs with the matrix of the
        solution (for nonlinear problems the tangent at convergence) and the
        factorization of the forward solve. In assembly mode "lower" K is
        symmetric, in mode "full" it is transposed.

        Parameters
        ----------
        rhs : np.ndarray, shape (ndof,n_rhs)
            right hand side of the adjoint problem (global vector, see
            ``join``).
        state : dict
            fields.
        parameters : dict
            design variables / problem parameters.
        solver_kw : dict
            solver settings.
        lin_solver_kw : dict
            linear solver settings. Must contain "name".
        preconditioner_kw : dict
            preconditioner settings. Must contain "name".
        logger : None or BaseLogger
            logger.

        Returns
        -------
        adjoint : dict
            ``{"adj_<fieldname>": np.ndarray of shape (ndof_field,n_rhs)}``
            for each field.

        """
        logger = logger or EmptyLogger()
        adj = np.zeros_like(rhs)
        adj[self.free, :], _, _ = solve_lin(
            K=self._system["K"].T if self.assembly_mode == "full" \
              else self._system["K"],
            rhs=rhs[self.free, :],
            rhs0=None,
            solver=lin_solver_kw["name"],
            solver_kw={k: v for k, v in lin_solver_kw.items() if k != "name"},
            factorization=self._fact,
            preconditioner=preconditioner_kw["name"],
            preconditioner_kw={k: v for k, v in preconditioner_kw.items() \
                               if k != "name"},
            P=self._precond,
            logger=logger)
        return {f"adj_{name}": a for name, a in self.split(adj).items()}

    def sensitivity(self,
                    state: dict = {},
                    parameters: dict = {},
                    adjoint: Any = None,
                    solver_kw: dict = {},
                    logger: None | BaseLogger = None,
                    ) -> dict:
        """
        Sensitivities of L = obj + lambda^T R with R = f_int(u) - f with
        regard to the material properties and by the chain rule to xPhys.
        Each column (load case) of the fields is paired with the same column
        of the adjoint. Only element terms depend on material properties so
        far. For linear terms dR/dp = dK/dp u - df/dp, for nonlinear terms
        dR/dp = df_int/dp (evaluated at the converged state).

        Parameters
        ----------
        state : dict
            fields.
        parameters : dict
            design variables / problem parameters. Must contain "xPhys" and
            "props_dx".
        adjoint : np.ndarray, shape (ndof,n_rhs)
            adjoint variables (global vector, see ``join``).
        solver_kw : dict
            solver settings.
        logger : None or BaseLogger
            logger.

        Returns
        -------
        sensitivities : dict
            ``{"dL_dxPhys": np.ndarray of shape (nel,1),
            "dL_dprops": dict of np.ndarray of shape (nel,1)}``.

        """
        u = self.join(state)
        n_rhs = u.shape[1]
        u_el = u[self.edofMat]
        adj_el = adjoint[self.edofMat]
        #
        dL_dprops = {name: np.zeros((self.nel, 1)) \
                     for name in self.property_specs}
        for category, i, term in self._iter_terms(kinds=("element",)):
            rows = self._el_slices[term["row"]]
            for role, name in term["props"].items():
                if "state" in term["computed"]:
                    # derivative of the internal force, single load case
                    dfe = self._evaluated[(category, i)]["dvalues"][role]
                    dL_dprops[name][:, 0] += (adj_el[:, rows, 0] * dfe).sum(axis=1)
                    continue
                if term["scaling"]:
                    dcontr = self._ref[(category, i)]
                else:
                    dcontr = self._evaluated[(category, i)]["dvalues"][role]
                for j in np.arange(n_rhs):
                    if term["type"] == "matrix":
                        cols = self._el_slices[term["col"]]
                        Ku = (dcontr @ u_el[:, cols, j, None])[:, :, 0]
                        dL_dprops[name][:, 0] += (adj_el[:, rows, j] * Ku).sum(axis=1)
                    else:
                        k = min(j, dcontr.shape[2]-1)
                        dL_dprops[name][:, 0] -= (adj_el[:, rows, j] * dcontr[:, :, k]).sum(axis=1)
        # chain rule to xPhys
        dL_dxPhys = np.zeros((parameters["xPhys"].shape[0], 1), order="F")
        for name, dL in dL_dprops.items():
            dL_dxPhys += dL * parameters["props_dx"][name]
        return {"dL_dxPhys": dL_dxPhys,
                "dL_dprops": dL_dprops}
                
    # postprocessing and export

    def derived_quantities(self, system: dict) -> dict:
        """
        Pipeline stage 5: quantities derived from the solution. So far the
        reactions at the Dirichlet degrees of freedom (if
        ``calculate_reactions``)

            r_d = R_d(u) = f_int,d(u) - f_d .

        Parameters
        ----------
        system : dict
            system from ``solve_discrete_system``.

        Returns
        -------
        derived : dict
            ``{"<fieldname>_react": np.ndarray of shape (ndof_field,n_rhs)}``
            for each field (zero at the free degrees of freedom) or empty.

        """
        if not self.calculate_reactions:
            return {}
        reactions = np.zeros_like(self.u)
        reactions[self.fixed] = self.internal_force(self._evaluated)[self.fixed] - \
                                system["f"][self.fixed]
        return {f"{name}_react": r \
                for name, r in self.split(reactions).items()}

    @property
    def output_keys(self) -> tuple:
        """
        Keys of the dictionary returned by ``solve``.

        Returns
        -------
        output_keys : tuple of str
            field names and, if ``calculate_reactions``, the reactions
            ``"<fieldname>_react"``.

        """
        if self.calculate_reactions:
            return tuple(self.fieldnames) + \
                   tuple(f"{name}_react" for name in self.fieldnames)
        return tuple(self.fieldnames)
