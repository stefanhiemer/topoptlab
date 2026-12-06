# SPDX-License-Identifier: GPL-3.0-or-later
from typing import Any
from collections.abc import Callable, Iterator

import numpy as np

from topoptlab.problem_solver import ProblemSolver
from topoptlab.fem_solvers.discretization import (element_size,
                                                  create_field_space,
                                                  create_dof_layout,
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

    Set up once:

    - discretization (``setup_discretization``): field space per field,
      DOF layout of all fields, assembly structure (see
      topoptlab.fem_solvers.discretization);
    - boundary conditions (``setup_bc``): static constraint structure
      (Dirichlet partition) plus boundary condition terms;
    - terms (``setup_terms``): reference element contributions of scaling
      terms, interpolation specs of the material properties.

    Pipeline per evaluation:

    1. ``collect_terms``: evaluate the terms of all categories (cached
       according to their "computed" key),
    2. ``assemble_system``: scatter into the global matrix and right hand
       side,
    3. ``apply_constraints``: split into free and Dirichlet blocks,
    4. ``solve_discrete_system``: solve (so far stationary and linear),
    5. ``derived_quantities``: e. g. reactions.

    ``assemble`` runs 1-3, ``solve`` runs 4-5 (the ProblemSolver
    interface). ``adjoint`` and ``sensitivity`` reuse the evaluated terms.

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
        fields solved for: ``{"name": str, "nnode_dof": int, "order": int}``.
        "order" is optional (default 1). So far only order 1 (bilinear
        quadrilateral / trilinear hexahedral elements). The first field is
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
        self.fields = [{"order": 1, **field} for field in fields]
        self.fieldnames = [field["name"] for field in self.fields]
        self.fieldname = self.fieldnames[0]
        self.mesh = mesh
        self.ndim = mesh["ndim"]
        self.assembly_mode = assembly_mode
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
        # calculate everything that can be setup in the beginning and does not change
        self.setup_discretization()
        self.setup_bc(bc=bc)
        self.setup_terms(interpol_kw=interpol_kw)
        self.log_operators(logger=logger)
        # 
        self._evaluated = {}
        self._terms = {}
        self._fact = None
        self._precond = None
        return

    def _iter_terms(self,
                    kinds: tuple[str, ...] = ("element", 
                                              "nodal",
                                              "dirichlet")
                    ) -> Iterator[tuple[str, int, dict]]:
        """
        Iterate over (category, index, term) of all terms of the given kinds.
        """
        for category, term_list in self.terms.items():
            for i, term in enumerate(term_list):
                if term["kind"] in kinds:
                    yield category, i, term
        return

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
            ``{"K": global matrix, "f": global rhs}`` from
            ``assemble_system``.
        evaluated : dict
            evaluated terms from ``collect_terms``.
        lin_solver_kw : dict
            linear solver settings. Must contain "name".

        Returns
        -------
        system : dict
            ``{"K": K_ff (linear solver format), "K_fd", "K_df", "K_dd"
            (scipy, "K_df"/"K_dd" None unless reactions are calculated),
            "f": rhs of all dofs, "u_d": Dirichlet values shape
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
                                 blocks=("ff", "fd", "df", "dd") \
                                        if self.calculate_reactions \
                                        else ("ff", "fd"),
                                 storage=self.assembly_mode)
        #
        return {"K": convert_matrix(K=blocks["ff"],
                                    solver=lin_solver_kw["name"]),
                "K_fd": blocks["fd"],
                "K_df": blocks.get("df"),
                "K_dd": blocks.get("dd"),
                "f": system["f"],
                "u_d": u[self.fixed]}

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

    def assemble_system(self,
                        evaluated: dict,
                        lin_solver_kw: dict) -> dict:
        """
        Pipeline stage 2: scatter the evaluated element and nodal terms into
        the global matrix and right hand side. Dirichlet terms are handled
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
            (ndof,n_rhs)}`` (global numbering, no constraints applied).

        """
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
                rows = self._eslices[term["row"]]
                if term["type"] == "matrix":
                    Kes[:, rows, self._eslices[term["col"]]] += values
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
                                   solver=lin_solver_kw["name"],
                                   nodal=nodal)
        return {"K": K,
                "f": f}

    def collect_terms(self,
                      state: dict = {},
                      parameters: dict = {},
                      changed: frozenset = ALL_CHANGES) -> dict:
        """
        Pipeline stage 1: evaluate all terms. A term is re-evaluated if it
        has not been evaluated yet or if its "computed" set intersects
        ``changed``; otherwise the cached evaluation is reused.

        Parameters
        ----------
        state : dict
            fields.
        parameters : dict
            design variables / problem parameters. Must contain "props".
        changed : frozenset
            what changed since the last evaluation, subset of {"design",
            "state", "load", "time"}. Default: everything.

        Returns
        -------
        evaluated : dict
            ``{(category, index): {"values": ..., "dvalues": None or
            {role: ...}}}``. Element terms: values of shape
            (nel,n_edof_row,n_edof_col) or (nel,n_edof_row,n_col), nodal and
            Dirichlet terms: their "values".

        """
        for category, i, term in self._iter_terms():
            key = (category, i)
            if key in self._evaluated and not term["computed"] & changed:
                continue
            if term["kind"] != "element":
                self._evaluated[key] = {"values": term["values"],
                                        "dvalues": None}
            elif term["scaling"]:
                # one property per scaling term
                name = list(term["props"].values())[0]
                self._evaluated[key] = {"values": parameters["props"][name][:, 0, None, None] \
                                                  * self._ref[key],
                                        "dvalues": None}
            else:
                values, dvalues = term["func"](ndim=self.ndim,
                                               l=self.l,
                                               props={role: parameters["props"][name] \
                                                      for role, name in term["props"].items()},
                                               **term["kw"])
                self._evaluated[key] = {"values": values,
                                        "dvalues": dvalues}
        return self._evaluated

    @property
    def default_interpol_kw(self) -> dict:
        """
        Interpolation keywords used by the driver as baseline before applying
        user overrides. Empty as the defaults are in ``property_specs``.
        """
        return {}

    def derived_quantities(self, system: dict) -> dict:
        """
        Pipeline stage 5: quantities derived from the solution. So far the
        reactions at the Dirichlet degrees of freedom (if
        ``calculate_reactions``).

        Parameters
        ----------
        system : dict
            system from ``assemble``.

        Returns
        -------
        derived : dict
            ``{"<fieldname>_react": np.ndarray of shape (ndof_field,n_rhs)}``
            for each field (zero at the free degrees of freedom) or empty.

        """
        if not self.calculate_reactions:
            return {}
        reactions = np.zeros_like(self.u)
        reactions[self.fixed] = system["K_df"] @ self.u[self.free] + \
                                system["K_dd"] @ self.u[self.fixed] - \
                                system["f"][self.fixed]
        return {f"{name}_react": r \
                for name, r in self.split(reactions).items()}

    def join(self, fields: dict) -> np.ndarray:
        """
        Join the fields of this solver to one global vector (see
        topoptlab.fem_solvers.discretization.join_fields).
        """
        return join_fields(layout=self.layout, fields=fields)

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
    def output_keys(self) -> tuple:
        if self.calculate_reactions:
            return tuple(self.fieldnames) + \
                   tuple(f"{name}_react" for name in self.fieldnames)
        return tuple(self.fieldnames)

    def sensitivity(self,
                    state: dict = {},
                    parameters: dict = {},
                    adjoint: Any = None,
                    solver_kw: dict = {},
                    logger: None | BaseLogger = None,
                    ) -> dict:
        """
        Sensitivities of L = obj + lambda^T R with R = K u - f with regard to
        the material properties and by the chain rule to xPhys. Each column
        (load case) of the fields is paired with the same column of the
        adjoint. Only element terms depend on material properties so far.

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
            rows = self._eslices[term["row"]]
            for role, name in term["props"].items():
                if term["scaling"]:
                    dcontr = self._ref[(category, i)]
                else:
                    dcontr = self._evaluated[(category, i)]["dvalues"][role]
                for j in np.arange(n_rhs):
                    if term["type"] == "matrix":
                        cols = self._eslices[term["col"]]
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

    def setup_bc(self, bc: Callable | dict) -> None:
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
            self.u[self._dslices[name]] = b["u"]
            self.f[self._dslices[name]] = b["f"]
        return

    def setup_discretization(self) -> None:
        """
        Create the discretization chunks for the mesh in ``self.mesh``:
        field space per field, DOF layout of all fields and assembly
        structure (see topoptlab.fem_solvers.discretization).

        Returns
        -------
        None

        """
        self.nelx = self.mesh["nelx"]
        self.nely = self.mesh["nely"]
        self.nelz = self.mesh["nelz"]
        self.nel = self.mesh["n_el"]
        self.l = element_size(self.mesh)
        self.spaces = {field["name"]: create_field_space(mesh=self.mesh,
                                                         nnode_dof=field["nnode_dof"],
                                                         order=field["order"]) \
                       for field in self.fields}
        self.layout = create_dof_layout(self.spaces)
        self.ndof = self.layout["ndof"]
        self.field_ndof = self.layout["field_ndof"]
        self.edofMat = self.layout["edofMat"]
        self._dslices = self.layout["dslices"]
        self._eslices = self.layout["eslices"]
        self.assembly = create_assembly_structure(edofMat=self.edofMat,
                                                  ndof=self.ndof,
                                                  mode=self.assembly_mode)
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
                     if term["scaling"]}
        self._KE0 = None
        for category, i, term in self._iter_terms(kinds=("element",)):
            if term["type"] == "matrix" and term["scaling"] and \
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
        self.solve_discrete_system(system=system,
                                   lin_solver_kw=lin_solver_kw,
                                   preconditioner_kw=preconditioner_kw,
                                   logger=logger)
        fields = self.split(self.u)
        fields.update(self.derived_quantities(system=system))
        return fields

    def solve_discrete_system(self,
                              system: dict,
                              lin_solver_kw: dict,
                              preconditioner_kw: dict,
                              logger: None | BaseLogger = None) -> None:
        """
        Pipeline stage 4: solve K_ff u_f = f_f - K_fd u_d for the free
        degrees of freedom, set u_d and cache the factorization for the
        adjoint. So far stationary and linear.

        Parameters
        ----------
        system : dict
            system from ``assemble``.
        lin_solver_kw : dict
            linear solver settings. Must contain "name".
        preconditioner_kw : dict
            preconditioner settings. Must contain "name".
        logger : None or BaseLogger
            logger.

        Returns
        -------
        None

        """
        logger = logger or EmptyLogger()
        self.u[self.fixed] = system["u_d"]
        self.u[self.free, :], self._fact, self._precond = solve_lin(
            K=system["K"],
            rhs=system["f"][self.free] - system["K_fd"] @ system["u_d"],
            rhs0=self.u[self.free, :],
            solver=lin_solver_kw["name"],
            solver_kw={k: v for k, v in lin_solver_kw.items() if k != "name"},
            factorization=self._fact,
            preconditioner=preconditioner_kw["name"],
            preconditioner_kw={k: v for k, v in preconditioner_kw.items() \
                               if k != "name"},
            P=self._precond,
            logger=logger)
        self._system = system
        return

    def split(self, u: np.ndarray) -> dict:
        """
        Split a global vector into the fields of this solver (see
        topoptlab.fem_solvers.discretization.split_fields).
        """
        return split_fields(layout=self.layout, u=u)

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
        Solve the adjoint problem K^T lambda = rhs with the factorization of
        the forward solve.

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
            K=self._system["K"],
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
