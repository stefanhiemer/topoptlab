# SPDX-License-Identifier: GPL-3.0-or-later
from abc import ABC, abstractmethod
from typing import Any

from topoptlab.log_utils import BaseLogger


class ProblemSolver(ABC):
    """
    Generic solver protocol for topology optimisation and multiphysics problems.

    Assembly and solution are separate steps so that solvers with an unchanged
    system (same operators, changed RHS only) can skip reassembly:

      system = solver.assemble(state, parameters, solver_kw, logger)        # once
      out1   = solver.solve(system, state1, parameters, solver_kw, logger)  # many times
      out2   = solver.solve(system, state2, parameters, solver_kw, logger)

    __call__ combines both steps for convenience.

    Only solve() is required.  All other methods (assemble, adjoint, sensitivity,
    residual, linearize, derivative) are optional and raise NotImplementedError
    by default so that discrete, graph, black-box, or non-differentiable solvers
    can be used without dummy implementations.

    Communication between solvers uses plain dicts:
      state      – field values produced and consumed by solvers
      parameters – design variables or fixed problem parameters
      solver_kw  – linear solver settings: name, tolerances, preconditioner, …

    Setup is split in two steps so that solvers can share their
    discretizations (e. g. identical edofMats) instead of building them
    several times:

      solvers = [SolverA(...), SolverB(...)]   # declare, no arrays
      shared  = communicate(solvers)           # compare the declarations
      for solver, s in zip(solvers, shared):
          solver.discretize(shared=s)          # build or take over

    A single solver only needs ``SolverA(...).discretize()``. Solvers that
    discretize declare per field a dict in ``self.discretizations`` (see
    compare_discretizations) and set ``self._discretized = False`` in their
    constructor, so that missing attributes before ``discretize`` are
    reported as such.
    """

    def __getattr__(self,
                    name: str) -> Any:
        """
        Only called if the normal attribute lookup failed. Points the user to
        a missing ``discretize`` call if the solver is not yet discretized.
        """
        if not name.startswith("__") and \
           not self.__dict__.get("_discretized", True):
            raise AttributeError(f"{type(self).__name__!r} object has no "
                                 f"attribute {name!r}: the solver is not "
                                 "yet discretized. Call discretize() first "
                                 "(e. g. solver = Solver(...).discretize()).")
        raise AttributeError(f"{type(self).__name__!r} object has no "
                             f"attribute {name!r}")

    def discretize(self,
                   shared: dict = {}) -> "ProblemSolver":
        """
        Build everything that depends on the discretization (indexing,
        boundary conditions, terms). Solvers without discretization have
        nothing to do.

        Parameters
        ----------
        shared : dict
            ``{fieldname: (provider, provider_fieldname)}`` for fields whose
            discretization is built by another (already discretized) solver
            or another field of this solver, see communicate.

        Returns
        -------
        self : ProblemSolver
            the solver itself, so ``Solver(...).discretize()`` returns it.
        """
        self._discretized = True
        return self

    def __call__(self,
                 state: dict = {},
                 parameters: dict = {},
                 solver_kw: dict = {},
                 logger: BaseLogger = None,
                 ) -> dict[str, Any]:
        """Assemble and solve in one step."""
        system = self.assemble(state, parameters, solver_kw, logger)
        return self.solve(system, state, parameters, solver_kw, logger)

    def adjoint(self,
                rhs: Any = None,
                state: dict = {},
                parameters: dict = {},
                solver_kw: dict = {},
                lin_solver_kw: dict = {},
                preconditioner_kw: dict = {},
                logger: BaseLogger = None,
                ) -> Any:
        """Solve the adjoint system for the given right-hand side."""
        raise NotImplementedError

    def assemble(self,
                 state: dict = {},
                 parameters: dict = {},
                 solver_kw: dict = {},
                 logger: BaseLogger = None,
                 ) -> dict:
        """Assemble discrete operators (matrices, RHS, constraints). Returns a system dict."""
        raise NotImplementedError

    def derivative(self,
                   wrt: str = "",
                   state: dict = {},
                   parameters: dict = {},
                   solver_kw: dict = {},
                   logger: BaseLogger = None,
                   ) -> Any:
        """Return the derivative of the output w.r.t. the named quantity."""
        raise NotImplementedError

    @property
    def implicit(self) -> bool:
        """True if the solver requires assembling and solving a linear system
        (implicit); False for explicit update rules that only evaluate the RHS."""
        return True

    @property
    def input_keys(self) -> tuple[str, ...]:
        """Keys this solver reads from state / parameters."""
        return ()

    def linearize(self,
                  state: dict = {},
                  parameters: dict = {},
                  solver_kw: dict = {},
                  logger: BaseLogger = None,
                  ) -> Any:
        """Return the linearization (Jacobian / tangent) of the problem at the current state."""
        raise NotImplementedError

    def material_properties(self,
                            logger: BaseLogger = None,
                            ) -> dict:
        """Define the material model and log its properties."""
        raise NotImplementedError

    @property
    def output_keys(self) -> tuple[str, ...]:
        """Keys this solver writes into the returned dict."""
        return ()

    def residual(self,
                 state: dict = {},
                 parameters: dict = {},
                 solver_kw: dict = {},
                 logger: BaseLogger = None,
                 ) -> Any:
        """Evaluate the residual R(state, parameters). Needed for nonlinear problems."""
        raise NotImplementedError

    def sensitivity(self,
                    state: dict = {},
                    parameters: dict = {},
                    adjoint: Any = None,
                    solver_kw: dict = {},
                    logger: BaseLogger = None,
                    ) -> Any:
        """Compute dL/d(parameters) given the adjoint field."""
        raise NotImplementedError

    @abstractmethod
    def solve(self,
              system: dict = {},
              state: dict = {},
              parameters: dict = {},
              solver_kw: dict = {},
              logger: BaseLogger = None,
              ) -> dict[str, Any]:
        """Solve the assembled system. Returns new fields to merge into state."""
        ...

    def transient(self,
                  state: dict = {},
                  parameters: dict = {},
                  solver_kw: dict = {},
                  logger: BaseLogger = None,
                  ) -> Any:
        """Advance the solution by one time step."""
        raise NotImplementedError


def compare_discretizations(a: dict,
                            b: dict) -> str:
    """
    Compare the declared discretizations of two fields (see
    ``ProblemSolver.discretizations``) to find redundant indexing. Common to
    all solvers, the key "discretization" decides how the rest is compared.
    For "fem":

        {"discretization": "fem",       # method (later fdm, fvm, spectral, ...)
         "mesh": dict,                  # mesh, compared by identity
         "domain": None,                # elements of the field, None = all
         "element": (family, order, continuity),
         "numbering": dict,             # options changing the numbering
                                        # (e. g. {"pbc": (True, False)}), only
                                        # non-default ones
         "ncomp": int}

    Everything the edofMat builder of a solver reads must be part of this
    dict, otherwise fields with different edofMats are considered equal.

    Parameters
    ----------
    a : dict
        discretization of the first field.
    b : dict
        discretization of the second field.

    Returns
    -------
    shared : str
        "identical" if the edofMats are identical, "nodes" if only the
        number of components differs (same scalar space, e. g. same node
        numbering), "none" otherwise.
    """
    if a["discretization"] != b["discretization"] or \
       a["mesh"] is not b["mesh"]:
        return "none"
    if a["discretization"] != "fem":
        raise NotImplementedError(f"discretization {a['discretization']!r} "
                                  "not yet supported.")
    if any(a[key] != b[key] for key in ("domain", "element", "numbering")):
        return "none"
    if a["ncomp"] != b["ncomp"]:
        return "nodes"
    return "identical"


def communicate(solvers: list[ProblemSolver]) -> list[dict]:
    """
    Compare the declared discretizations of all fields of the given solvers
    (before any of them is discretized) and decide who builds what: the
    first field with a given discretization builds it, every later field
    with an identical discretization (also in the same solver) takes it
    over. The solvers must then be discretized in the given order.

    Parameters
    ----------
    solvers : list of ProblemSolver
        declared, not yet discretized solvers. Solvers without
        ``discretizations`` are skipped.

    Returns
    -------
    shared : list of dict
        per solver ``{fieldname: (provider, provider_fieldname)}`` to be
        passed to ``discretize``.
    """
    providers = []
    shared = []
    for solver in solvers:
        solver_shared = {}
        for name, declaration in getattr(solver, "discretizations",
                                         {}).items():
            for provider, provider_name, provider_declaration in providers:
                if compare_discretizations(declaration,
                                           provider_declaration) \
                   == "identical":
                    solver_shared[name] = (provider, provider_name)
                    break
            else:
                providers.append((solver, name, declaration))
        shared.append(solver_shared)
    return shared
