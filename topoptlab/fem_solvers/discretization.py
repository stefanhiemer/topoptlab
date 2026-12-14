# SPDX-License-Identifier: GPL-3.0-or-later
"""
Discretization chunks of the FEM solvers as dictionaries plus functions
(like the mesh dict of topoptlab.topology_opt.mesh.create_mesh):

- indexing: field-local element degree of freedom matrices, created by
  each solver (``FEMSolver._create_edofMats``, generic helper
  topoptlab.fem.create_edofMat_from_nodes), and matrix indices per block;
- DOF layout: global numbering of the degrees of freedom of all fields of a
  solver, blocked by field (``create_dof_layout``, ``join_fields``,
  ``split_fields``);
- assembly structure: matrix indices of the blocks in global numbering and
  storage mode (``create_assembly_structure``, ``assemble_global_matrix``).
"""
import numpy as np
from scipy.sparse import coo_array, csc_array

from topoptlab.fem import assemble_matrix


def compare_discretizations(a: dict,
                            b: dict) -> str:
    """
    Compare the discretizations of two fields (see
    ``FEMSolver.discretizations``) to find redundant indexing:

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

def create_dof_layout(edofMats: dict) -> dict:
    """
    Global numbering of the degrees of freedom of several fields solved
    together. Degrees of freedom are ordered in blocks by field, i. e. the
    global vector is [u_0, u_1, ...], and likewise per element.

    Assumes that every degree of freedom of a field belongs to at least one
    element, so the number of degrees of freedom of a field is
    ``edofMat.max() + 1``.

    Parameters
    ----------
    edofMats : dict
        ``{fieldname: np.ndarray of shape (nel,n_edof_field)}`` with
        field-local numbering, in the order of the blocks.

    Returns
    -------
    layout : dict
        "names" : list of str, field names in block order.
        "ndof" : int, total number of degrees of freedom.
        "field_ndof" : dict, degrees of freedom per field.
        "globdofs_slices" : dict, slice of each field in the global vector.
        "el_slices" : dict, slice of each field in the element dofs.
        "edofMat" : np.ndarray shape (nel,n_edof), combined global element
        degree of freedom matrix [u_0 | u_1 | ...]. Still used by the element
        loops (terms, sensitivities) until they work per field block.
    """
    #
    combined = []
    field_ndof, globdofs_slices, el_slices = {}, {}, {}
    offset, eoffset = 0, 0
    #
    for fieldname, edofMat in edofMats.items():
        #
        ndof = int(edofMat.max()) + 1
        field_ndof[fieldname] = ndof
        # slice of field in global dof vector
        globdofs_slices[fieldname] = slice(offset, offset + ndof)
        # slice of field in element dofs
        el_slices[fieldname] = slice(eoffset, eoffset + edofMat.shape[1])
        #
        combined.append(edofMat + offset)
        #
        offset += ndof
        eoffset += edofMat.shape[1]
    #
    return {"names": list(edofMats),
            "ndof": offset,
            "field_ndof": field_ndof,
            "globdofs_slices": globdofs_slices,
            "el_slices": el_slices,
            "edofMat": np.hstack(combined)}

def join_fields(layout: dict,
                fields: dict) -> np.ndarray:
    """
    Join fields to one global vector.

    Parameters
    ----------
    layout : dict
        DOF layout (see ``create_dof_layout``).
    fields : dict
        ``{fieldname: np.ndarray of shape (ndof_field,n)}``. Missing fields
        of the layout are set to zero, other keys are ignored.

    Returns
    -------
    u : np.ndarray, shape (ndof,n)
        global vector.
    """
    n = [v.shape[1] for k, v in fields.items() if k in layout["globdofs_slices"]][0]
    u = np.zeros((layout["ndof"], n))
    for name, globdofs_slice in layout["globdofs_slices"].items():
        if name in fields:
            u[globdofs_slice] = fields[name]
    return u

def split_fields(layout: dict,
                 u: np.ndarray) -> dict:
    """
    Split a global vector into its fields.

    Parameters
    ----------
    layout : dict
        DOF layout (see ``create_dof_layout``).
    u : np.ndarray, shape (ndof,n)
        global vector.

    Returns
    -------
    fields : dict
        ``{fieldname: np.ndarray of shape (ndof_field,n)}``. Views of u.
    """
    return {name: u[globdofs_slice] for name, globdofs_slice in layout["globdofs_slices"].items()}

def create_assembly_structure(indices: dict,
                              layout: dict,
                              mode: str = "full") -> dict:
    """
    Matrix indices of the blocks of the system matrix in global numbering.

    Parameters
    ----------
    indices : dict
        ``{(rowfield, colfield): (iK, jK)}`` field-local matrix indices of
        each block (see ``FEMSolver.setup_discretization``). In mode "lower" the
        diagonal blocks contain only their lower triangle and only blocks
        below the diagonal may be given.
    layout : dict
        DOF layout (see ``create_dof_layout``).
    mode : str
        "full" or "lower" (only the lower triangle of a symmetric matrix is
        stored).

    Returns
    -------
    structure : dict
        "mode" : str, "ndof" : int, "blocks" : list of dict with "row",
        "col" (field names), "iK", "jK" (global matrix indices) and
        "assm_indcs" (None or np.ndarray shape (n,2), element entries of the
        lower triangle of a diagonal block in mode "lower").
    """
    if mode not in ("full", "lower"):
        raise ValueError("Unknown assembly mode: ", mode)
    blocks = []
    for (row, col), (iK, jK) in indices.items():
        if mode == "lower" and row == col:
            n_edof = layout["el_slices"][row].stop - layout["el_slices"][row].start
            assm = np.column_stack(np.tril_indices(n_edof))
            assm_indcs = assm[np.lexsort((assm[:, 0], assm[:, 1]))]
        else:
            assm_indcs = None
        blocks.append({"row": row,
                       "col": col,
                       "iK": iK + layout["globdofs_slices"][row].start,
                       "jK": jK + layout["globdofs_slices"][col].start,
                       "assm_indcs": assm_indcs})
    return {"mode": mode,
            "ndof": layout["ndof"],
            "blocks": blocks}

def assemble_global_matrix(structure: dict,
                           Kes: np.ndarray,
                           el_slices: dict,
                           solver: str,
                           nodal: None | tuple = None) -> csc_array:
    """
    Assemble the global matrix block by block from element matrices and add
    nodal (diagonal) contributions.

    Parameters
    ----------
    structure : dict
        assembly structure (see ``create_assembly_structure``).
    Kes : np.ndarray, shape (nel,n_edof,n_edof)
        element matrices (element dofs blocked by field).
    el_slices : dict
        slice of each field in the element dofs (see ``create_dof_layout``).
    solver : str
        name of the linear solver.
    nodal : None or tuple
        ``(dofs, values)`` added to the diagonal (dofs listed several times
        are summed).

    Returns
    -------
    K : scipy.sparse.csc_array, shape (ndof,ndof)
        global matrix (lower triangle for mode "lower").
    """
    K = None
    for block in structure["blocks"]:
        Kb = Kes[:, el_slices[block["row"]], el_slices[block["col"]]]
        if block["assm_indcs"] is not None:
            Kb = Kb[:, block["assm_indcs"][:, 0], block["assm_indcs"][:, 1]]
        Kb = assemble_matrix(sK=Kb.reshape(-1),
                             iK=block["iK"],
                             jK=block["jK"],
                             ndof=structure["ndof"],
                             solver=solver,
                             springs=None)
        K = Kb if K is None else K + Kb
    if nodal is not None:
        dofs, values = nodal
        K = K + coo_array((values, (dofs, dofs)),
                          shape=K.shape).tocsc()
    return K
