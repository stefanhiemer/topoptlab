# SPDX-License-Identifier: GPL-3.0-or-later
"""
Discretization chunks of the FEM solvers as dictionaries plus functions
(like the mesh dict of topoptlab.topology_opt.mesh.create_mesh):

- field space: element type, order and field-local element degree of
  freedom matrix of one field (``create_field_space``);
- DOF layout: global numbering of the degrees of freedom of all fields of a
  solver, blocked by field (``create_dof_layout``, ``join_fields``,
  ``split_fields``);
- assembly structure: matrix indices and storage mode of the system matrix
  (``create_assembly_structure``, ``assemble_global_matrix``).
"""
import numpy as np
from scipy.sparse import coo_array, csc_array

from topoptlab.fem import assemble_matrix, create_matrixinds
from topoptlab.elements.bilinear_quadrilateral import create_edofMat as create_edofMat2d
from topoptlab.elements.trilinear_hexahedron import create_edofMat as create_edofMat3d


def element_size(mesh: dict) -> np.ndarray:
    """
    Element side lengths of a uniform mesh.

    Parameters
    ----------
    mesh : dict
        mesh dict of type "uniform".

    Returns
    -------
    l : np.ndarray, shape (ndim)
        side lengths of the (identical) elements.
    """
    l = np.asarray(mesh["l"], dtype=float)
    if l.ndim == 0:
        l = np.full(mesh["ndim"], float(l))
    return l

def create_field_space(mesh: dict,
                       nnode_dof: int,
                       order: int = 1) -> dict:
    """
    Discretization of one field on the mesh.

    So far only the regular mesh type "uniform" with bilinear quadrilateral
    (2D) / trilinear hexahedral (3D) elements (order 1).

    Parameters
    ----------
    mesh : dict
        mesh dict (see topoptlab.topology_opt.mesh.create_mesh).
    nnode_dof : int
        number of degrees of freedom per node (e. g. 1 for temperature,
        ndim for displacements).
    order : int
        polynomial order of the shape functions.

    Returns
    -------
    space : dict
        "element_type" : str, "order" : int, "nnode_dof" : int,
        "ndof" : int (degrees of freedom of the field),
        "edofMat" : np.ndarray shape (nel,n_edof) (field-local numbering).
    """
    if not mesh["regular"]:
        raise NotImplementedError("Irregular mesh not yet supported.")
    if mesh["type"] != "uniform":
        raise NotImplementedError(f"Regular mesh type {mesh['type']!r} "
                                  "not yet supported.")
    if order != 1:
        raise NotImplementedError("Only order 1 implemented.")
    ndim = mesh["ndim"]
    if ndim == 2:
        create_edofMat = create_edofMat2d
    elif ndim == 3:
        create_edofMat = create_edofMat3d
    else:
        raise NotImplementedError("Only ndim 2 and 3 implemented.")
    nel_dir = [mesh["nelx"], mesh["nely"], mesh["nelz"]][:ndim]
    nnodes = int(np.prod(np.array(nel_dir) + 1))
    edofMat = create_edofMat(nelx=mesh["nelx"],
                             nely=mesh["nely"],
                             nelz=mesh["nelz"],
                             nnode_dof=nnode_dof)[0]
    return {"element_type": mesh["element_type"],
            "order": order,
            "nnode_dof": nnode_dof,
            "ndof": nnodes * nnode_dof,
            "edofMat": edofMat}

def create_dof_layout(spaces: dict) -> dict:
    """
    Global numbering of the degrees of freedom of several fields solved
    together. Degrees of freedom are ordered in blocks by field, i. e. the
    global vector is [u_0, u_1, ...], and likewise per element.

    Parameters
    ----------
    spaces : dict
        ``{fieldname: field space}`` (see ``create_field_space``), in the
        order of the blocks.

    Returns
    -------
    layout : dict
        "names" : list of str, field names in block order.
        "ndof" : int, total number of degrees of freedom.
        "field_ndof" : dict, degrees of freedom per field.
        "dslices" : dict, slice of each field in the global vector.
        "eslices" : dict, slice of each field in the element dofs.
        "edofMat" : np.ndarray shape (nel,n_edof), global element degree of
        freedom matrix.
    """
    edofMats = []
    field_ndof, dslices, eslices = {}, {}, {}
    offset, eoffset = 0, 0
    for name, space in spaces.items():
        n_edof = space["edofMat"].shape[1]
        field_ndof[name] = space["ndof"]
        dslices[name] = slice(offset, offset + space["ndof"])
        eslices[name] = slice(eoffset, eoffset + n_edof)
        edofMats.append(space["edofMat"] + offset)
        offset += space["ndof"]
        eoffset += n_edof
    return {"names": list(spaces),
            "ndof": offset,
            "field_ndof": field_ndof,
            "dslices": dslices,
            "eslices": eslices,
            "edofMat": np.hstack(edofMats)}

def join_fields(layout: dict, fields: dict) -> np.ndarray:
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
    n = [v.shape[1] for k, v in fields.items() if k in layout["dslices"]][0]
    u = np.zeros((layout["ndof"], n))
    for name, dslice in layout["dslices"].items():
        if name in fields:
            u[dslice] = fields[name]
    return u

def split_fields(layout: dict, u: np.ndarray) -> dict:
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
    return {name: u[dslice] for name, dslice in layout["dslices"].items()}

def create_assembly_structure(edofMat: np.ndarray,
                              ndof: int,
                              mode: str = "full") -> dict:
    """
    Matrix indices and storage mode of the system matrix.

    Parameters
    ----------
    edofMat : np.ndarray, shape (nel,n_edof)
        global element degree of freedom matrix.
    ndof : int
        number of degrees of freedom.
    mode : str
        "full" or "lower" (only the lower triangle of a symmetric matrix is
        stored).

    Returns
    -------
    structure : dict
        "mode" : str, "ndof" : int, "iK", "jK" : np.ndarray (matrix indices),
        "assm_indcs" : None or np.ndarray shape (n,2) (element entries of
        the lower triangle).
    """
    if mode not in ("full", "lower"):
        raise ValueError("Unknown assembly mode: ", mode)
    iK, jK = create_matrixinds(edofMat, mode=mode)
    if mode == "lower":
        n_edof = edofMat.shape[1]
        assm = np.column_stack(np.tril_indices(n_edof))
        assm_indcs = assm[np.lexsort((assm[:, 0], assm[:, 1]))]
    else:
        assm_indcs = None
    return {"mode": mode,
            "ndof": ndof,
            "iK": iK,
            "jK": jK,
            "assm_indcs": assm_indcs}

def assemble_global_matrix(structure: dict,
                           Kes: np.ndarray,
                           solver: str,
                           nodal: None | tuple = None) -> csc_array:
    """
    Assemble the global matrix from element matrices and nodal (diagonal)
    contributions.

    Parameters
    ----------
    structure : dict
        assembly structure (see ``create_assembly_structure``).
    Kes : np.ndarray, shape (nel,n_edof,n_edof)
        element matrices.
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
    nel, n_edof = Kes.shape[:2]
    if structure["mode"] == "full":
        sK = Kes.reshape(nel * n_edof**2)
    else:
        sK = Kes[:, structure["assm_indcs"][:, 0], structure["assm_indcs"][:, 1]]
        sK = sK.reshape(nel * structure["assm_indcs"].shape[0])
    K = assemble_matrix(sK=sK,
                        iK=structure["iK"],
                        jK=structure["jK"],
                        ndof=structure["ndof"],
                        solver=solver,
                        springs=None)
    if nodal is not None:
        dofs, values = nodal
        K = K + coo_array((values, (dofs, dofs)),
                          shape=K.shape).tocsc()
    return K
