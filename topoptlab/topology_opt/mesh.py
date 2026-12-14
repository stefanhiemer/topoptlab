# SPDX-License-Identifier: GPL-3.0-or-later
from functools import partial
#
import numpy as np
#
from topoptlab.log_utils import BaseLogger, EmptyLogger
from topoptlab.utils import map_eltoimg,map_imgtoel,map_eltovoxel,map_voxeltoel
from topoptlab.geometry_parser import read_mesh, element_jacobian_det

def create_mesh(nelx: int,
                nely: None | int,
                nelz: None | int,
                l: float | list | np.ndarray = 1.,
                mesh_file: None | str = None,
                mesh_type: str = "uniform",
                logger: None | BaseLogger = None) -> dict:
    """
    Create mesh from file or a regular mesh.

    Parameters
    ----------
    nelx : int
        number of elements in x direction.
    nely : int
        number of elements in y direction.
    nelz : int or None
        number of elements in z direction. If None, simulation is 2d.
    l : float or list or np.ndarray
        side lengths of elements for regular mesh. For mesh from file, the
        length unit of the mesh (must be float).
    mesh_file : str or None
        file name or path to file containing the mesh readable by gmsh. If
        given, nelx, nely, nelz and mesh_type are ignored.
    mesh_type : str
        type of the regular mesh (see regular_mesh_types). So far only
        "uniform": grid of identical rectangles / cuboids (bilinear
        quadrilaterals / trilinear hexahedra) with side lengths l.

    Returns
    -------
    mesh_kw : dict
        mesh information. Contains "type" (mesh type, "unstructured" for
        meshes from file), "regular" (True if type is a regular mesh type),
        "element_type" and "ndim". For meshes from file, additionally
        "coords", "elnodes", "el_groups", "node_groups" (see
        geometry_parser.read_mesh).

    """
    #
    regular_mesh_types = ("uniform",)
    #
    logger = logger or EmptyLogger()
    #
    if mesh_file is None:
        #
        if mesh_type not in regular_mesh_types:
            raise NotImplementedError(f"Unknown regular mesh type: {mesh_type!r}.")
        if nely is None:
            ndim = 1
            raise NotImplementedError("1D currently not implemented.")
        elif nelz is None:
            ndim = 2
        else:
            ndim = 3
        mesh_kw = _create_uniform(nelx=nelx,
                                  nely=nely,
                                  nelz=nelz,
                                  ndim=ndim,
                                  l=l,
                                  logger=logger)
    else:
        #
        if not isinstance(l, float):
            raise ValueError("For irregular meshes, l is the length unit of the mesh. Must be float.")
        mesh_kw = _create_irregular(mesh_file=mesh_file,
                                    l=l,
                                    logger=logger)
    return mesh_kw

def _create_uniform(nelx: int,
                    nely: int,
                    nelz: None | int,
                    ndim: int,
                    l: float | list | np.ndarray,
                    logger: BaseLogger) -> dict:
    """
    Create a uniform mesh, i. e. a regular grid of identical rectangles /
    cuboids (bilinear quadrilaterals / trilinear hexahedra).

    Parameters
    ----------
    nelx : int
        number of elements in x direction.
    nely : int
        number of elements in y direction.
    nelz : int or None
        number of elements in z direction. None in 2D.
    ndim : int
        number of spatial dimensions.
    l : float or list or np.ndarray
        side lengths of elements. A scalar is used in every direction.
    logger : BaseLogger
        logger.

    Returns
    -------
    mesh_kw : dict
        mesh information (see create_mesh).

    """
    # check if log file exists and if True delete
    logger.info(f"number of spatial dimensions: {ndim}")
    logger.info("elements: "+" x ".join([f"{nelx}",f"{nely}",f"{nelz}"][:ndim]))
    # total number of elements
    n_el = int(np.prod([nelx, nely, nelz][:ndim]))
    #
    l = np.full(ndim, l, dtype=float) if np.ndim(l) == 0 \
        else np.asarray(l, dtype=float)
    # bundle all mesh-related information; irregular-mesh support will extend this
    if ndim == 2:
        _mapping = partial(map_eltoimg,
                           nelx=nelx,
                           nely=nely)
        _invmapping = partial(map_imgtoel,
                              nelx=nelx,
                              nely=nely)
    else:
        _mapping = partial(map_eltovoxel,
                           nelx=nelx,
                           nely=nely,
                           nelz=nelz)
        _invmapping = partial(map_voxeltoel,
                              nelx=nelx,
                              nely=nely,
                              nelz=nelz)
    return {"nelx": nelx,
            "nely": nely,
            "nelz": nelz,
            "ndim": ndim,
            "l": l,
            "n_el": n_el,
            "cellVolume": np.prod(l)*n_el,
            "mapping": _mapping,
            "invmapping": _invmapping,
            "type": "uniform",
            "element_type": {1: "interval",
                             2: "quadrilateral",
                             3: "hexahedron"}[ndim],
            "regular": True}

def _create_irregular(mesh_file: str,
                      l: float,
                      logger: BaseLogger) -> dict:
    """
    Read an irregular mesh from file.

    Parameters
    ----------
    mesh_file : str
        file name or path to file containing the mesh readable by gmsh.
    l : float
        length unit of the mesh. The coordinates are scaled by l.
    logger : BaseLogger
        logger.

    Returns
    -------
    mesh_kw : dict
        mesh information (see create_mesh and geometry_parser.read_mesh).

    """
    mesh_kw = read_mesh(mesh_file)
    # scale coordinates
    mesh_kw["coords"] = mesh_kw["coords"] * l
    #
    ndim = mesh_kw["coords"].shape[1]
    n_el = mesh_kw["elnodes"].shape[0]
    #
    logger.info(f"mesh file: {mesh_file}")
    logger.info(f"number of spatial dimensions: {ndim}")
    logger.info(f"elements: {n_el} {mesh_kw['element_type']}")
    # total volume of mesh
    detJ, w = element_jacobian_det(mesh_kw["coords"][mesh_kw["elnodes"]],
                                   mesh_kw["element_type"])
    mesh_kw.update({"ndim": ndim,
                    "l": l,
                    "n_el": n_el,
                    "n_nodes": mesh_kw["coords"].shape[0],
                    "cellVolume": (np.abs(detJ)*w).sum(),
                    "mapping": None,
                    "invmapping": None,
                    "type": "unstructured",
                    "regular": False})
    return mesh_kw
