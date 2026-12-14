from types import SimpleNamespace

from numpy.testing import assert_array_equal

import pytest

from topoptlab.elements.bilinear_quadrilateral import create_edofMat as create_edofMat2d
from topoptlab.elements.trilinear_hexahedron import create_edofMat as create_edofMat3d
from topoptlab.fem import create_edofMat_from_nodes
from topoptlab.fem_solvers.heat_equation import HeatEquation
from topoptlab.fem_solvers.linear_elasticity import LinearElasticity

GRIDS = {2: (create_edofMat2d, {"nelx": 4, "nely": 3, "nelz": None}),
         3: (create_edofMat3d, {"nelx": 3, "nely": 2, "nelz": 2})}

@pytest.mark.parametrize('ndim', [2, 3])
@pytest.mark.parametrize('nnode_dof', [1, 2, 3])
def test_edofMat_from_nodes(ndim, nnode_dof):
    """
    The generic edofMat from the node numbers equals the one of the
    create_edofMat routines of the regular grid.
    """
    create_edofMat, kw = GRIDS[ndim]
    nodes = create_edofMat(nnode_dof=1, **kw)[0]
    assert_array_equal(create_edofMat_from_nodes(nodes=nodes,
                                                 nnode_dof=nnode_dof),
                       create_edofMat(nnode_dof=nnode_dof, **kw)[0])

@pytest.mark.parametrize('solver, nnode_dof', [(HeatEquation, lambda ndim: 1),
                                               (LinearElasticity, lambda ndim: ndim)])
@pytest.mark.parametrize('ndim', [2, 3])
def test_create_edofMats_irregular(solver, nnode_dof, ndim):
    """
    The irregular branch of _create_edofMats (node numbers of the mesh)
    gives the edofMat of the regular branch for a regular grid given as
    node numbers.
    """
    create_edofMat, kw = GRIDS[ndim]
    nodes = create_edofMat(nnode_dof=1, **kw)[0]
    field = {"family": "lagrange", "order": 1, "continuity": "C0"}
    common = {"fields": [field], "fieldname": "u", "ndim": ndim,
              "pbc": (False,)*ndim}
    regular = SimpleNamespace(regular=True, **kw, **common)
    irregular = SimpleNamespace(regular=False, mesh={"elnodes": nodes},
                                **common)
    assert_array_equal(solver._create_edofMats(irregular)["u"],
                       solver._create_edofMats(regular)["u"])
    assert solver._create_edofMats(regular)["u"].shape[1] == \
           nodes.shape[1]*nnode_dof(ndim)
    with pytest.raises(NotImplementedError):
        solver._create_edofMats(SimpleNamespace(**{**vars(regular),
                                                   "fields": [{**field,
                                                               "order": 2}]}))

def test_create_edofMats_irregular_pbc():
    """
    Periodic boundary conditions by re-labelling only on regular meshes.
    """
    nodes = create_edofMat2d(nnode_dof=1, nelx=2, nely=2)[0]
    irregular = SimpleNamespace(regular=False, mesh={"elnodes": nodes},
                                fields=[{"family": "lagrange", "order": 1,
                                         "continuity": "C0"}],
                                fieldname="T", ndim=2, pbc=(True, False))
    with pytest.raises(NotImplementedError):
        HeatEquation._create_edofMats(irregular)
