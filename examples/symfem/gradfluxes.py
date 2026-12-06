# SPDX-License-Identifier: GPL-3.0-or-later
from sympy import symbols
from symfem.symbols import x
from symfem.functions import MatrixFunction

from topoptlab.symbolic.matrix_utils import diag
from topoptlab.symbolic.code_conversion import convert_to_code
from topoptlab.symbolic.flux import gradfluxes

if __name__ == "__main__":

    # nodal fluxes due to uniform gradient for isotropic heat conduction
    for dim in range(1,4):
        k = diag( [symbols("k") for i in range(dim)] )
        print(str(dim)+"D")
        print(convert_to_code(gradfluxes(ndim = dim, K=k),
                              matrices=["k"],
                              vectors=["l","g","grad"]),"\n")

    # nodal fluxes due to uniform gradient for anisotropic heat conduction
    for dim in range(1,4):
        print(str(dim)+"D")
        print(convert_to_code(gradfluxes(ndim = dim),
                              matrices=["k"],
                              vectors=["l","g","grad"]),"\n")

    # nodal fluxes due to a gradient varying linearly in x (reference
    # coordinates) for isotropic heat conduction in 2D
    k = diag( [symbols("k") for i in range(2)] )
    g = MatrixFunction([[x[0]],[x[1]]])
    print("2D, g = x")
    print(convert_to_code(gradfluxes(ndim = 2, K=k, g=g),
                          matrices=["k"],
                          vectors=["l","g","grad"]),"\n")
