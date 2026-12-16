from proteus import *
from proteus.default_n import *
try:
    from .ladr_3p_3d_p import *
except ImportError:
    from ladr_3p_3d_p import *

timeIntegration = NoIntegration

femSpaces = {0: C0_AffineLinearOnSimplexWithNodalBasis}
qOrder = opts.qOrder if opts.qOrder > 0 else 6
elementQuadrature = SimplexGaussQuadrature(nd, qOrder)
elementBoundaryQuadrature = SimplexGaussQuadrature(nd - 1, qOrder)

# structured tetrahedra on [-1,1]^3: nnx = 5, 9, 17 for refinement 0, 1, 2
nnx = opts.nCells + 1 if opts.nCells > 0 else 4 * 2 ** opts.refinement + 1
nny = nnx
nnz = nnx
genMesh = True
nLevels = 1
nLayersOfOverlapForParallel = 2  # the ghost-penalty and SCIFEM face terms need two layers

subgridError = ADR.SubgridError(coefficients, nd)
shockCapturing = ADR.ShockCapturing(coefficients, nd, shockCapturingFactor=0.0, lag=False)
numericalFluxType = ADR.NumericalFlux

multilevelNonlinearSolver = Newton
levelNonlinearSolver = Newton
fullNewtonFlag = True
tolFac = 0.0
nl_atol_res = 1.0e-10
maxNonlinearIts = 5  # linear problem: one Newton step with a direct solve

matrix = SparseMatrix
if opts.usePetsc:
    multilevelLinearSolver = KSP_petsc4py
    levelLinearSolver = KSP_petsc4py
else:
    multilevelLinearSolver = LU
    levelLinearSolver = LU
linearSmoother = None
linTolFac = 0.0
l_atol_res = 1.0e-12
conservativeFlux = None
