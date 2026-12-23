from proteus import *
from proteus.default_p import *
from proteus.kernels import ADR
from proteus import Domain, AnalyticalSolutions
import numpy
import math

LevelModelType = ADR.LevelModel

"""
Three-phase (fluid/fluid/solid) steady diffusion in 3D: the hybrid CutFEM-IFEM method on tetrahedra.

The 3D counterpart of ladr_3p_2d_p.py. On the cube [-1,1]^3:

    -div(mu grad u) = f  in A u B,     mu = mua in A (phi_f < 0), mub in B (phi_f > 0),

    Gamma_f = {phi_f = 0}, the plane n_f.x = interfaceOffset (an immersed interface, IFEM): [u] and [mu du/dn] given;
    Gamma_s = {phi_s = 0}, a sphere centred on Gamma_f, or a plane (an embedded boundary, CutFEM): Dirichlet (Nitsche)
              or Robin;
    Dirichlet data on the six faces of the cube.

The solid straddles Gamma_f, so the tetrahedra along the curve Gamma_f n Gamma_s are cut by both level sets (the
"triply-cut" cells). The coordinates attached to Gamma_f are d = n_f.x - c (signed distance) and t1 = t_1.x, t2 = t_2.x
(t_1, t_2, n_f orthonormal), so the Laplacian keeps its form in (d, t1, t2).

Tests (as in 2D):
  1.0  piecewise linear, u^- = l(t) - d, u^+ = l(t) - d (mua - J_f)/mub + J_u with l(t) = 0.3 + 0.4 t1 - 0.2 t2: lies in
       the P1 IFE space, so P1 reproduces it (exactness; the jumps J_f, J_u are optional knobs);
  2.0  g = sin(pi d) cos(pi t1) cos(pi t2), u^- = g/mua, u^+ = g/mub: a rate check, f = 3 pi^2 g;
  2.1  2.0 plus a constant flux jump [mu du/dn] = test21fluxJump and/or solution jump [u] = test21solutionJump;
  3.0  2.0 with a Robin condition mu du/dm = -h (u - u_inf) on Gamma_s (m the fluid's outward normal), h = robin_h_water
       on the A side and robin_h_air on the B side; u_inf is back-solved from the exact solution.
"""

opts = Context.Options([
    ("test", 2.0, "1.0 piecewise-linear exactness, 2.0 trig rate check, 2.1 with flux/solution jumps, 3.0 Robin on Gamma_s"),
    ("pOrder", 1, "polynomial order (P1; P2 IFEM on tetrahedra is not implemented)"),
    ("qOrder", 0, "element quadrature order; 0: 6 for P1 (the 24-point rule)"),
    ("refinement", 1, "structured mesh nnx = 4*2**refinement + 1 nodes per direction"),
    ("nCells", 0, "if > 0, nnx = nCells + 1 (overrides refinement)"),
    ("paper", True, "use the manuscript's settings for the knobs left at None (see _knob_defaults)"),
    ("immersedSCIFEM_switch", None, "SCIFEM consistency terms on Gamma_f-cut faces [paper 1, else 0]"),
    ("immersedSCIFEM_penalty", None, "SCIFEM interior penalty [paper 10, else 0]: in 3D, 0 is not coercive at high contrast "
     "(mub/mua = 1000: J is indefinite near Gamma_f), so 3D does not take the 2D manuscript's 0 for P1"),
    ("embeddedPenalty", None, "Nitsche penalty on Gamma_s [10]"),
    ("embeddedGhostPenalty", None, "ghost penalty on the faces of Gamma_s-cut elements [paper 0.15, else 0.1]"),
    ("tcEdgeFluidSide", None, "triply-cut face correction from the fluid side [paper True]"),
    ("tcEdgeBoundaryOnly", None, "triply-cut face correction on exterior faces only [paper True]"),
    ("fluxLift", True, "flux-jump lift J_f psi in the trial function"),
    ("mua", 1.0, "diffusion in A (phi_f < 0)"),
    ("mub", 5.0, "diffusion in B (phi_f > 0)"),
    ("interfaceNormal", (-0.35, 0.25, 1.0), "normal of the plane Gamma_f (normalized; not aligned with the mesh)"),
    ("interfaceOffset", 1.0/3.0, "Gamma_f is n_f.x = interfaceOffset (non-dyadic, so it misses the mesh nodes)"),
    ("solidShape", "sphere", "the solid: 'sphere' (centred on Gamma_f) or 'plane' (a half-space: one straight triple line)"),
    ("solidRadius", 0.35, "radius of the sphere"),
    ("solidNormal", (1.0, -0.5, 0.3), "normal of the plane solid (normalized), pointing into the fluid"),
    ("solidOffset", 0.1, "the plane solid is n_s.x < solidOffset"),
    ("interfacePlane", None, "(a, b, c, d): Gamma_f is a.x + d = 0 with phi_f = (a.x + d)/|a|, in place of interfaceNormal "
     "and interfaceOffset. With dyadic a, d the mesh nodes get exact values (an exact zero stays zero): this places a cut "
     "configuration on chosen nodes"),
    ("solidPlane", None, "(a, b, c, d): the plane solid is a.x + d < 0, phi_s = (a.x + d)/|a| (as interfacePlane)"),
    ("test1fluxJump", 0.0, "test 1.0: constant flux jump"),
    ("test1solutionJump", 0.0, "test 1.0: constant solution jump"),
    ("test21fluxJump", 0.2, "test 2.1: constant flux jump [mu du/dn]"),
    ("test21solutionJump", 0.0, "test 2.1: constant solution jump [u]"),
    ("robin_h_water", 600.0, "test 3.0: Robin coefficient on the A side of Gamma_s"),
    ("robin_h_air", 15.0, "test 3.0: Robin coefficient on the B side of Gamma_s"),
    ("usePetsc", False, "PETSc linear solver (needed in parallel)"),
    ("name", "ladr_3p_3d", "name of the run"),
])

name = opts.name
nd = 3
if opts.pOrder != 1:
    raise ValueError("ladr_3p_3d: only P1 (the two-sided P2 basis on tetrahedra is not implemented)")

_p = opts.pOrder
_knob_defaults = {
    "immersedSCIFEM_switch":  (0.0,   1.0),
    "immersedSCIFEM_penalty": (0.0,   10.0),   # the 2D manuscript uses 0; see the option
    "embeddedPenalty":        (10.0,  10.0),
    "embeddedGhostPenalty":   (0.1,   0.15),
    "tcEdgeFluidSide":        (False, True),
    "tcEdgeBoundaryOnly":     (False, True),
}
knobs = {k: (getattr(opts, k) if getattr(opts, k) is not None else v[1 if opts.paper else 0])
         for k, v in _knob_defaults.items()}

L = (2.0, 2.0, 2.0)
x0 = (-1.0, -1.0, -1.0)
domain = Domain.RectangularDomain(L=L, x=x0, name="adr3p3d", units="m")
from proteus import MeshTools
MeshTools.getMeshOptions(domain).nLayersOfOverlapForParallel = 2  # ghost penalty and SCIFEM face terms

# --- Gamma_f and its frame (d, t1, t2) ------------------------------------------------------------------------------
n_f = numpy.array(opts.interfaceNormal if opts.interfacePlane is None else opts.interfacePlane[:3], float)
n_f /= numpy.linalg.norm(n_f)
_e = numpy.array([1.0, 0.0, 0.0]) if abs(n_f[0]) < 0.9 else numpy.array([0.0, 1.0, 0.0])
t_1 = numpy.cross(n_f, _e)
t_1 /= numpy.linalg.norm(t_1)
t_2 = numpy.cross(n_f, t_1)
c_f = opts.interfaceOffset


def _exact_plane(plane):
    """x -> (a.x + d)/|a|: the dot product is exact for dyadic data, and the division keeps every sign and zero."""
    a, d = numpy.array(plane[:3], float), float(plane[3])
    na = float(numpy.linalg.norm(a))
    return lambda x: (float(a[0] * x[0] + a[1] * x[1] + a[2] * x[2]) + d) / na


if opts.interfacePlane is None:
    def interface_d(x):
        return float(numpy.dot(n_f, x[:3])) - c_f
else:
    interface_d = _exact_plane(opts.interfacePlane)
    c_f = -float(opts.interfacePlane[3]) / float(numpy.linalg.norm(opts.interfacePlane[:3]))


def interface_t(x):
    return float(numpy.dot(t_1, x[:3])), float(numpy.dot(t_2, x[:3]))


mua, mub = opts.mua, opts.mub


class PiecewiseLinear3D(AnalyticalSolutions.SteadyState):
    """u^- = l(t) - d, u^+ = l(t) - d (mua - J_f)/mub + J_u, l = 0.3 + 0.4 t1 - 0.2 t2: continuous on Gamma_f up to J_u,
    flux jump mub du+/dd - mua du-/dd = J_f, f = 0. In the P1 IFE space (with the jump lifts), so P1 is exact."""
    def __init__(self, fluxJump=0.0, solutionJump=0.0):
        self.fj, self.sj = fluxJump, solutionJump
        super().__init__()

    def l(self, x):
        t1, t2 = interface_t(x)
        return 0.3 + 0.4 * t1 - 0.2 * t2

    def uOfX_inner(self, x):
        return self.l(x) - interface_d(x)

    def uOfX_outer(self, x):
        return self.l(x) - interface_d(x) * (mua - self.fj) / mub + self.sj

    def duOfX_inner(self, x):
        return 0.4 * t_1 - 0.2 * t_2 - n_f

    def duOfX_outer(self, x):
        return 0.4 * t_1 - 0.2 * t_2 - n_f * (mua - self.fj) / mub

    def uOfX(self, x):
        return self.uOfX_inner(x) if interface_d(x) <= 0.0 else self.uOfX_outer(x)

    def duOfX(self, x):
        return self.duOfX_inner(x) if interface_d(x) <= 0.0 else self.duOfX_outer(x)

    def f(self, x):
        return 0.0

    def solutionJump(self, x):
        return self.sj

    def fluxJump(self, x):
        return self.fj


class Trig3D(AnalyticalSolutions.SteadyState):
    """g = sin(pi d) cos(pi t1) cos(pi t2), u^- = g/mua, u^+ = (g + J_f d)/mub + J_u. g = 0 on Gamma_f, mu grad u = grad g
    (+ J_f n_f on the B side), so [u] = J_u and [mu du/dn] = J_f exactly; -div(mu grad u) = -lap g = 3 pi^2 g."""
    def __init__(self, fluxJump=0.0, solutionJump=0.0):
        self.fj, self.sj = fluxJump, solutionJump
        super().__init__()

    def g(self, x):
        t1, t2 = interface_t(x)
        return math.sin(math.pi * interface_d(x)) * math.cos(math.pi * t1) * math.cos(math.pi * t2)

    def grad_g(self, x):
        d = interface_d(x)
        t1, t2 = interface_t(x)
        sd, cd = math.sin(math.pi * d), math.cos(math.pi * d)
        s1, c1 = math.sin(math.pi * t1), math.cos(math.pi * t1)
        s2, c2 = math.sin(math.pi * t2), math.cos(math.pi * t2)
        return math.pi * (cd * c1 * c2 * n_f - sd * s1 * c2 * t_1 - sd * c1 * s2 * t_2)

    def uOfX_inner(self, x):
        return self.g(x) / mua

    def uOfX_outer(self, x):
        return (self.g(x) + self.fj * interface_d(x)) / mub + self.sj

    def duOfX_inner(self, x):
        return self.grad_g(x) / mua

    def duOfX_outer(self, x):
        return (self.grad_g(x) + self.fj * n_f) / mub

    def uOfX(self, x):
        return self.uOfX_inner(x) if interface_d(x) <= 0.0 else self.uOfX_outer(x)

    def duOfX(self, x):
        return self.duOfX_inner(x) if interface_d(x) <= 0.0 else self.duOfX_outer(x)

    def f(self, x):
        return 3.0 * math.pi ** 2 * self.g(x)

    def solutionJump(self, x):
        return self.sj

    def fluxJump(self, x):
        return self.fj


if opts.test == 1.0:
    ans = PiecewiseLinear3D(opts.test1fluxJump, opts.test1solutionJump)
elif opts.test in (2.0, 3.0):
    ans = Trig3D()
elif opts.test == 2.1:
    ans = Trig3D(opts.test21fluxJump, opts.test21solutionJump)
else:
    raise ValueError("unknown test %s" % opts.test)
analyticalSolution = {0: ans}
initialConditions = None


def a(x):
    mu = mua if interface_d(x) <= 0.0 else mub
    return mu * numpy.eye(3)


def f(x):
    return ans.f(x)


aOfX = {0: a}
fOfX = {0: f}

# --- the solid -----------------------------------------------------------------------------------------------------
solidCenter = c_f * n_f   # on Gamma_f, so the sphere straddles it
n_s = numpy.array(opts.solidNormal if opts.solidPlane is None else opts.solidPlane[:3], float)
n_s /= numpy.linalg.norm(n_s)
_solid_plane = None if opts.solidPlane is None else _exact_plane(opts.solidPlane)


def solid_sdf_sphere(x, t):
    """phi_s = |x - centre| - R: negative in the solid, positive in the fluid; the normal points into the fluid."""
    r = numpy.asarray(x[:3]) - solidCenter
    rn = numpy.linalg.norm(r)
    n = tuple(r / rn) if rn > 1.0e-16 else (1.0, 0.0, 0.0)
    return float(rn - opts.solidRadius), n


def solid_sdf_plane(x, t):
    """phi_s = n_s.x - solidOffset: the solid is the half-space n_s.x < solidOffset. Both cuts are planes, so the triply-cut
    cells line up along one straight line and the geometry is exact: what remains is scheme error."""
    if _solid_plane is not None:
        return _solid_plane(x), tuple(n_s)
    return float(numpy.dot(n_s, x[:3])) - opts.solidOffset, tuple(n_s)


solid_sdf = {"sphere": solid_sdf_sphere, "plane": solid_sdf_plane}[opts.solidShape]


def immersed_sdf(x, t):
    return interface_d(x), tuple(n_f)


# --- data on the interfaces ----------------------------------------------------------------------------------------
def embeddedBoundary_u(x, t):
    return ans.uOfX(x)


def embeddedBoundary_u_inner(x, t):
    return ans.uOfX_inner(x)   # the A branch continued over the whole element


def embeddedBoundary_u_outer(x, t):
    return ans.uOfX_outer(x)


def _fluid_outward_normal(x):
    """On Gamma_s: out of the fluid, into the solid (minus the level set's normal)."""
    return -numpy.asarray(solid_sdf(x, 0.0)[1])


def embeddedBoundary_robin_uInf_inner(x, t):
    """u_inf with mua du/dm = -h (u - u_inf) exact for the A branch: u_inf = u + mua du/dm / h."""
    return ans.uOfX_inner(x) + mua * float(numpy.dot(ans.duOfX_inner(x), _fluid_outward_normal(x))) / opts.robin_h_water


def embeddedBoundary_robin_uInf_outer(x, t):
    return ans.uOfX_outer(x) + mub * float(numpy.dot(ans.duOfX_outer(x), _fluid_outward_normal(x))) / opts.robin_h_air


_jumps = opts.test in (1.0, 2.1)
coefficients = ADR.Coefficients(aOfX=aOfX, fOfX=fOfX, velocity=numpy.zeros(3), nc=1, nd=nd,
                                forceStrongDirichlet=True,
                                mua=mua, mub=mub, jf=0.0,
                                embeddedBoundary=True,
                                embeddedBoundary_penalty=knobs['embeddedPenalty'],
                                embeddedBoundary_ghost_penalty=knobs['embeddedGhostPenalty'],
                                embeddedBoundary_sdf=solid_sdf,
                                embeddedBoundary_u=embeddedBoundary_u,
                                embeddedBoundary_u_inner=embeddedBoundary_u_inner,
                                embeddedBoundary_u_outer=embeddedBoundary_u_outer,
                                embeddedBoundary_robin=(opts.test == 3.0),
                                embeddedBoundary_robin_h_inner=opts.robin_h_water,
                                embeddedBoundary_robin_h_outer=opts.robin_h_air,
                                embeddedBoundary_robin_uInfinity_inner=embeddedBoundary_robin_uInf_inner,
                                embeddedBoundary_robin_uInfinity_outer=embeddedBoundary_robin_uInf_outer,
                                immersedBoundary=True,
                                immersedBoundary_sdf=immersed_sdf,
                                immersedBoundary_u=lambda x, t: ans.uOfX(x),
                                immersedBoundary_solutionJump=(lambda x, t: ans.solutionJump(x)) if _jumps else None,
                                immersedBoundary_fluxJump=(lambda x, t: ans.fluxJump(x)) if _jumps else None,
                                immersedBoundary_fluxJumpLift=opts.fluxLift,
                                immersedBoundary_penalty=0.0,
                                immersedSCIFEM_switch=knobs['immersedSCIFEM_switch'],
                                immersedSCIFEM_penalty=knobs['immersedSCIFEM_penalty'],
                                triplyCut_edgeFluidSide=knobs['tcEdgeFluidSide'],
                                triplyCut_edgeBoundaryOnly=knobs['tcEdgeBoundaryOnly'],
                                analyticalSolution=analyticalSolution)


def getDBC(x, flag):
    if flag in [domain.boundaryTags[k] for k in ('left', 'right', 'front', 'back', 'bottom', 'top')]:
        return lambda x, t: ans.uOfX(x)


dirichletConditions = {0: getDBC}
fluxBoundaryConditions = {0: 'noFlow'}


def getFlux(x, flag):
    return lambda x, t: 0.0


advectiveFluxBoundaryConditions = {0: getFlux}
diffusiveFluxBoundaryConditions = {0: {0: getFlux}}
