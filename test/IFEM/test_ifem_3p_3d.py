#!/usr/bin/env python
"""
The hybrid CutFEM-IFEM method in 3D: tests of the three-phase driver test/ci/ladr_3p_3d_p.py (P1 tetrahedra).

The 3D counterpart of test_ifem_3p.py. A solid (embeddedBoundary, CutFEM with Nitsche or Robin) straddles the plane
fluid-fluid interface Gamma_f (immersedBoundary, IFEM with SCIFEM), so tetrahedra along the curve Gamma_s n Gamma_f are cut
by both level sets: the composite fits (unfitted::compositeTet), the face weights with both level sets
(unfitted::faceTwoCutWeights) and the triply-cut face correction only run here.

Pinned cases, the manuscript's tests on the 9^3-node structured mesh (refinement=1), paper settings:

    table1         test=2.0                                      trig solution, Dirichlet on the sphere
    table2         test=2.1, solution jump 0.2
    table3         test=2.1, flux jump 0.2
    table4         test=3.0                                      Robin on the sphere, h = 600 (A side), 15 (B side)
    exact          test=1.0                                      piecewise linear
    table1_legacy  test=2.0, paper=False                         no SCIFEM, solid-side correction on every face
    table1_plane   test=2.0, a half-space solid                  one straight triple line, exact geometry

and properties that do not depend on pinned numbers: exactness for a solution in the P1 IFE space (with and without
jumps), jump lifts that add no error, the optimal rates (L2 2, broken H1 1), that triply-cut cells are present, that
the Jacobian is the derivative of the residual, and two ranks against serial.

To regenerate the saved values after an intentional change, from the repository root:

    IFEM_SAVE_COMPARISON=1 pytest test/IFEM/test_ifem_3p_3d.py
"""
import os
import shutil
import subprocess
import sys
import warnings

import numpy as np
import pytest

from proteus import Comm, Context, NumericalSolution, Profiling, default_s, defaults

comm = Comm.get()
Profiling.logLevel = 2
Profiling.verbose = False

CI_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "ci")
COMPARISON_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "comparison_files")
PNAME, NNAME = "ladr_3p_3d_p", "ladr_3p_3d_n"

CASES = {
    "table1":        "test=2.0 refinement=1",
    "table2":        "test=2.1 test21solutionJump=0.2 test21fluxJump=0.0 refinement=1",
    "table3":        "test=2.1 test21solutionJump=0.0 test21fluxJump=0.2 refinement=1",
    "table4":        "test=3.0 refinement=1",
    "exact":         "test=1.0 refinement=1",
    "table1_legacy": "paper=False test=2.0 refinement=1",
    "table1_plane":  "test=2.0 solidShape='plane' refinement=1",
}

# as in test_ifem_3p.py: a change of the formulation moves these by percent
RTOL = 1.0e-8
ATOL = 1.0e-10

SAVE = os.environ.get("IFEM_SAVE_COMPARISON", "") not in ("", "0")

_cache = {}


def solve(opts, ctx):
    """Solve one case in this process (cached by its options); return the finest level model."""
    if ctx in _cache:
        return _cache[ctx]
    Context.contextOptionsString = ctx
    try:
        p = defaults.load_physics(PNAME, CI_DIR)
        sys.modules.pop(PNAME, None)  # the n module's "from ladr_3p_3d_p import *" must see these options
        n = defaults.load_numerics(NNAME, CI_DIR)
    finally:
        Context.contextOptionsString = None
    so = defaults.System_base()
    so.name = p.name
    so.pnList = [(PNAME, NNAME)]
    so.sList = [default_s]
    for attr in ("tnList", "systemStepControllerType", "systemStepExact", "archiveFlag"):
        if hasattr(n, attr):
            setattr(so, attr, getattr(n, attr))
    ns = NumericalSolution.NS_base(so, [p], [n], so.sList, opts)
    ns.calculateSolution("ifem3p3d_" + str(abs(hash(ctx))))
    lm = ns.modelList[0].levelModelList[-1]
    _cache[ctx] = (lm, p)
    return lm, p


def errors(lm):
    return np.array([float(lm.L2_error[0] ** 0.5), float(lm.Linfty_error[0]), float(lm.H1_error[0] ** 0.5)])


# --- pinned values ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(CASES))
def test_ifem_3p_3d(opts, name):
    """L2/Linfty errors match the saved reference."""
    lm, _ = solve(opts, CASES[name])
    actual = errors(lm)[:2]
    assert np.all(np.isfinite(actual)), "{0}: non-finite error {1}".format(name, actual)
    path = os.path.join(COMPARISON_DIR, "ifem3p3d_{0}_p1.csv".format(name))
    if SAVE:
        actual.tofile(path, sep=",")
        warnings.warn("IFEM_SAVE_COMPARISON: wrote {0} (L2={1:.10e} Linfty={2:.10e})".format(
            os.path.basename(path), actual[0], actual[1]))
    if not os.path.exists(path):
        raise AssertionError("no saved reference at {0}.\nRun from the repository root:\n"
                             "    IFEM_SAVE_COMPARISON=1 pytest test/IFEM/test_ifem_3p_3d.py".format(path))
    expected = np.fromfile(path, sep=",")
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL, err_msg=(
        "{0}: error moved, which means the 3D three-phase formulation changed.\n"
        "  expected L2={1:.10e} Linfty={2:.10e}\n  actual   L2={3:.10e} Linfty={4:.10e}").format(
        name, expected[0], expected[1], actual[0], actual[1]))


# --- properties ------------------------------------------------------------------------------------------------------

def triply_cut_elements(lm, p):
    """Elements whose vertex values of both level sets change sign (strictly), from the driver's own level sets."""
    x = lm.mesh.nodeArray
    phi_s = np.array([p.solid_sdf(xi, 0.0)[0] for xi in x])
    phi_f = np.array([p.immersed_sdf(xi, 0.0)[0] for xi in x])
    en = lm.mesh.elementNodesArray
    cut = lambda phi: (phi[en].min(axis=1) < 0.0) & (phi[en].max(axis=1) > 0.0)
    return int(np.count_nonzero(cut(phi_s) & cut(phi_f)))


@pytest.mark.parametrize("name", ["table1", "table1_plane"])
def test_the_mesh_has_triply_cut_tetrahedra(opts, name):
    lm, p = solve(opts, CASES[name])
    assert triply_cut_elements(lm, p) > 0


@pytest.mark.parametrize("ctx", [
    "test=1.0 refinement=1",
    "test=1.0 refinement=1 test1fluxJump=0.3 test1solutionJump=0.2",
    "test=1.0 refinement=0 solidShape='plane'",
    "test=1.0 refinement=0 solidShape='plane' test1fluxJump=0.3 test1solutionJump=0.2",
    # a sphere the mesh does not resolve: on the 5^3 mesh the P1 solid is two small bumps around the nodes inside it, and
    # the exact sphere's normal points against the cut's own on some of their faces (orienting by it lost exactness)
    "test=1.0 refinement=0",
    "test=1.0 refinement=0 mub=1000.0 test1fluxJump=0.3 test1solutionJump=0.2",
])
def test_p1_reproduces_a_solution_in_the_ife_space(opts, ctx):
    """u is linear on each side, continuous up to [u] and with flux jump [mu du/dn]: in the P1 IFE space (with the lifts),
    so the error is round-off on any mesh, whether or not it resolves the solid."""
    lm, _ = solve(opts, ctx)
    e = errors(lm)
    assert e[0] < 1e-12 and e[1] < 1e-12, e


_DEGENERATE = "test=1.0 refinement=0 solidShape='plane' test1fluxJump=0.3 test1solutionJump=0.2 "


@pytest.mark.parametrize("planes", [
    # Gamma_f through one mesh node (the origin) and the solid next to it: cells Gamma_f only touches, phi_f = (-,-,-,0),
    # are also Gamma_s-cut, and the ghost penalty must not compare their (plain) B branch with a neighbour's B field
    "solidPlane=(1.0,-0.5,0.3,0.1) interfacePlane=(-0.35,0.25,1.0,0.0)",
    # Gamma_f on the mesh faces x = 0 and the solid cutting the cells on both sides: no ghost penalty on a face lying on
    # Gamma_f, and the face's flux-jump load (no cell is cut by Gamma_f) comes from CutGeometry::faceDf
    "solidPlane=(1.0,-0.5,0.3,0.1) interfacePlane=(1.0,0.0,0.0,0.0)",
    "solidPlane=(0.3,1.0,-0.5,0.1) interfacePlane=(1.0,0.0,0.0,0.0)",
    # the same Gamma_f with the solid outside the domain: two-phase IFEM, the face's flux-jump load alone
    "solidPlane=(1.0,0.0,0.0,10.0) interfacePlane=(1.0,0.0,0.0,0.0)",
    # a split-cut configuration from the census of every configuration (S2-155: Gamma_f on a face of a Gamma_s-cut cell)
    "solidPlane=(1.1875,-2.625,1.9375,-1.0) interfacePlane=(0.0,0.0625,0.0,0.0)",
])
def test_p1_is_exact_when_the_level_sets_pass_through_mesh_nodes(opts, planes):
    """Planes through mesh nodes give cells with phi = 0 at a node, an edge or a whole face (split-cuts): test 1.0 must
    still be reproduced to round-off, with both jumps."""
    lm, _ = solve(opts, _DEGENERATE + planes)
    e = errors(lm)
    assert e[0] < 1e-12 and e[1] < 1e-12, e


@pytest.mark.parametrize("jump", ["table2", "table3"])
def test_the_jump_lifts_add_no_error(opts, jump):
    """A constant solution jump and a constant flux jump are carried exactly by the lifts: the error equals test 2.0's."""
    e0 = errors(solve(opts, CASES["table1"])[0])
    e1 = errors(solve(opts, CASES[jump])[0])
    np.testing.assert_allclose(e1, e0, rtol=1e-7)


@pytest.mark.parametrize("test", ["2.0", "3.0"])
def test_optimal_rates(opts, test):
    """L2 rate 2 and broken-H1 rate 1 (the finest pair of refinements 0, 1, 2, still slightly pre-asymptotic)."""
    e = np.array([errors(solve(opts, "test={0} refinement={1}".format(test, r))[0]) for r in range(3)])
    rates = np.log2(e[:-1] / e[1:])
    assert rates[-1, 0] > 1.8 and rates[-1, 2] > 0.9, rates


def test_the_jacobian_is_the_derivative_of_the_residual(opts):
    """The problem is linear, so r(u2) - r(u1) = J (u2 - u1) for any u1, u2: every term's Jacobian (bulk with the composite
    weights, Nitsche per side, ghost penalty, SCIFEM, the triply-cut face correction) matches its residual."""
    lm, _ = solve(opts, CASES["table1"])
    rng = np.random.default_rng(0)
    n = lm.u[0].dof.shape[0]
    u1 = lm.u[0].dof.copy()
    u2 = u1 + rng.standard_normal(n)
    r1, r2 = np.zeros(n), np.zeros(n)
    lm.getResidual(u1, r1)
    lm.getResidual(u2, r2)
    # the strong Dirichlet dofs are reset to their data by getResidual (their rows are u - g): take the difference of the
    # dofs the residual actually saw
    du = lm.u[0].dof - u1
    lm.getJacobian(lm.jacobian)
    rowptr, colind, nzval = lm.jacobian.getCSRrepresentation()
    Jdu = np.array([np.dot(nzval[rowptr[i]:rowptr[i + 1]], du[colind[rowptr[i]:rowptr[i + 1]]]) for i in range(n)])
    np.testing.assert_allclose(r2 - r1, Jdu, rtol=0, atol=1e-10 * np.abs(Jdu).max())


# --- two ranks -------------------------------------------------------------------------------------------------------

MPI_HELPER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ifem_3p_3d_mpi.py")


def _mpiexec():
    beside = os.path.join(os.path.dirname(sys.executable), "mpiexec")
    return beside if os.path.exists(beside) else shutil.which("mpiexec")


MPIEXEC = _mpiexec()


def _direct_solver():
    try:
        import petsc4py
        petsc4py.init()
        from petsc4py import PETSc
    except ImportError:
        return None
    for pkg in ("mumps", "superlu_dist"):
        if PETSc.Sys.hasExternalPackage(pkg):
            return pkg
    return None


DIRECT_SOLVER = _direct_solver()


@pytest.mark.skipif(MPIEXEC is None, reason="mpiexec not available")
@pytest.mark.skipif(DIRECT_SOLVER is None, reason="PETSc has no parallel direct solver")
@pytest.mark.parametrize("name", ["table1", "table3", "table4"])
def test_ifem_3p_3d_two_ranks_match_serial(name, tmp_path):
    """Two ranks give the serial pins (the face terms need two layers of overlap; the composite weights are per element)."""
    env = dict(os.environ, OMP_NUM_THREADS="1",
               PETSC_OPTIONS=("-mat_partitioning_type current -ksp_type preonly -pc_type lu "
                              "-pc_factor_mat_solver_type " + str(DIRECT_SOLVER)))
    env.setdefault("FI_PROVIDER", "tcp")
    env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
    env.setdefault("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")
    env["PYTHONPATH"] = os.pathsep.join([q for q in sys.path if q] + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    out = subprocess.run([MPIEXEC, "-n", "2", sys.executable, MPI_HELPER, CASES[name]],
                         capture_output=True, text=True, timeout=900, env=env, cwd=str(tmp_path))
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    line = [l for l in out.stdout.splitlines() if l.startswith("RESULT")][0]
    result = dict(item.split("=") for item in line.split()[1:])
    assert result["ranks"] == "2"
    expected = np.fromfile(os.path.join(COMPARISON_DIR, "ifem3p3d_{0}_p1.csv".format(name)), sep=",")
    np.testing.assert_allclose([float(result["L2"]), float(result["Linfty"])], expected, rtol=RTOL, atol=ATOL,
                               err_msg=name + " on 2 ranks")
