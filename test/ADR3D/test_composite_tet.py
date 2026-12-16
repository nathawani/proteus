"""The composite weights of a tetrahedron cut by both level sets, as the ADR kernel tabulates them.

unfitted::compositeTet (proteus/Unfitted.h) is what CutGeometry calls for a tetrahedron cut by the solid level set
phi_s and the fluid interface phi_f; it fits one polynomial per region and per surface piece (cutpair::PairFit) and
evaluates them at the element's quadrature points. It is reached here through proteus.cutclip.composite_tet.

A = {phi_s > 0, phi_f < 0}, B = {phi_s > 0, phi_f > 0}; Gamma_s^A / Gamma_s^B the pieces of {phi_s = 0} bordering A / B;
Gamma_f^fluid the part of {phi_f = 0} with phi_s > 0.

The oracle is exact clipping (cutclip) and the kernel's own quadrature: with the reference rule (x_q, w_q) of degree
2k and any monomial q of degree <= k (k = the fit degree),

    sum_q w_q |det J| wA(x_q) q(x_q)  = int_{A_phys} q dx              (regions)
    sum_q w_q |det J| DsA(x_q) q(x_q) = int_{Gamma_s^A, phys} q dS      (surface pieces, physical area)

on an affine, non-reference tetrahedron. Also: the demotion rule (Gamma_f buried in the solid), and the partition
A + B = the fluid.
"""
import itertools

import numpy as np
import pytest

cutclip = pytest.importorskip("proteus.cutclip")
from proteus import Quadrature

REF = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
NO_PLANES = np.zeros((0, 4))


def plane(phi):
    """{phi > 0} of the P1 interpolant on the reference tetrahedron as a half-space a.x + b > 0."""
    return np.array([phi[1] - phi[0], phi[2] - phi[0], phi[3] - phi[0], phi[0]])


def rule(k):
    q = Quadrature.SimplexGaussQuadrature(3, 2 * k)
    return np.array(q.points, float), np.array(q.weights, float)


def monomial_values(x, k):
    idx = cutclip.monomials(k)
    return np.array([[xi[0] ** a * xi[1] ** b * xi[2] ** c for (a, b, c) in idx] for xi in x])


def physical_surface_moments(nodes, h, others, k):
    """int over the physical piece of {h = 0} kept by `others` of each monomial in the reference coordinates."""
    J = (nodes[1:] - nodes[0]).T
    total = np.zeros(len(cutclip.monomials(k)))
    for tri in cutclip.cut_surface(REF, h, others):
        tri = np.asarray(tri)
        a_ref = 0.5 * np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0]))
        if a_ref == 0.0:
            continue
        P = tri @ J.T
        a_phys = 0.5 * np.linalg.norm(np.cross(P[1] - P[0], P[2] - P[0]))
        total += (a_phys / a_ref) * np.asarray(cutclip.tri_moments(tri, NO_PLANES, k))
    return total


def random_case(rng):
    """A random affine tetrahedron and two level sets that both cut it and leave A and B nonempty."""
    while True:
        nodes = REF + 0.25 * rng.standard_normal((4, 3))
        if abs(np.linalg.det(nodes[1:] - nodes[0])) < 0.05:
            continue
        phi_s = rng.uniform(-1, 1, 4)
        phi_f = rng.uniform(-1, 1, 4)
        if min(phi_s) >= 0 or max(phi_s) < 0 or min(phi_f) >= 0 or max(phi_f) < 0:
            continue
        hs, hf = plane(phi_s), plane(phi_f)
        vA = cutclip.tet_moments(REF, np.array([hs, -hf]), 0)[0]
        vB = cutclip.tet_moments(REF, np.array([hs, hf]), 0)[0]
        if vA > 1e-3 and vB > 1e-3:
            return nodes, phi_s, phi_f


CASES = [random_case(np.random.default_rng(seed)) for seed in range(12)]


@pytest.mark.parametrize("k", [3, 4])
@pytest.mark.parametrize("case", range(len(CASES)))
def test_region_and_surface_weights_integrate_exactly(case, k):
    nodes, phi_s, phi_f = CASES[case]
    x, w = rule(k)
    out = cutclip.composite_tet(nodes, phi_s, phi_f, x, k)
    assert out["ok"] and out["demoted"] == 0
    detJ = abs(np.linalg.det(nodes[1:] - nodes[0]))
    M = monomial_values(x, k)                         # (nq, nmon)
    quad = lambda c: (w * detJ * np.asarray(c)) @ M   # sum_q w_q |J| c(x_q) q(x_q), per monomial
    hs, hf = plane(phi_s), plane(phi_f)
    exact = {
        "wA": detJ * np.asarray(cutclip.tet_moments(REF, np.array([hs, -hf]), k)),
        "wB": detJ * np.asarray(cutclip.tet_moments(REF, np.array([hs, hf]), k)),
        "DsA": physical_surface_moments(nodes, hs, np.array([-hf]), k),
        "DsB": physical_surface_moments(nodes, hs, np.array([hf]), k),
        "Df": physical_surface_moments(nodes, hf, np.array([hs]), k),
    }
    for name, ex in exact.items():
        np.testing.assert_allclose(quad(out[name]), ex, rtol=0, atol=1e-11 * max(1.0, np.abs(ex).max()), err_msg=name)


def test_regions_partition_the_fluid():
    nodes, phi_s, phi_f = CASES[0]
    x, w = rule(3)
    out = cutclip.composite_tet(nodes, phi_s, phi_f, x, 3)
    M = monomial_values(x, 3)
    fluid = np.asarray(cutclip.tet_moments(REF, np.array([plane(phi_s)]), 3))
    np.testing.assert_allclose((w * (out["wA"] + out["wB"])) @ M, fluid, atol=1e-13)


@pytest.mark.parametrize("perm", list(itertools.permutations(range(4)))[::5])
def test_volumes_and_areas_do_not_depend_on_the_vertex_numbering(perm):
    nodes, phi_s, phi_f = CASES[3]
    x, w = rule(3)
    detJ = abs(np.linalg.det(nodes[1:] - nodes[0]))
    p = list(perm)
    a = cutclip.composite_tet(nodes, phi_s, phi_f, x, 3)
    b = cutclip.composite_tet(nodes[p], phi_s[p], phi_f[p], x, 3)
    detJb = abs(np.linalg.det(nodes[p][1:] - nodes[p][0]))
    for name in ("wA", "wB", "DsA", "DsB", "Df"):
        assert np.isclose(w @ a[name] * detJ, w @ b[name] * detJb, rtol=1e-12, atol=1e-14), name


def test_interface_buried_in_the_solid_demotes_the_element():
    # phi_s < 0 at vertices 0, 1 (the solid), phi_f changes sign only between them: Gamma_f lies in the solid where it
    # crosses this element, so all the fluid is on the phi_f > 0 side (B) -> +1
    nodes = REF.copy()
    phi_s = np.array([-1.0, -1.0, 1.0, 1.0])
    phi_f = np.array([-0.2, 0.3, 2.0, 2.0])
    x, _ = rule(3)
    out = cutclip.composite_tet(nodes, phi_s, phi_f, x, 3)
    assert out["ok"] and out["demoted"] == 1
    out = cutclip.composite_tet(nodes, phi_s, -phi_f, x, 3)
    assert out["ok"] and out["demoted"] == -1


def test_the_fit_degree_must_be_one_the_kernel_uses():
    nodes, phi_s, phi_f = CASES[0]
    with pytest.raises(ValueError):
        cutclip.composite_tet(nodes, phi_s, phi_f, rule(3)[0], 2)
