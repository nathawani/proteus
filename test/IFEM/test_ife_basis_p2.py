"""The two-sided P2 IFE basis (proteus/Unfitted.h, IFEBasis::calculate_coefficients_p2), against its definition.

The kernel builds the basis in closed form, the same code for triangles (6 nodes) and tetrahedra (10): branch b minus branch a is phi * l with l linear, and one small linear system
per element gives l. These tests know nothing of that. They solve the defining conditions of each basis function as one
dense least-squares system in the monomial coefficients of the two quadratic branches, in physical coordinates:

    nodal:      v^a(x_k) = U_k at nodes with phi(x_k) < 0,  v^b(x_k) = U_k at the others
    continuity: v^b = v^a on the plane phi = 0
    flux:       mb grad(v^b).n - ma grad(v^a).n = jf on the plane      (n = grad(phi)/|grad(phi)|)
    curvature:  mb d2(v^b)/dn2 - ma d2(v^a)/dn2 = 0

phi is the P1 level set of the vertex values (the cut is planar, as in the kernel). Each basis function is U = e_j, jf = 0;
the unit flux-jump lift is U = 0, jf = 1. The kernel is read through cutclip.ifem_basis_<d>d, which runs the real
IFEFunctions object (moment fit plus basis) as ADR does. Also checked:
  * the old 2D solve (the 12x12 system the kernel used before, ported here) on the reference triangle;
  * relabelling the vertices gives the same functions;
  * a cell the interface only touches gets the ordinary P2 basis and no lift;
  * on an obtuse triangle at the contrast where the conditions are singular, the kernel stops with a message.
"""
import itertools

import numpy as np
import pytest

from proteus import cutclip

EDGES = {2: [(0, 1), (1, 2), (0, 2)], 3: [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3), (0, 3)]}  # proteus' P2 order


def binding(d):
    return cutclip.ifem_basis_2d if d == 2 else cutclip.ifem_basis_3d


def p2_nodes(X):
    d = X.shape[1]
    return np.vstack([X] + [0.5 * (X[a] + X[b]) for a, b in EDGES[d]])


def monomials(x):
    d = len(x)
    return np.array([1.0] + list(x) + [x[i] * x[j] for i in range(d) for j in range(i, d)])


def monomial_gradients(x):
    d = len(x)
    G = np.zeros((1 + d + d * (d + 1) // 2, d))
    c = 1 + d
    for I in range(d):
        G[1 + I, I] = 1.0
    for i in range(d):
        for j in range(i, d):
            G[c, i] += x[j]
            G[c, j] += x[i]
            c += 1
    return G


def monomial_hessians(d):
    H = np.zeros((1 + d + d * (d + 1) // 2, d, d))
    c = 1 + d
    for i in range(d):
        for j in range(i, d):
            H[c, i, j] += 1.0
            H[c, j, i] += 1.0
            c += 1
    return H


def plane(X, phi):
    """gradient of the P1 level set, and a point on its zero plane"""
    d = X.shape[1]
    G = np.linalg.solve(np.vstack([X.T, np.ones(d + 1)]), np.eye(d + 1))[:, :d]
    g = phi @ G
    x0 = X[0] - (phi[0] / (g @ g)) * g
    return g, x0


def plane_points(X, phi, count, rng):
    """points of the plane phi = 0 around the element (the conditions are polynomial identities: any points do)"""
    d = X.shape[1]
    g, x0 = plane(X, phi)
    T = np.linalg.svd(g[None, :])[2][1:]  # tangent basis
    h = np.max(np.linalg.norm(X - X.mean(0), axis=1))
    return np.array([x0 + h * (rng.uniform(-1, 1, d - 1) @ T) for _ in range(count)])


def oracle(X, phi, ma, mb, U, jf, rng):
    """the branches (va, vb) of the IFE function with nodal values U and flux jump jf, as functions of x"""
    d = X.shape[1]
    m = 1 + d + d * (d + 1) // 2
    g, _ = plane(X, phi)
    n = g / np.linalg.norm(g)
    P = p2_nodes(X)
    phiN = np.concatenate([phi, [0.5 * (phi[a] + phi[b]) for a, b in EDGES[d]]])
    rows, rhs = [], []
    for k, x in enumerate(P):
        r = np.zeros(2 * m)
        if phiN[k] < 0.0:
            r[:m] = monomials(x)
        else:
            r[m:] = monomials(x)
        rows.append(r)
        rhs.append(U[k])
    for x in plane_points(X, phi, 3 * m, rng):
        rows.append(np.concatenate([-monomials(x), monomials(x)]))
        rhs.append(0.0)
    for x in plane_points(X, phi, 3 * d, rng):
        gn = monomial_gradients(x) @ n
        rows.append(np.concatenate([-ma * gn, mb * gn]))
        rhs.append(jf)
    hn = monomial_hessians(d) @ n @ n
    rows.append(np.concatenate([-ma * hn, mb * hn]))
    rhs.append(0.0)
    A = np.array(rows)
    c, _, rank, _ = np.linalg.lstsq(A, np.array(rhs), rcond=None)
    assert rank == 2 * m
    ca, cb = c[:m], c[m:]
    return (lambda x: (monomials(x) @ ca, monomials(x) @ cb, monomial_gradients(x).T @ ca, monomial_gradients(x).T @ cb))


def kernel(X, phi, ma, mb, xi):
    """the kernel's basis at reference points xi (m, d): va, vb (m, N), gradients (m, N, d), lift (m, 2, 1 + d)"""
    d = X.shape[1]
    nodes = np.zeros((len(EDGES[d]) + d + 1, 3))
    nodes[:, :d] = p2_nodes(X)
    phiN = np.concatenate([phi, [0.5 * (phi[a] + phi[b]) for a, b in EDGES[d]]])
    pts = np.zeros((len(xi), 3))
    pts[:, :d] = xi
    out = binding(d)(nodes, phiN, pts, ma, mb)
    assert out["icase"] == 0
    return out["va"], out["vb"], out["va_grad"][..., :d], out["vb_grad"][..., :d], out["psi"][..., :1 + d]


REGULAR = {2: np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 0.866]]),
           3: np.array([[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]])}


def nonobtuse(X):
    """no obtuse angle (2D) or dihedral angle (3D) between faces: g_i.g_j <= 0 for the barycentric gradients. On such a
    simplex the basis always exists."""
    d = X.shape[1]
    G = np.linalg.solve(np.vstack([X.T, np.ones(d + 1)]), np.eye(d + 1))[:, :d]
    return all(G[i] @ G[j] <= 0.0 for i in range(d + 1) for j in range(i + 1, d + 1))


def random_simplex(d, rng):
    """a random non-obtuse simplex: a perturbed regular one, rotated and scaled"""
    while True:
        X = REGULAR[d] + 0.3 * rng.normal(size=(d + 1, d))
        Q = np.linalg.qr(rng.normal(size=(d, d)))[0]
        X = rng.uniform(0.2, 3.0) * X @ Q + rng.normal(size=d)
        if nonobtuse(X):
            return X


def compare(X, phi, ma, mb, rng, npts=8):
    """largest difference between kernel and oracle over all basis functions and the lift, relative to the
    function's own size; values and gradients (times the element size)"""
    d = X.shape[1]
    N = len(EDGES[d]) + d + 1
    lam = rng.dirichlet(np.ones(d + 1), size=npts)
    xi = lam[:, 1:]
    x = lam @ X
    h = np.max(np.linalg.norm(X - X.mean(0), axis=1))
    va, vb, ga, gb, lift = kernel(X, phi, ma, mb, xi)
    worst = 0.0
    for j in range(N + 1):
        U = np.eye(N)[j] if j < N else np.zeros(N)
        f = oracle(X, phi, ma, mb, U, 0.0 if j < N else 1.0, rng)
        for q in range(npts):
            a, b, da, db = f(x[q])
            if j < N:
                ka, kb, kda, kdb = va[q, j], vb[q, j], ga[q, j], gb[q, j]
            else:
                ka, kb, kda, kdb = lift[q, 0, 0], lift[q, 1, 0], lift[q, 0, 1:], lift[q, 1, 1:]
            scale = max(1.0, abs(a), abs(b), h * np.max(np.abs(da)), h * np.max(np.abs(db)))
            worst = max(worst, abs(ka - a) / scale, abs(kb - b) / scale,
                        h * np.max(np.abs(kda - da)) / scale, h * np.max(np.abs(kdb - db)) / scale)
    return worst


CONTRASTS = [(1.0, 5.0), (5.0, 1.0), (1.0, 1.0e3), (1.0e3, 1.0), (1.0e-3, 1.0), (1.0, 1.0)]


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("ma,mb", CONTRASTS)
def test_against_the_conditions_on_random_cuts(d, ma, mb):
    """random cuts of random non-obtuse simplices: every split (1-2, 2-1; 1-3, 3-1, 2-2) occurs"""
    rng = np.random.default_rng(10 + d)
    done = 0
    while done < (40 if d == 2 else 25):
        X = random_simplex(d, rng)
        phi = rng.uniform(-1, 1, d + 1)
        if (phi > 0).all() or (phi < 0).all() or np.min(np.abs(phi)) < 1e-3:
            continue
        err = compare(X, phi, ma, mb, rng)
        assert err < 1e-9, (X, phi, ma, mb, err)
        done += 1


# interfaces through mesh nodes: a vertex on the plane with the plane cutting the opposite edge (3D: or an edge on the
# plane), a mid-edge node on the plane, tiny vertex values (either side), each split
SPECIAL = {2: [
    [-1.0, 1.0, 0.0],      # through vertex 2
    [-1.0, 1.0, 0.5],      # through the midpoint of edge (0, 1)
    [-1.0, 0.3, 1.0],      # through the midpoint of edge (0, 2)
    [1.0e-12, -1.0, 1.0],  # vertex 0 a hair positive
    [-1.0e-12, -1.0, 1.0], # vertex 0 a hair negative
    [-1.0, 1.0, 1.0],      # one negative vertex
    [1.0, -1.0, -1.0],     # one positive vertex
], 3: [
    [-1.0, 1.0, 0.5, 0.0],        # through vertex 3, cutting edges (0,1) and (0,2)
    [-1.0, 1.0, 0.0, 0.0],        # through edge (2,3), cutting edge (0,1)
    [-1.0, 1.0, 0.5, 0.7],        # through the midpoint of edge (0,1)
    [-1.0, 0.3, 0.5, 1.0],        # through the midpoint of edge (0,3)
    [-1.0, 1.0, 0.3, 1.0],        # through the midpoints of edges (0,1) and (0,3)
    [-0.6, -0.4, 0.5, 0.8],       # 2-2 split
    [-0.4, 0.6, -0.5, 0.8],       # 2-2 split, the other pairing
    [1.0e-12, -1.0, 1.0, 0.5],    # vertex 0 a hair positive
    [-1.0e-12, -1.0, 1.0, 0.5],   # vertex 0 a hair negative
    [-1.0, 1.0, 1.0, 1.0],        # one negative vertex
    [1.0, -1.0, -1.0, -1.0],      # one positive vertex
]}
NODE_CASES = [(d, p) for d in (2, 3) for p in SPECIAL[d]]
XNODE = {2: np.array([[0.0, 0.0], [1.0, 0.1], [0.2, 0.9]]),
         3: np.array([[0.0, 0.0, 0.0], [1.0, 0.1, 0.05], [0.1, 0.9, -0.05], [0.05, 0.1, 1.0]])}


@pytest.mark.parametrize("d,phi", NODE_CASES, ids=["%dd%s" % (d, p) for d, p in NODE_CASES])
@pytest.mark.parametrize("ma,mb", [(1.0, 5.0), (1.0, 1.0e3)])
def test_interface_through_mesh_nodes(d, phi, ma, mb):
    rng = np.random.default_rng(3)
    assert compare(XNODE[d], np.array(phi), ma, mb, rng) < 1e-9


@pytest.mark.parametrize("d", [2, 3])
def test_partition_of_unity(d):
    """the constant 1 is in the IFE space, so the basis functions sum to 1 on both branches"""
    rng = np.random.default_rng(4)
    X = XNODE[d]
    for phi in (SPECIAL[d][0], SPECIAL[d][4], [-0.2, -0.3] + [1.0] * (d - 1)):
        xi = rng.dirichlet(np.ones(d + 1), size=10)[:, 1:]
        va, vb, ga, gb, _ = kernel(X, np.array(phi), 1.0, 7.0, xi)
        assert np.allclose(va.sum(1), 1.0, atol=1e-13) and np.allclose(vb.sum(1), 1.0, atol=1e-13)
        assert np.allclose(ga.sum(1), 0.0, atol=1e-12) and np.allclose(gb.sum(1), 0.0, atol=1e-12)


def old_12x12(x0, y0, nx, ny, ma, mb, jf, U):
    """the 2D solve the kernel used before (Unfitted.h, solve_ifem_basis_coefficients), on the reference triangle with
    node 0 alone on side a; coefficients of 1, x, y, xy, x^2, y^2 for branch a, then b"""
    A = np.zeros((12, 12))
    r = np.zeros(12)
    A[0, 0] = 1
    r[0] = U[0]
    A[1, [6, 7, 10]] = 1
    r[1] = U[1]
    A[2, [6, 8, 11]] = 1
    r[2] = U[2]
    if x0 <= 0.5:
        A[3, [6, 7, 10]] = [1, .5, .25]
    else:
        A[3, [0, 1, 4]] = [1, .5, .25]
    r[3] = U[3]
    A[4, 6:12] = [1, .5, .5, .25, .25, .25]
    r[4] = U[4]
    if y0 <= 0.5:
        A[5, [6, 8, 11]] = [1, .5, .25]
    else:
        A[5, [0, 2, 5]] = [1, .5, .25]
    r[5] = U[5]
    A[6, [0, 1, 4]] = [-1, -x0, -x0 * x0]
    A[6, [6, 7, 10]] = [1, x0, x0 * x0]
    A[7, [0, 2, 5]] = [-1, -y0, -y0 * y0]
    A[7, [6, 8, 11]] = [1, y0, y0 * y0]
    A[8, :6] = -np.array([1, .5 * x0, .5 * y0, .25 * x0 * y0, .25 * x0 * x0, .25 * y0 * y0])
    A[8, 6:] = -A[8, :6]
    A[9, [1, 2, 3, 4]] = [-ma * nx, -ma * ny, -ma * x0 * ny, -ma * 2 * x0 * nx]
    A[9, [7, 8, 9, 10]] = [mb * nx, mb * ny, mb * x0 * ny, mb * 2 * x0 * nx]
    r[9] = jf
    A[10, [1, 2, 3, 5]] = [-ma * nx, -ma * ny, -ma * y0 * nx, -ma * 2 * y0 * ny]
    A[10, [7, 8, 9, 11]] = [mb * nx, mb * ny, mb * y0 * nx, mb * 2 * y0 * ny]
    r[10] = jf
    A[11, [3, 4, 5]] = [-ma * 2 * nx * ny, -ma * 2 * nx * nx, -ma * 2 * ny * ny]
    A[11, [9, 10, 11]] = [mb * 2 * nx * ny, mb * 2 * nx * nx, mb * 2 * ny * ny]
    return np.linalg.solve(A, r)


@pytest.mark.parametrize("ma,mb", [(1.0, 5.0), (5.0, 1.0), (1.0, 100.0), (100.0, 1.0)])
def test_against_the_old_2d_solve(ma, mb):
    """the closed form and the former 12x12 system give the same basis (to the 12x12's round-off)"""
    rng = np.random.default_rng(5)
    X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    done = 0
    while done < 30:
        phi = np.array([-rng.uniform(0.05, 1), rng.uniform(0.05, 1), rng.uniform(0.05, 1)])
        x0, y0 = phi[0] / (phi[0] - phi[1]), phi[0] / (phi[0] - phi[2])
        if x0 > 0.5 and y0 <= 0.5:  # the old code flipped this frame first
            continue
        n = np.array([phi[1] - phi[0], phi[2] - phi[0]])
        n /= np.linalg.norm(n)
        xi = rng.dirichlet(np.ones(3), size=6)[:, 1:]
        va, vb, _, _, _ = kernel(X, phi, ma, mb, xi)
        for j in range(6):
            c = old_12x12(x0, y0, n[0], n[1], ma, mb, 0.0, np.eye(6)[j])
            for q, p in enumerate(xi):
                mono = np.array([1, p[0], p[1], p[0] * p[1], p[0] ** 2, p[1] ** 2])
                assert abs(mono @ c[:6] - va[q, j]) < 1e-9 and abs(mono @ c[6:] - vb[q, j]) < 1e-9
        done += 1


RELABEL = {2: [[-0.7, 0.4, 0.9]], 3: [[-0.7, 0.4, 0.9, 0.3], [-0.6, -0.4, 0.5, 0.8], [0.6, -0.4, -0.5, -0.8]]}


@pytest.mark.parametrize("d,phi", [(d, p) for d in (2, 3) for p in RELABEL[d]])
def test_relabelling_the_vertices_gives_the_same_functions(d, phi):
    """every vertex order (both orientations) gives the same basis function of each node, and the same lift"""
    rng = np.random.default_rng(6)
    X, phi = XNODE[d], np.array(phi)
    n, N = d + 1, len(EDGES[d]) + d + 1
    lam = rng.dirichlet(np.ones(n), size=6)
    x = lam @ X
    E = EDGES[d]
    ref = None
    for perm in itertools.permutations(range(n)):
        Xp, phip = X[list(perm)], phi[list(perm)]
        # node of the relabelled element -> node of the original: vertices by perm, edges by their end vertices
        node = list(perm) + [n + E.index(tuple(sorted((perm[a], perm[b])))) for a, b in E]
        xi = np.array([np.linalg.solve((Xp[1:] - Xp[0]).T, p - Xp[0]) for p in x])
        va, vb, ga, gb, lift = kernel(Xp, phip, 1.0, 9.0, xi)
        cur = np.zeros((N, len(x), 2 + 2 * d))
        for k in range(N):
            cur[node[k], :, 0] = va[:, k]
            cur[node[k], :, 1] = vb[:, k]
            cur[node[k], :, 2:2 + d] = ga[:, k]
            cur[node[k], :, 2 + d:] = gb[:, k]
        if ref is None:
            ref, ref_lift = cur, lift
        else:
            assert np.max(np.abs(cur - ref)) < 1e-12, perm
            assert np.max(np.abs(lift - ref_lift)) < 1e-12, perm


TOUCH = {2: [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.0, 1.0, 1.0], [0.0, -1.0, -1.0]],
         3: [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, -1.0], [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, -1.0, -1.0],
             [0.0, 1.0, 1.0, 1.0], [0.0, -1.0, -1.0, -1.0]]}


@pytest.mark.parametrize("d,phi", [(d, p) for d in (2, 3) for p in TOUCH[d]])
def test_touching_cell_gets_the_ordinary_basis(d, phi):
    """the interface along a face (3D), an edge or through a vertex only: the ordinary P2 basis on both branches and no
    lift"""
    X = np.vstack([np.zeros(d), np.eye(d)])
    N = len(EDGES[d]) + d + 1
    nodes = np.zeros((N, 3))
    nodes[:, :d] = p2_nodes(X)
    phiN = np.array(phi + [0.5 * (phi[a] + phi[b]) for a, b in EDGES[d]])
    xi = np.zeros((2, 3))
    xi[0, :d], xi[1, :d] = 0.15 + 0.05 * np.arange(d), 0.3 - 0.1 * np.arange(d)
    out = binding(d)(nodes, phiN, xi, 1.0, 5.0)
    if out["icase"] != 0:
        return  # classified as uncut: the kernel never asks for the basis
    lam = np.column_stack([1 - xi[:, :d].sum(1)] + [xi[:, i] for i in range(d)])
    std = np.column_stack([lam[:, k] * (2 * lam[:, k] - 1) for k in range(d + 1)] +
                          [4 * lam[:, a] * lam[:, b] for a, b in EDGES[d]])
    assert np.allclose(out["va"], std, atol=1e-14) and np.allclose(out["vb"], std, atol=1e-14)
    assert np.all(out["psi"] == 0.0)


# an obtuse simplex and a cut with a contrast ma/mb (mb = 1) at which the P2 conditions are singular (found by a scan
# of the determinant of the kernel's matrix; the test finds the contrast again with the oracle): near 0.0118 and 1.315
SINGULAR = {2: (np.array([[0.0, 0.0], [-0.02, -2.12], [0.56, -0.38]]), np.array([0.66, -0.18, 0.1])),
            3: (np.array([[0.0, 0.0, 0.0], [2.0, 0.2, -1.8], [-3.4, 3.8, -0.7], [-3.3, 1.9, 1.4]]),
                np.array([-0.26, -0.62, 0.73, 0.58]))}


def singular_contrast(d):
    """the contrast ma/mb (mb = 1) at which the oracle's system loses rank, for the case SINGULAR[d]"""
    X, phi = SINGULAR[d]

    def residual(r):
        # smallest singular value of the oracle's system (rows normalised), which loses rank where the basis does not exist
        m = 1 + d + d * (d + 1) // 2
        g, _ = plane(X, phi)
        n = g / np.linalg.norm(g)
        rows = []
        P = p2_nodes(X)
        phiN = np.concatenate([phi, [0.5 * (phi[a] + phi[b]) for a, b in EDGES[d]]])
        for k, x in enumerate(P):
            row = np.zeros(2 * m)
            (row[:m] if phiN[k] < 0 else row[m:])[:] = monomials(x)
            rows.append(row)
        for x in plane_points(X, phi, 3 * m, np.random.default_rng(8)):
            rows.append(np.concatenate([-monomials(x), monomials(x)]))
        for x in plane_points(X, phi, 3 * d, np.random.default_rng(9)):
            gn = monomial_gradients(x) @ n
            rows.append(np.concatenate([-r * gn, gn]))
        hn = monomial_hessians(d) @ n @ n
        rows.append(np.concatenate([-r * hn, hn]))
        A = np.array(rows)
        A /= np.linalg.norm(A, axis=1)[:, None]  # scale-free: the flux rows would otherwise shrink with r
        return np.linalg.svd(A, compute_uv=False)[-1]

    r = np.logspace(-3, 1, 801)
    s = np.array([residual(ri) for ri in r])
    # the deepest interior local minimum (the measure can also slope down toward an end of the range)
    interior = [k for k in range(1, len(r) - 1) if s[k] < s[k - 1] and s[k] < s[k + 1]]
    i = min(interior, key=lambda k: s[k])
    lo, hi = r[max(i - 1, 0)], r[min(i + 1, len(r) - 1)]
    for _ in range(200):  # golden-section on the smallest singular value
        a, b = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
        if residual(a) < residual(b):
            hi = b
        else:
            lo = a
    return X, phi, 0.5 * (lo + hi), s[i]


@pytest.mark.parametrize("d", [2, 3])
def test_singular_basis_stops_with_a_message(d):
    X, phi, r, smin = singular_contrast(d)
    assert not nonobtuse(X)
    assert smin < 1e-3  # this cut does have a singular contrast
    rng = np.random.default_rng(10)
    xi = rng.dirichlet(np.ones(d + 1), size=2)[:, 1:]
    shape = "triangle" if d == 2 else "tetrahedron"
    with pytest.raises(RuntimeError, match="P2 IFE basis does not exist on this " + shape):
        kernel(X, phi, r, 1.0, xi)
    # well away from it the basis exists and satisfies its conditions
    assert compare(X, phi, 2.0 * r, 1.0, rng) < 1e-8
