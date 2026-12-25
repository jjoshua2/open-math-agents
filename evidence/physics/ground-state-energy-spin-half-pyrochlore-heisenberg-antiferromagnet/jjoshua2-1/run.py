# Bound improvement from credited #333166 ring-tensor proof, upper side only.
import os

for _name in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_name] = "1"
import base64
import json
import sys
import zlib
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb, isqrt, lcm

import numpy as np

if not __debug__:
    raise ValueError("checks must be enabled")
np.seterr(all="ignore")
# Part 2: certified upper bound (exact-integer ring-tensor PEPS certifier).
# Adapted from PR #322789 (treybeathard-jpg) with the new 70-dim
# SU(2) x D6 ring tensor, stereographic gauge parameters, REFERENCE, RATIO
# and boundary decay base 52/100.

def swap(x,i,j):
    return x ^ ((((x >> i) ^ (x >> j)) & 1) * ((1 << i) + (1 << j)))

def idx(x,p):
    return x.searchsorted(sum((x >> i & 1) << j for i,j in enumerate(p)))

def lower_tetrahedron():
    """Exact Anderson lower bound -3/4 from corner-sharing tetrahedra.

    Every spin-1/2 tetrahedron has 4 H_tet = sum_{i<j} (2 P_ij - I) >= -6 I
    because (S_0 + S_1 + S_2 + S_3)^2 >= 0 gives sum_{i<j} S_i.S_j >= -3/2.
    We check 4 H_tet + 6 I >= 0 directly on all 16 four-spin basis states.
    """
    x = np.arange(16)
    eye = np.eye(16, dtype=np.int64)
    h4 = sum(2 * eye[swap(x, i, j)] - eye for i, j in combinations(range(4), 2))
    m = h4 + 6 * eye
    assert np.array_equal(m, m.T)
    # Exact check that m = 2 * S_tot^2 is positive semidefinite:
    # S_tot^z, S_tot^+, S_tot^- satisfy 2 S_tot^2 = 2 (S^z)^2 + S^+ S^- + S^- S^+.
    sz2 = sum(2 * ((x >> i) & 1) - 1 for i in range(4))  # 2 S_tot^z
    sp = sum(eye[x ^ (1 << i)] * ((x >> i) & 1)[:, None] for i in range(4))
    assert np.array_equal(2 * m, np.diag(sz2 * sz2) + 2 * (sp @ sp.T + sp.T @ sp))
    # Each spin belongs to 2 tetrahedra (1 up, 1 down), so N/2 tetrahedra
    # partition all 3N bonds: H >= (N/2)*(-3/2) = (-3/4) N.
    return F(-3, 4)


def subsets(p):
    return [s for k in range(len(p) + 1) for s in combinations(p, k)]


def atom():
    cf = [(0,) * 6]
    for k in (1, 2):
        for I in combinations(range(6), k):
            for p in product(range(1, 5), repeat=k):
                q = [0] * 6
                for i, j in zip(I, p):
                    q[i] = j
                cf.append(tuple(q))
    y = (
        np.frombuffer(zlib.decompress(base64.b64decode(RING)), dtype="<i4")
        .reshape(len(cf), 64)
        .astype(np.int64)
    )
    assert abs(y).max() <= 2**22
    norm = int((y * y).sum())
    assert norm <= 2**45
    x = np.arange(64)
    for p in [[(i + 1) % 6 for i in range(6)], [(1 - i) % 6 for i in range(6)]]:
        r = idx(x, p)
        if p[1] == 0:
            p = [(-i) % 6 for i in range(6)]
        order = [cf.index(tuple(q[p.index(j)] for j in range(6))) for q in cf]
        assert np.array_equal(y, -y[order][:, r])
    m, a, b = PARAMS
    d = m * m + 3 * a * a + b * b
    v = [m * m - 3 * a * a - b * b, 2 * m * a, 2 * m * a, 2 * m * a, 2 * m * b]
    assert sum(i * i for i in v) == d * d and min(v) > 0
    q = lcm(*v)
    t = [d * (q // i) for i in v]
    identity = np.eye(64, dtype=int)
    z = np.diag((x & 1) + (x >> 1 & 1) - 1)
    up = sum(identity[x ^ (1 << i)] * (x >> i & 1)[:, None] for i in [0, 1])
    ring = sum(2 * identity[swap(x, i, (i + 1) % 6)] - identity for i in range(6))
    return y, np.array(cf), norm, t, q, [z, up, up.T, identity, ring]


def gram(S, y, cf, t, q, ops):
    # A leg numbered zero stays open. Other legs in S carry full edge weights.
    I, ix = np.unique(cf[:, (0,) + S], axis=0, return_inverse=True)
    _, kx = np.unique(np.delete(cf, (0,) + S, axis=1), axis=0, return_inverse=True)
    P = np.zeros((len(I), max(kx) + 1, 64))
    P[ix, kx] = y
    B = P.reshape(len(I), -1)
    raw = np.array([(P @ o).reshape(B.shape) @ B.T for o in ops], dtype=np.int64)
    ext, ex = np.unique(I[:, 1:], axis=0, return_inverse=True)
    # virtual label zero on each side is always present
    A = np.zeros((5, 5, 5, len(ext), len(ext)), np.int64)
    A[:, I[:, 0, None], I[:, 0], ex[:, None], ex] = raw
    A = A.reshape(125, -1)
    tw = np.prod(np.array(t, dtype=object)[ext], axis=1)
    w = (tw[:, None] * tw).ravel()
    G = np.zeros((125, 125), object)
    groups = np.count_nonzero(ext, axis=1)
    for i, j in product(range(3), repeat=2):
        mask = ((groups[:, None] == i) & (groups == j)).ravel()
        if not np.any(mask):
            continue
        block = A[:, mask]
        rows = np.flatnonzero(np.any(block, axis=1))
        X = block[rows].astype(object)
        G[np.ix_(rows, rows)] += (X * w[mask]) @ X.T
    return G * q ** (10 - 2 * len(S))


def sqrt_upper(x, y, scale=10**7):
    assert x >= 0 and y > 0
    return isqrt(int(x) * scale**2 // int(y)) + 1


def opnorm(R, G, den):
    """An exact 24 by 24 positive-definite check for the one-leg bound."""
    # R has a one-dimensional nullspace with nonzero coordinate 0.
    # Both R and M annihilate that vector. A principal compression
    # onto coordinates 1: therefore suffices.
    M = (R @ G @ R)[1:, 1:]
    H = R[1:, 1:]
    assert np.array_equal(H, H.T) and np.array_equal(M, M.T)

    def scaled(x, unit):
        # The entries can have several hundred digits.
        return np.array([[int(v) / unit for v in row] for row in x])

    h = max(abs(int(v)) for v in H.flat)
    L = np.linalg.cholesky(scaled(H, h))
    V = np.linalg.inv(L)
    x = np.linalg.eigvalsh(V @ scaled(M, h * den) @ V.T)[-1]
    r = int(np.sqrt(max(x, 0.0)) * W) + 1
    for _ in range(16):
        C = r * r * den * H - W**2 * M
        a = max(abs(int(v)) for v in C.flat)
        if a:
            B = scaled(C, a)
            lamb = np.linalg.eigvalsh(B)[0]
            if lamb > 1.0e-13:
                S = 1 << 49
                Y = np.linalg.cholesky(B - 0.5 * lamb * np.eye(len(B)))
                assert np.isfinite(Y).all() and np.max(abs(Y)) < 2
                D = np.rint(S * Y).astype(np.int64).astype(object)
                E = S * S * C - a * (D @ D.T)
                if np.all(2 * np.diag(E) > np.abs(E).sum(1)):
                    return r
        r += 1
    raise ArithmeticError("one-leg bound failed")


REFERENCE = -488744


def couplings(tw):
    # 24 times the two-ring observable, centered at twice the proposed reference.
    ref = REFERENCE
    K = np.zeros((5, 5), object)
    K[0, 0] = 24
    K[1, 2] = K[2, 1] = 12
    K[4, 3] = K[3, 4] = 1
    K *= 10**6
    K[3, 3] = -48 * ref
    J = np.eye(5, dtype=object)[[0, 3, 2, 1, 4]] * np.array([1, 1, -1, 1, 1], object)
    full = np.kron(J, J) * tw
    return np.kron(K, full), full


def tensors():
    y, cf, norm, t, q, ops = atom()
    U = subsets(range(1, 6))
    den = norm**2 * q**10
    gs = {}
    for S in U:
        rev = tuple(sorted(6 - i for i in S))
        if rev < S:
            gs[S] = gs[rev]
            continue
        gs[S] = gram(S, y, cf, t, q, ops) - sum(gs[j] for j in subsets(S)[:-1])
    diag = np.eye(5, dtype=object).ravel()
    tw = np.outer(np.array(t, object), t).ravel()
    residual = np.diag(tw) - q * q * np.outer(diag, diag)
    f = {}
    w = {}
    for S, A in gs.items():
        M = residual @ A[75:100, 75:100]
        size = sqrt_upper(np.trace(M), den * q * q)
        w[S] = (
            min(size, opnorm(residual, A[75:100, 75:100], den * q * q)) if S else size
        )
        for i in range(6):
            P = tuple(sorted((j + i) % 6 for j in (0,) + S))
            assert f.setdefault(P, size) == size
    C, _ = couplings(tw)

    # Gram contraction for the marked edge, with the two external subsets fixed.
    def contracted(C):
        out = {}
        for S, A in gs.items():
            B = np.zeros_like(A)
            i, j = np.nonzero(C)
            for u, v in zip(i, j):
                B[u] += C[u, v] * A[v]
            R = np.zeros_like(A)
            for u, v in zip(i, j):
                R[:, u] += C[u, v] * B[:, v]
            ix = np.flatnonzero(R)
            for T, G in gs.items():
                if T >= S:
                    value = R.ravel()[ix] @ G.ravel()[ix]
                    out[S, T] = out[T, S] = value
        return out

    val = contracted(C)
    cost = {
        st: sqrt_upper(x, (24 * 10**6 * q * q * den) ** 2, 10**8)
        for st, x in val.items()
    }
    return w, f, cost, REFERENCE


# Integer scales for local norms, boundary tensors, and deletion ratios
W = 10**7
BND = 10**11
RBASE = 10**6
BN = 5058
BD = 10000
RATIO = 1000866
DEEP = 5
LIMIT = 3
EXTRA = True


def up(x, y):
    return (x + y - 1) // y


def boundary(w, f):
    N = 18

    def cap(s):
        return min(5 * s // 2, s * s // 4)

    def arity(i, S):
        return w[tuple(sorted((j - i) % 6 for j in S))]

    def canonical(S):
        return min(
            tuple(sorted((g * (i - a)) % 6 for i in S)) for g in (1, -1) for a in S
        )

    def weights(I, S):
        if len(I) == 1:
            return arity(I[0], S)
        if len(S) == 1:
            return arity(S[0], I)
        return f[tuple(sorted(I + S))]

    patterns = {}
    for I in subsets(range(6))[1:]:
        if I != canonical(I):
            continue
        k = len(I)
        p = tuple(i for i in range(6) if i not in I)
        sizes = [(S, weights(I, S)) for S in subsets(p)]
        assert RATIO * sum(
            v * BN ** len(S) * BD ** (6 - len(S)) for S, v in sizes
        ) <= RBASE * W * BN**k * BD ** (6 - k)
        for labels in product(range(3), repeat=len(p)):
            u, v = labels.count(1), labels.count(2)
            z = np.zeros((1 + u, 1 + v, 7 - k - u - v), int)
            for S, a in sizes:
                l = [labels[p.index(i)] for i in S]
                z[l.count(1), l.count(2), l.count(0)] += a
            patterns.setdefault((k, u, v), set()).add(tuple(z.ravel()))
    for key, rows in patterns.items():
        k, u, v = key
        a = np.array(sorted(rows))
        keep = ~np.any(
            (a[:, None] >= a[None, :]).all(-1) & ~np.eye(len(a), dtype=bool), axis=0
        )
        patterns[key] = (
            list(product(range(u + 1), range(v + 1), range(7 - k - u - v))),
            a[keep],
        )
    states = [
        (s, d, e)
        for d in range(N + 1)
        if d != 1
        for s in range(N + 1 - d)
        for e in range(cap(s) + 1)
    ]
    ids = {t: i for i, t in enumerate(states)}
    # Table entries are for at most e adjacencies.
    rules = {}
    for i, (s, d, e) in enumerate(states):
        for k in ([1] if s else []) + list(range(2, min(6, d) + 1)):
            D = d - (k if k > 1 else 0)
            t = s - int(k == 1)
            if D == 1:
                continue
            for u in range(1 + min(t, 6 - k, 2 * e // s if k == 1 else t)):
                for v in range(1 + min(6 - k - u, D // 2)):
                    keys, a = patterns[k, u, v]
                    dest = []
                    for j, h, l in keys:
                        E = min(cap(t - j), e - (u if k == 1 else 0)) + min(2, l) * (
                            t - u
                        )
                        x = t - j + l
                        y = D + 2 * j + h
                        dest.append(
                            ids.get((x, y, min(E, cap(x))), len(states) + x + y)
                        )
                    rules.setdefault(len(keys), []).append(
                        (2 * i + int(k != 1), dest, a)
                    )
    mats = []
    for group in rules.values():
        mat = np.vstack([a for i, d, a in group])
        assert mat.max() <= W and mat.sum(1).max() <= 2 * W
        mats.append(
            (
                np.array([i for i, d, a in group for _ in a]),
                np.array([d for i, d, a in group for _ in a]),
                mat,
            )
        )
    tab = np.array(
        [up(BND * BN ** (s + d), BD ** (s + d)) for s, d, e in states]
        + [up(BND * BN**i, BD**i) for i in range(N + 6)]
    )
    for _ in range(80):
        r = np.zeros(2 * len(states), np.int64)
        for i, d, a in mats:
            np.maximum.at(r, i, (a * tab[d]).sum(1))
        r = up(up(r, W) * RATIO, RBASE)
        r[r == 0] = BND
        tab[: len(states)] = np.minimum(tab[: len(states)], r.reshape(-1, 2).min(1))
    return dict(zip(states, map(int, tab)))


# The ring graph as a periodic voltage graph in four diamond coordinates.
def graph():
    labels = [(0, 0), (1, 1), (3, 9), (2, 5), (2, 11), (1, 4), (3, 6), (0, 6)]

    def tag(x):
        return 6 * (x[3] % 2) + (x[1] + 3 * x[2] + x[3]) % 6

    def cycle(k):
        c = []
        a = [0] * 4
        dirs = list(combinations(range(4), 3))[k] * 2
        for i, d in enumerate(dirs):
            c.append(tuple(a))
            a[d] += (-1) ** i
        assert not any(a)
        return c, dirs

    sites = []
    inc = {}
    for i, (k, l) in enumerate(labels):
        c, dirs = cycle(k)
        for j, p in enumerate(c):
            s = ((l // 6 + tag(p) // 6) % 2) * 6 + (l + tag(p)) % 6
            inc.setdefault((s, j % 2), []).append((i, j, p))
            if j % 2 == 0:
                sites.extend([(s, dirs[j]), (s, dirs[j - 1])])
    assert len(set(sites)) == len(sites) == 48 and len(inc) == 24
    adj = [[None] * 6 for _ in labels]
    for pair in inc.values():
        assert len(pair) == 2
        for (i, j, p), (k, l, q) in permutations(pair):
            adj[i][j] = k, l, tuple(a - b for a, b in zip(p, q))

    @lru_cache(None)
    def neighbors(v):
        i, x = v
        return {
            (k, tuple(a + b for a, b in zip(x, y))): (j, l)
            for j, (k, l, y) in enumerate(adj[i])
        }

    roots = [(i, (0,) * 4) for i in range(8)]
    for a in roots:
        n = neighbors(a)
        assert len(n) == 6 and a not in n
        for b in n:
            assert not (n.keys() & neighbors(b).keys())
            for c in neighbors(b):
                if a != c:
                    assert len(n.keys() & neighbors(c).keys()) <= 2
    return roots, neighbors, adj


SYMMETRIES = [
    [
        [0, 1, 2, 3],
        -1,
        [
            [7, 3, 1, [0, 0, 0, 0]],
            [1, 3, 1, [0, 0, 1, -1]],
            [6, 3, 1, [1, -2, 2, -1]],
            [3, 3, 1, [0, -1, 2, -1]],
            [4, 3, 1, [0, -1, 2, -1]],
            [5, 3, 1, [0, 0, 1, -1]],
            [2, 3, 1, [1, -2, 2, -1]],
            [0, 3, 1, [0, 0, 0, 0]],
        ],
    ],
    [
        [3, 2, 1, 0],
        1,
        [
            [2, 0, -1, [0, 0, 0, 0]],
            [3, 0, -1, [0, 0, 0, 0]],
            [0, 0, -1, [0, 0, 0, 0]],
            [1, 0, -1, [0, 0, 0, 0]],
            [5, 0, -1, [0, 0, 0, 0]],
            [4, 0, -1, [0, 0, 0, 0]],
            [7, 0, -1, [0, 0, 0, 0]],
            [6, 0, -1, [0, 0, 0, 0]],
        ],
    ],
    [
        [3, 2, 1, 0],
        -1,
        [
            [6, 3, -1, [0, 0, 0, 0]],
            [3, 3, -1, [-1, 1, 0, 0]],
            [7, 3, -1, [-1, 2, -2, 1]],
            [1, 3, -1, [-1, 2, -1, 0]],
            [5, 3, -1, [-1, 2, -1, 0]],
            [4, 3, -1, [-1, 1, 0, 0]],
            [0, 3, -1, [-1, 2, -2, 1]],
            [2, 3, -1, [0, 0, 0, 0]],
        ],
    ],
]


def edge_orbits(adj, w, cost):
    """Check explicit affine isomorphisms before reusing any edge estimate."""

    def rev(S):
        return tuple(sorted(6 - x for x in S))

    assert all(w[S] == w[rev(S)] for S in w)
    assert all(cost[S, T] == cost[rev(S), T] == cost[T, S] for S, T in cost)
    keys = set(product(range(8), range(6)))
    link = {k: {k} for k in keys}
    for i, j in keys:
        link[i, j].add(adj[i][j][:2])
    for perm, sign, spec in SYMMETRIES:
        assert sorted(perm) == list(range(4)) and sign in (-1, 1)
        assert sorted(z[0] for z in spec) == list(range(8))
        for i, j in keys:
            r, h, d, delta = spec[i]
            assert d in (-1, 1)
            R = (h + d * j) % 6
            k, l, v = adj[i][j]
            z, g, f, t = spec[k]
            y = tuple(sign * v[perm[a]] + t[a] - delta[a] for a in range(4))
            assert adj[r][R] == (z, (g + f * l) % 6, y)
            link[i, j].add((r, R))
    seen = set()
    for edge in sorted(keys):
        if edge in seen:
            continue
        group = {edge}
        while True:
            grown = group.union(*(link[u] for u in group))
            if group == grown:
                break
            group = grown
        assert not seen.intersection(group)
        seen.update(group)
        yield len(group), edge
    assert seen == keys


def circuits():
    """Return the signed scalar for an isolated loop through a marked edge."""
    y, cf, N, t, q, ops = atom()
    u = np.eye(5, dtype=object).ravel()
    tw = np.outer(np.array(t, object), t).ravel()
    C, full = couplings(tw)
    link = full - q * q * np.outer(u, u)

    @lru_cache(None)
    def block(legs):
        # Incoming doubled leg is port 0. Keep up to two more ports.
        k = len(legs)
        assert 0 <= k <= 2 and len(set((0,) + legs)) == k + 1
        _, b = np.unique(
            np.delete(cf, (0,) + legs, axis=1), axis=0, return_inverse=True
        )
        n = 5 ** (1 + k)
        rows = np.zeros((n, max(b) + 1, 64))
        i = cf[:, 0]
        for p in legs:
            i = 5 * i + cf[:, p]
        rows[i, b] = y
        M = rows.reshape(n, -1)
        z = np.array([(rows @ o).reshape(M.shape) @ M.T for o in ops], dtype=np.int64)
        axes = [0] + [j for h in range(1, k + 2) for j in (h, h + k + 1)]
        return (
            z.reshape((5,) * (3 + 2 * k))
            .transpose(axes)
            .reshape(125, -1)
            .astype(object)
        )

    @lru_cache(None)
    def mark(p, l, same):
        if same:
            return ((block(())[:, 0] @ C) @ block((p, l))).reshape(25, 25)
        return block((p,)).T @ C @ block((l,))

    @lru_cache(None)
    def chain(dirs):
        if not dirs:
            return link
        return chain(dirs[:-1]) @ block((dirs[-1],))[75:100, :] @ link

    @lru_cache(None)
    def signed(p, l, same, dirs):
        n = len(dirs) + 2
        num = int(np.sum(mark(p, l, same) * chain(dirs)))
        return F(num, 24 * 10**6 * q ** (2 * n) * N**n)

    zz = block(())[:, 0]
    empty = F(int(zz @ C @ zz), 24 * 10**6 * q * q * N * N)
    return signed, empty


def estimate(w, f, cost):
    tab = boundary(w, f)
    roots, nei, adj = graph()

    def grow(vals):
        return up(sum(w[S] * x for S, x in vals) * RATIO, RBASE * W)

    # Two isolated incoming legs with up to m common available neighbors.
    pair = [tab[2, 0, 0]] * 3
    for _ in range(40):
        pair = [
            min(
                pair[m],
                max(
                    grow(
                        (
                            S,
                            (
                                tab[1, 0, 0]
                                if not S
                                else (tab[2, 0, 1] if S[0] in C else pair[2])
                                if len(S) == 1
                                else tab[1 + len(S), 0, len(set(S) & set(C))]
                            ),
                        )
                        for S in w
                    )
                    for C in combinations(range(1, 6), m)
                ),
            )
            for m in range(3)
        ]
    single = tab[1, 0, 0]
    for _ in range(40):
        single = min(
            single,
            grow(
                (
                    S,
                    (
                        pair[1]
                        if len(S) == 2
                        else single
                        if len(S) == 1
                        else tab[len(S), 0, 0]
                    ),
                )
                for S in w
            ),
        )

    # For an actual set of singly decorated vertices, record exactly how
    # each direction from a candidate removal changes the adjacency count.
    @lru_cache(None)
    def signature(size, remaining_edges, marks):
        total = 0
        for S, weight in w.items():
            e = remaining_edges
            j = 0
            for r in S:
                t = marks[r - 1]
                if t < 0:
                    break
                if t >= 10:
                    e -= t - 10
                    j += 1
                else:
                    e += t
            else:
                s = size - 1 + len(S) - 2 * j
                if j:
                    value = tab[s, 2 * j, e]
                elif not s:
                    value = BND
                elif s == 1:
                    value = single
                elif s == 2 and not e:
                    value = pair[2]
                else:
                    value = tab[s, 0, e]
                total += weight * value
        return up(total * RATIO, RBASE * W)

    # Intern each vertex of the local patch and use bit sets for holes
    # and adjacency. A port is 6*index plus its cyclic label at the vertex.
    vertices = []

    @lru_cache(None)
    def number(x):
        vertices.append(x)
        return len(vertices) - 1

    @lru_cache(None)
    def mask(x):
        return sum(1 << number(y) for y in nei(vertices[x]))

    @lru_cache(None)
    def ports(p):
        x, i = divmod(p, 6)
        data = [None] * 6
        for y, (r, j) in nei(vertices[x]).items():
            t = number(y)
            data[(r - i) % 6] = (6 * t + j, 1 << t, mask(t))
        return data

    @lru_cache(65000)
    def evaluate(items, holes, depth):
        size = len(items)
        if not size:
            return BND
        active = sum(1 << (p // 6) for p in items)
        assert active.bit_count() == size and not active & holes
        adjacencies = [mask(p // 6) for p in items]
        deg = [(a & active).bit_count() for a in adjacencies]
        e = sum(deg) // 2
        if size == 1:
            ans = single
        elif size == 2 and not e:
            a, b = adjacencies
            ans = pair[(a & b & ~holes).bit_count()]
        else:
            ans = tab[size, 0, e]
        if not depth or size > 12:
            return ans
        for k, p in enumerate(items):
            P = ports(p)
            assert P[0][1] & holes
            remain = e - deg[k]
            marks = tuple(
                -1
                if bit & holes
                else 9 + (nb & active).bit_count()
                if bit & active
                else (nb & active).bit_count() - 1
                for y, bit, nb in P[1:]
            )
            ans = min(ans, signature(size, remain, marks))
            if depth == 1 or size > DEEP or (depth > 2 and size > LIMIT):
                continue
            removed = holes | (1 << (p // 6))
            others = items[:k] + items[k + 1 :]
            total = 0
            for S, a in w.items():
                n = 0
                e1 = remain
                fresh = []
                for r in S:
                    t = marks[r - 1]
                    if t < 0:
                        break
                    if t >= 10:
                        e1 -= t - 10
                        n += 2
                    else:
                        e1 += t
                        fresh.append(P[r][0])
                else:
                    if n:
                        bound = tab[size - 1 + len(S) - n, n, e1]
                    else:
                        u = tuple(sorted(others + tuple(fresh)))
                        bound = evaluate(
                            u, removed, min(depth - 1, 3 if len(u) <= 2 else 2)
                        )
                    total += a * bound
            ans = min(ans, up(total * RATIO, RBASE * W))
        return ans

    def frame(x, i):
        return {(r - i) % 6: 6 * number(y) + h for y, (r, h) in nei(x).items()}

    signed, empty = circuits()
    rho = F(RATIO, RBASE)
    floor = rho / (2 * rho - 1)

    @lru_cache(30000)
    def finish(b, e, holes):
        # b has two incoming ports 0,e. The all-inactive exit was separated.
        assert 1 <= e <= 5
        P = ports(b)
        removed = holes | (1 << (b // 6))
        assert P[0][1] & holes and P[e][1] & holes
        available = [i for i in range(6) if not P[i][1] & holes]
        total = 0
        for V in subsets(available)[1:]:
            if len(V) == 1:
                i = V[0]
                weight = w[tuple(sorted(((-i) % 6, (e - i) % 6)))]
            else:
                weight = f[tuple(sorted((0, e) + V))]
            items = tuple(sorted(P[i][0] for i in V))
            total += weight * evaluate(items, removed, 2 if len(V) <= 3 else 1)
        return up(total * RATIO, RBASE * W)

    @lru_cache(60000)
    def reachable(a, b, holes, steps):
        # Upper bound on reachability by paths with at most steps edges.
        if mask(a) & (1 << b):
            return True
        if steps == 1:
            return False
        if steps == 2:
            return bool(mask(a) & mask(b) & ~holes)
        return any(
            reachable(y // 6, b, holes | (1 << a), steps - 1)
            for y, bit, _ in ports(6 * a)
            if not bit & holes
        )

    @lru_cache(50000)
    def isolate(a, b, holes, steps):
        # At each step the only paths we keep following use one new edge.
        # Return a residual norm and the complete list of separated paths.
        assert steps >= 1
        P = ports(a)
        removed = holes | (1 << (a // 6))
        assert P[0][1] & holes and not removed & (1 << (b // 6))
        paths = []
        total = 0
        for U, weight in w.items():
            if any(P[i][1] & holes for i in U):
                continue
            fresh = tuple(P[i][0] for i in U)
            hits = [y for y in fresh if y // 6 == b // 6]
            if hits:
                if len(U) == 1:
                    j = (hits[0] - b) % 6
                    paths.append((U[0], (-j) % 6))
                    bound = finish(b, j, removed)
                else:
                    bound = tab[len(U) - 1, 2, 0]
            elif (
                len(U) == 1
                and steps > 1
                and reachable(fresh[0] // 6, b // 6, removed, steps - 1)
            ):
                bound, rest = isolate(fresh[0], b, removed, steps - 1)
                paths.extend((U[0],) + path for path in rest)
            else:
                items = tuple(sorted((b,) + fresh))
                bound = evaluate(items, removed, 2 if len(items) <= 4 else 1)
            total += weight * bound
        return up(total * RATIO, RBASE * W), paths

    def direct_paths(a,b,holes,steps):
        # Independent coordinate DFS, not using reachable(), ports(), or isolate().
        x,xp=vertices[a//6],a%6
        y,yp=vertices[b//6],b%6
        excluded={vertices[i] for i in range(len(vertices)) if holes>>i&1}
        result=[]
        def walk(u,port,seen,remain,turns):
            if not remain:return
            for z,(leave,arrival) in nei(u).items():
                if z in seen:continue
                seq=turns+((leave-port)%6,)
                if z==y:result.append(seq+((yp-arrival)%6,))
                else:walk(z,arrival,seen|{z},remain-1,seq)
        walk(x,xp,excluded|{x},steps,())
        assert len(result)==len(set(result))
        return sorted(result)

    def separate(a, b, p, l, same, holes, v, old):
        steps = 4 if reachable(a // 6, b // 6, holes, 4) else 5
        if not reachable(a // 6, b // 6, holes, steps):
            return old
        left, paths = isolate(a, b, holes, steps)
        if steps==5:
            assert sorted(paths)==direct_paths(a,b,holes,steps)
            assert all(len(path)==6 for path in paths)
        right, reverse = isolate(b, a, holes, steps)
        assert sorted(paths) == sorted(
            tuple((-j) % 6 for j in reversed(path)) for path in reverse
        )
        z = F(0)
        for dirs in paths:
            x = signed(p, l, same, dirs)
            z += x * (rho if x >= 0 else floor) ** (2 + len(dirs))
        signed_cost = z * (10**8 * BND) / rho**2
        # Cancel the outer rho^2 factor only for the separated signed terms.
        return min(old, v * min(left, right) + signed_cost)

    def closure(a, b):
        i, j = nei(a)[b]
        A, B = frame(a, i), frame(b, j)
        holes = (1 << number(a)) | (1 << number(b))
        total = 0
        for (S, T), v in cost.items():
            legs = [(A[k], k) for k in S] + [(B[k], k) for k in T]
            n = len(legs)
            items = tuple(sorted(x for x, k in legs))
            term = v * evaluate(
                items, holes, 4 if n <= 1 and EXTRA else (3 if n <= LIMIT else 2)
            )
            if not n:
                term = (
                    empty * (rho if empty >= 0 else floor) ** 2 * (10**8 * BND) / rho**2
                )
            if n == 2:
                (x, p), (y, l) = legs
                term = separate(x, y, p, l, not S or not T, holes, v, term)
            total += term
        return total

    def deletion(a):
        A = frame(a, 0)
        holes = 1 << number(a)
        return sum(
            v * evaluate(tuple(sorted(A[i] for i in S)), holes, (3 if len(S) <= 2 else 2 if len(S) <= 4 else 1))
            for S, v in f.items()
        )

    cond = max(map(deletion, roots))
    print(
        "deletion test slack",
        (RATIO - RBASE) * W * BND - cond * RATIO,
        file=sys.stderr,
        flush=True,
    )
    assert cond * RATIO <= (RATIO - RBASE) * W * BND
    vals = []
    for mult, (i, j) in edge_orbits(adj, w, cost):
        a = roots[i]
        (b,) = [b for b, (p, q) in nei(a).items() if p == j]
        vals.append(mult * closure(a, b))
        print("marked edge", i, j, "multiplicity", mult, "exact term", vals[-1], file=sys.stderr, flush=True)

    return F(sum(vals) * RATIO**2, 48 * 10**8 * BND * RBASE**2 * 2)


# ---------------------------------------------------------------------------
# Exact 70-dimensional SU(2) x D6-covariant D = 5 ring tensor:
# signed little-endian int32 (265 rows x 64 spin configurations),
# zlib-compressed and base64-encoded.
RING = (
    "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"
    "LFrtbybIyXN+qvJNI86r8k2d8xrtl+ZQfio5ss75KyHaj3BZcK4mOZwl/j85n87/Vz5/z/5PWi/g"
    "/H/WIJT4/7rvFBDtU1UC9yTB3iK6twn2EuFeJtF6GvYW4d4mvv9Nzz6n2JOE+9/ovj0A990pYcx+"
    "pi3Q5p2fqnzTiPOqfFPnvPbYp/JTyZHttf+e8TUvnKtP7n2J/0/uvfP/lc/fs/+f1gs4/581CCX+"
    "v++fGO1TuCy0UpheC8IaEa+vKsFrTViDovVYCtasaD2W11f17LtG+B5P3NMJezNF+yrx52KvJt2H"
    "CXszcd+mnv2fcKzuH4i2uP9TNN2+XfaL8v2ha/tNj/X/9Mkl/j99vvP/lc/fs/+r1gs4/581CCX+"
    "v+47O9b/j0Wrts/tnzbp9VW944s2r/VYCo4prcfy+qqefTc3C4vWjo6tTWWtqda7LoLW3OtzN+d2"
    "zPU9+5B57MDYArGG7zOssQliFd3/DLEM90ur7bvGmAfH6nHoN+OTqN/oF+Mf71dPfIJ+M77SfvfE"
    "Pz3x1bxw30mfDP8c+XH6fPhqHfrwyfTPPfu/4lj142iL/t/39wPQF84vOm9Ev2GZaF17v3e8t7jX"
    "PXlptx3aFmzN42y1TdiqxtGwZdr/mP0inauve+xF7kP3/1MevvL5e/f/U56/8v+j/f+U/6/7DgLR"
    "PoUO3Q+lpJkyFf9/GTosywI5eb4/le43FemN6X5TvudVDz9Z96dS3R6gtbwypZ5PSf+ptP8fOZ++"
    "/5/u5+d7CirIKdX9An3/P+o8eT+1b/PyP8l5A1dIeULgLZGfFvGWwEta1RvZPp6fBt7S6l5BppnS"
    "4r+N0TNpgZxs359K95uK9CZ1vynf86qnPkX3p1Ldtp76lzF6bsvS/yvt/0fOv+//p/v5+Z6CCtYU"
    "6H6Bvv8fdf68n9q3zeL/t3yP85/VR/b6Rf1ffeSOhv/WOhLdX3WMXqRzJ8nJ3FXgcZLzCa6mxkbg"
    "ZJKfWduPj5/hWOVxoi3yP31/vzT0hfxS14dahP9Z0n8t7f/Hmi/f/0/38/M9BRWsKdP9An3/P+q8"
    "ej+1b/PWf41Fy/c4P0B9ZK9f1P/VR0Z+Uf231hHq/qpT6gWPxdSxY0nLWve7XgStuXfD3D3M7Zjr"
    "e/YF3hA7DOdDrOE8e41NEKsojx6xDPnPtT0LWfOIWgGtE0DdAusTo7qFlbqEYd3N6xJ66hNX6ha4"
    "f5LFb636x576ynnhtVOsyUJ9VlTHxZov1GppnRZqslifVduPj5/hWK3jQlus//L9/QD0hfVlrg+7"
    "SP1XC61r7/du9d7eafraBbjtrNrWzo11tmqbsFWto4Uts/5lzH6RJf2/0v5/5Pz7/n+6n5/vKahg"
    "TYHuF+j7/1Hnz/upfVP0rLNgnVTXRhWtddKp13A3E5o/0nVyrNvX8kdY59fcln7Wm+fS3NYY/bMJ"
    "y5835Go0xx7lVTT/r3kY5IXG5v81z4O8Uy3/jzyVchPm1X+i5g20QlQnBLol1KeJdEugS0L9G9cl"
    "6dGngW4J9XVUt6RH/6ZHX6cXmj9SO4dt1/JHsH/NbSl681ya2xqjf9mjrzkvPFevOfYor675f83D"
    "4/2x+X/N8+Oa1PL/4CkoNyFqcwq0uB3OBVGOVC8vSqEcqYgXovwt5ZGA11Ljb5Xg2knUZII+U6Tj"
    "RM0naDWpTtNu0Weq6fHxMxyrz45oi/pPru8HoC/Ul1LdqOg3jIH7as2xR/5f8//Kw8K8MDb/r34e"
    "vr2W/4f/V27CvPqvY9GyYecCKkeqlxel/ytHKrJ/5W8pjxDjosbf2leYmjvqXFbluC6Dd9qae33u"
    "5tyOub5HF9hjB8YWZwQ6exqbIFZRHT3EMtQ/q2kW8nw4j8Y5OB/jn0g/DX3h+VyXsEef+Gq5Vh7/"
    "tPSPe67jvHBfTR8Ofxz5f/ps+GrVaYXPpl+u+WN+hmPVz6Mt+v+o5gh94XyjurHRb1gmWtfe7x3v"
    "Le51T9zqtkPbgq1F9k/bhK2qjjZsmWNnjF7krQX9P+TYo7y65v81D4/3x+b/Nc8PLkAt/w+egnIT"
    "ojZL+D8RbC9l"
)
PARAMS = (10000000, 382608, 169827)


if __name__ == "__main__":
    lo = lower_tetrahedron()
    w,f,cost,ref=tensors()
    high=F(ref,10**6)+estimate(w,f,cost)
    hi=F(-((-high*10**10)//1),10**10)
    print(json.dumps({"interval":[str(lo),str(hi)]}))
