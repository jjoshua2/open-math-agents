# Certified upper-only study 8x8 periodic Hubbard U8, 28+28.
# Baseline MPS and Higham certifier from raidwaleed LTS PR #349888,
# pinned head 7d706f6fcc8ae0ded448a09ba25883ae7f0e252c, source blob
# 271d4d407663c044ae9d1c32eace7f33af99f9b3, Apache-2.0.
# Original contribution: full torus one-site sweep then forward two-site chi1280
# and new two-vector variational Rayleigh quotient, 16x error-radius slack.
# No checkpoint file is read. Elementary lower below certifies starter only;
# previously submitted stronger lower remains separate.
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,time,math,json,resource,gc
from fractions import Fraction as F
from fractions import Fraction
from collections import Counter,defaultdict
from itertools import product
import numpy as np
START=time.time()
orig=sys.modules[__name__]
def rss():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
def check(cond, msg):
    if not cond:
        raise RuntimeError(msg)


U_EPS = 2.0 ** -53
ETA_SUB = 2.0 ** -1074


def gam(n):
    check((n + 1) * U_EPS < 0.01, "Higham gamma dimension overflow")
    return ((n + 1) * U_EPS) / (1.0 - (n + 1) * U_EPS)


def frob_upper(A):
    """Rigorous IEEE-754 upper bound on exact ||A||_F using Higham's inner-product bound."""
    n = int(A.size)
    if n == 0:
        return 0.0
    s = float(np.einsum("ij,ij->", A, A)) if A.ndim == 2 else float(np.dot(A.ravel(), A.ravel()))
    gn = gam(n)
    s_hi = ((s + (n + 4) * ETA_SUB) / (1.0 - gn)) * (1.0 + 16.0 * U_EPS)
    return math.sqrt(s_hi) * (1.0 + 4.0 * U_EPS)


def certify_min_eig_cholesky(A_hat, delta_A_F=0.0):
    """Certified lower bound on lambda_min(A) for symmetric A with ||A_hat - A||_F <= delta_A_F.

    Uses eigvalsh ONLY as an untrusted hint to pick a shift lam; certification relies strictly
    on Cholesky L L^T = (A_s - lam I) + E with Higham GEMM Frobenius error bound and Weyl's
    inequality: lambda_min(A) >= lam - ||E||_F - ||A_s - A||_F.
    """
    n = A_hat.shape[0]
    As = 0.5 * (A_hat + A_hat.T)
    sym_round = U_EPS * frob_upper(As) + n * ETA_SUB
    hint = float(np.min(np.linalg.eigvalsh(As)))
    margin = max(1e-9, 1e-8 * (1.0 + abs(hint)))
    L = None
    lam = hint
    M = None
    for _ in range(12):
        lam = hint - margin
        M = As.copy()
        M[np.arange(n), np.arange(n)] -= lam
        try:
            L = np.linalg.cholesky(M)
            break
        except np.linalg.LinAlgError:
            margin *= 10.0
    check(L is not None and bool(np.all(np.isfinite(L))), "Cholesky certification failed to find valid PSD shift")
    l_fn = frob_upper(L)
    LLt = L @ L.T
    e_gemm = gam(n) * l_fn * l_fn + n * n * ETA_SUB
    diff = LLt - M
    e_diff = frob_upper(diff) * (1.0 + 2.0 * U_EPS) + n * ETA_SUB
    e_shift = 2.0 * U_EPS * frob_upper(M) + math.sqrt(n) * ETA_SUB
    tot_err = (e_gemm + e_diff + e_shift + sym_round + delta_A_F) * (1.0 + 32.0 * U_EPS)
    return Fraction.from_float(lam) - Fraction.from_float(tot_err)


def frac_floor_dec(q, digits=8):
    """Conservative decimal string <= exact Fraction q (rounded toward -infinity)."""
    scale = 10 ** digits
    n = q.numerator * scale
    d = q.denominator
    k = n // d  # exact floor division in Python!
    sign = "-" if k < 0 else ""
    ak = -k if k < 0 else k
    ip, fp = divmod(ak, scale)
    s = f"{sign}{ip}.{fp:0{digits}d}"
    check(Fraction(s) <= q, "frac_floor_dec rounding invariant violated")
    return s


def frac_ceil_dec(q, digits=8):
    """Conservative decimal string >= exact Fraction q (rounded toward +infinity)."""
    scale = 10 ** digits
    n = q.numerator * scale
    d = q.denominator
    k = -((-n) // d)  # exact ceil division!
    sign = "-" if k < 0 else ""
    ak = -k if k < 0 else k
    ip, fp = divmod(ak, scale)
    s = f"{sign}{ip}.{fp:0{digits}d}"
    check(Fraction(s) >= q, "frac_ceil_dec rounding invariant violated")
    return s


QN_LOC = [(0, 0), (1, 0), (0, 1), (1, 1)]
OPS_SPARSE = {
    "I":    [(0, 0, 1.0), (1, 1, 1.0), (2, 2, 1.0), (3, 3, 1.0)],
    "P":    [(0, 0, 1.0), (1, 1, -1.0), (2, 2, -1.0), (3, 3, 1.0)],
    "nd":   [(3, 3, 1.0)],
    "cpuP": [(1, 0, 1.0), (3, 2, -1.0)],
    "Pcu":  [(0, 1, 1.0), (2, 3, -1.0)],
    "cpdP": [(2, 0, 1.0), (3, 1, 1.0)],
    "Pcd":  [(0, 2, 1.0), (1, 3, 1.0)],
    "cu":   [(0, 1, 1.0), (2, 3, 1.0)],
    "cpu":  [(1, 0, 1.0), (3, 2, 1.0)],
    "cd":   [(0, 2, 1.0), (1, 3, -1.0)],
    "cpd":  [(2, 0, 1.0), (3, 1, -1.0)],
}


def build_sparse_mpo(n_sites, bonds, U_val):
    adj_right = [[] for _ in range(n_sites)]
    for a, b in bonds:
        check(a < b, "bond must satisfy a < b")
        adj_right[a].append(b)
    cut_states = []
    for k in range(n_sites + 1):
        if k == 0:
            st = ["I"]
        elif k == n_sites:
            st = ["D"]
        else:
            st = ["I", "D"]
            for a in range(k):
                if adj_right[a] and max(adj_right[a]) >= k:
                    st.extend([("cpu", a), ("cu", a), ("cpd", a), ("cd", a)])
        cut_states.append(st)
    mpo = []
    for k in range(n_sites):
        Lmap = {s: idx for idx, s in enumerate(cut_states[k])}
        Rmap = {s: idx for idx, s in enumerate(cut_states[k + 1])}
        trans = []
        if "I" in Lmap and "I" in Rmap:
            trans.append((Lmap["I"], Rmap["I"], "I", 1.0))
        if "D" in Lmap and "D" in Rmap:
            trans.append((Lmap["D"], Rmap["D"], "I", 1.0))
        if "I" in Lmap and "D" in Rmap and U_val != 0.0:
            trans.append((Lmap["I"], Rmap["D"], "nd", float(U_val)))
        if adj_right[k]:
            trans.append((Lmap["I"], Rmap[("cpu", k)], "cpuP", -1.0))
            trans.append((Lmap["I"], Rmap[("cu", k)],  "Pcu",  -1.0))
            trans.append((Lmap["I"], Rmap[("cpd", k)], "cpdP", -1.0))
            trans.append((Lmap["I"], Rmap[("cd", k)],  "Pcd",  -1.0))
        for s in cut_states[k]:
            if isinstance(s, tuple):
                kind, a = s
                wL = Lmap[s]
                if k in adj_right[a]:
                    close_op = {"cpu": "cu", "cu": "cpu", "cpd": "cd", "cd": "cpd"}[kind]
                    trans.append((wL, Rmap["D"], close_op, 1.0))
                if s in Rmap:
                    trans.append((wL, Rmap[s], "P", 1.0))
        mpo.append(trans)
    return mpo


def lanczos_ground_f32(matvec, x0, n_iter=4):
    n = x0.shape[0]
    m = min(n_iter, n)
    V = np.empty((m, n), dtype=np.float32)
    alphas = np.zeros(m, dtype=np.float64)
    betas = np.zeros(max(m - 1, 0), dtype=np.float64)
    v = x0.astype(np.float32, copy=True)
    nrm = float(np.linalg.norm(v))
    if nrm < 1e-12:
        return 0.0, v
    v /= np.float32(nrm)
    V[0] = v
    k_eff = 1
    for j in range(m):
        w = matvec(V[j])
        a = float(np.dot(V[j], w))
        alphas[j] = a
        w -= np.float32(a) * V[j]
        if j > 0:
            w -= np.float32(betas[j - 1]) * V[j - 1]
        for i in range(j + 1):
            c = float(np.dot(V[i], w))
            w -= np.float32(c) * V[i]
        if j + 1 < m:
            b = float(np.linalg.norm(w))
            if b < 1e-6:
                break
            betas[j] = b
            V[j + 1] = w / np.float32(b)
            k_eff = j + 2
    T = np.diag(alphas[:k_eff])
    if k_eff > 1:
        T += np.diag(betas[:k_eff - 1], 1) + np.diag(betas[:k_eff - 1], -1)
    ev, ec = np.linalg.eigh(T)
    y = ec[:, 0].astype(np.float32) @ V[:k_eff]
    y /= np.float32(max(float(np.linalg.norm(y)), 1e-12))
    return float(ev[0]), y


def build_L_mix_f32(L_prev, B_k, A_k, trans_k):
    by_qLs_k = {}
    for (qL, s, qR), M in A_k.items(): by_qLs_k.setdefault((qL, s), []).append((qR, M))
    by_qLs_b = {}
    for (qL, s, qR), M in B_k.items(): by_qLs_b.setdefault((qL, s), []).append((qR, M))
    by_wL = {}
    for wL, wR, op, cf in trans_k:
        for so, si, v in OPS_SPARSE[op]:
            by_wL.setdefault(wL, []).append((wR, so, si, np.float32(cf * v)))
    L_next = {}
    for (qbL, qkL, wL), Lmat in L_prev.items():
        tl = by_wL.get(wL)
        if not tl: continue
        for wR, so, si, val in tl:
            kl = by_qLs_k.get((qkL, si)); bl = by_qLs_b.get((qbL, so))
            if not kl or not bl: continue
            for qkR, Ak in kl:
                tmp = Lmat @ Ak
                for qbR, Ab in bl:
                    key = (qbR, qkR, wR)
                    c = val * (Ab.T @ tmp)
                    if key in L_next: L_next[key] += c
                    else: L_next[key] = c
    return L_next


def build_R_mix_f32(R_next, B_k, A_k, trans_k):
    by_qRs_k = {}
    for (qL, s, qR), M in A_k.items(): by_qRs_k.setdefault((qR, s), []).append((qL, M))
    by_qRs_b = {}
    for (qL, s, qR), M in B_k.items(): by_qRs_b.setdefault((qR, s), []).append((qL, M))
    by_wR = {}
    for wL, wR, op, cf in trans_k:
        for so, si, v in OPS_SPARSE[op]:
            by_wR.setdefault(wR, []).append((wL, so, si, np.float32(cf * v)))
    R_prev = {}
    for (qbR, qkR, wR), Rmat in R_next.items():
        tl = by_wR.get(wR)
        if not tl: continue
        for wL, so, si, val in tl:
            kl = by_qRs_k.get((qkR, si)); bl = by_qRs_b.get((qbR, so))
            if not kl or not bl: continue
            for qkL, Ak in kl:
                tmp = Ak @ Rmat.T
                for qbL, Ab in bl:
                    key = (qbL, qkL, wL)
                    c = val * (Ab @ tmp.T)
                    if key in R_prev: R_prev[key] += c
                    else: R_prev[key] = c
    return R_prev


def optimize_2site_f32(k, L_k, R_kp1, A_k, A_kp1, trans_k, trans_kp1, chi_max, direction, n_lanczos=4):
    dL_map = {qb: M.shape[0] for (qb, qk, w), M in L_k.items() if qb == qk}
    dR_map = {qb: M.shape[0] for (qb, qk, w), M in R_kp1.items() if qb == qk}
    keys = []; offsets = []; shapes = []; tot = 0
    for qL, dL in sorted(dL_map.items()):
        for s1 in range(4):
            q1 = (qL[0] + QN_LOC[s1][0], qL[1] + QN_LOC[s1][1])
            for s2 in range(4):
                qR = (q1[0] + QN_LOC[s2][0], q1[1] + QN_LOC[s2][1])
                dR = dR_map.get(qR)
                if dR is not None:
                    keys.append((qL, s1, s2, qR)); offsets.append((tot, tot + dL * dR)); shapes.append((dL, dR)); tot += dL * dR
    key_to_idx = {ky: i for i, ky in enumerate(keys)}
    x0 = np.zeros(tot, dtype=np.float32)
    by_qM = {}
    for (qL, s1, qM), M1 in A_k.items(): by_qM.setdefault(qM, []).append((qL, s1, M1))
    for (qM, s2, qR), M2 in A_kp1.items():
        for qL, s1, M1 in by_qM.get(qM, ()):
            idx = key_to_idx.get((qL, s1, s2, qR))
            if idx is not None:
                a0, a1 = offsets[idx]; x0[a0:a1] += (M1 @ M2).ravel()
    nrm = float(np.linalg.norm(x0))
    if nrm < 1e-10:
        x0 = np.random.default_rng(1234 + k).standard_normal(tot).astype(np.float32); nrm = float(np.linalg.norm(x0))
    x0 /= np.float32(nrm)

    t1_by_wL = {}
    for wL, wM, op, cf in trans_k:
        for so, si, v in OPS_SPARSE[op]: t1_by_wL.setdefault(wL, []).append((wM, so, si, np.float32(cf * v)))
    t2_by_wM_s2i = {}
    for wM, wR, op, cf in trans_kp1:
        for so, si, v in OPS_SPARSE[op]: t2_by_wM_s2i.setdefault((wM, si), []).append((wR, so, np.float32(cf * v)))
    L_by_qk_wL = {}
    for (qbL, qkL, wL), Lmat in L_k.items():
        if wL in t1_by_wL: L_by_qk_wL.setdefault((qkL, wL), []).append((qbL, Lmat))
    R_by_qk_wR = {}
    for (qbR, qkR, wR), Rmat in R_kp1.items():
        R_by_qk_wR.setdefault((qkR, wR), []).append((qbR, np.ascontiguousarray(Rmat.T)))
    th_by_qk_s1i = {}
    for idx, (qL, s1, s2, qR) in enumerate(keys):
        th_by_qk_s1i.setdefault((qL, s1), []).append((idx, s2, qR))

    mid_to_id = {}; step1_plan = []; step2_plan = []
    for (qkL, wL), llist in L_by_qk_wL.items():
        for wM, s1o, s1i, val1 in t1_by_wL[wL]:
            tlist = th_by_qk_s1i.get((qkL, s1i))
            if not tlist: continue
            for qbL, Lmat in llist:
                Lm = Lmat if val1 == 1.0 else (val1 * Lmat)
                for idx, s2i, qkR in tlist:
                    t2 = t2_by_wM_s2i.get((wM, s2i))
                    if not t2: continue
                    mkey = (qbL, s1o, wM, s2i, qkR)
                    mid_id = mid_to_id.get(mkey)
                    if mid_id is None:
                        s2_loc = []
                        for wR, s2o, val2 in t2:
                            rlist = R_by_qk_wR.get((qkR, wR))
                            if not rlist: continue
                            for qbR, RmatT in rlist:
                                oidx = key_to_idx.get((qbL, s1o, s2o, qbR))
                                if oidx is not None:
                                    s2_loc.append((oidx, RmatT if val2 == 1.0 else (val2 * RmatT)))
                        if not s2_loc: continue
                        mid_id = len(mid_to_id); mid_to_id[mkey] = mid_id
                        for oidx, Rm in s2_loc: step2_plan.append((oidx, mid_id, Rm))
                    step1_plan.append((mid_id, Lm, idx))

    n_mid = len(mid_to_id); n_keys = len(keys)
    def matvec(x):
        views = [x[offsets[i][0]:offsets[i][1]].reshape(shapes[i]) for i in range(n_keys)]
        mids = [None] * n_mid
        for mid_id, Lm, idx in step1_plan:
            c = Lm @ views[idx]
            if mids[mid_id] is None: mids[mid_id] = c
            else: mids[mid_id] += c
        y = np.zeros(tot, dtype=np.float32)
        y_views = [y[offsets[i][0]:offsets[i][1]].reshape(shapes[i]) for i in range(n_keys)]
        for oidx, mid_id, Rm in step2_plan: y_views[oidx] += mids[mid_id] @ Rm
        return y

    e0, x_opt = lanczos_ground_f32(matvec, x0, n_iter=n_lanczos)

    blocks = {}
    for idx, (qL, s1, s2, qR) in enumerate(keys):
        qM = (qL[0] + QN_LOC[s1][0], qL[1] + QN_LOC[s1][1])
        blocks.setdefault(qM, []).append((qL, s1, s2, qR, x_opt[offsets[idx][0]:offsets[idx][1]].reshape(shapes[idx])))

    svds = {}; all_sv = []
    for qM, items in blocks.items():
        left_keys = sorted(set((qL, s1) for qL, s1, _, _, _ in items))
        right_keys = sorted(set((s2, qR) for _, _, s2, qR, _ in items))
        l_off = {}; l_tot = 0
        for qL, s1 in left_keys: d = dL_map[qL]; l_off[(qL, s1)] = (l_tot, l_tot + d); l_tot += d
        r_off = {}; r_tot = 0
        for s2, qR in right_keys: d = dR_map[qR]; r_off[(s2, qR)] = (r_tot, r_tot + d); r_tot += d
        mat = np.zeros((l_tot, r_tot), dtype=np.float32)
        for qL, s1, s2, qR, M in items:
            a0, a1 = l_off[(qL, s1)]; b0, b1 = r_off[(s2, qR)]; mat[a0:a1, b0:b1] = M
        U, S, Vt = np.linalg.svd(mat, full_matrices=False)
        svds[qM] = (U, S, Vt, left_keys, right_keys, l_off, r_off)
        for i, sv in enumerate(S): all_sv.append((float(sv), qM, i))

    all_sv.sort(key=lambda t: t[0], reverse=True)
    keep_counts = {}
    for sv, qM, _ in all_sv[:chi_max]:
        if sv > 1e-7: keep_counts[qM] = keep_counts.get(qM, 0) + 1
    if not keep_counts:
        _, qM0, _ = all_sv[0]; keep_counts[qM0] = 1
    norm2 = sum(float(np.sum(svds[qM][1][:kc].astype(np.float64) ** 2)) for qM, kc in keep_counts.items())
    inv_norm = np.float32(1.0 / math.sqrt(norm2))

    A_k_new = {}; A_kp1_new = {}
    for qM, kc in keep_counts.items():
        U, S, Vt, left_keys, right_keys, l_off, r_off = svds[qM]
        Uk = U[:, :kc]; Sk = S[:kc] * inv_norm; Vtk = Vt[:kc, :]
        if direction == "R":
            SVt = Sk[:, None] * Vtk
            for qL, s1 in left_keys: a0, a1 = l_off[(qL, s1)]; A_k_new[(qL, s1, qM)] = np.ascontiguousarray(Uk[a0:a1, :])
            for s2, qR in right_keys: b0, b1 = r_off[(s2, qR)]; A_kp1_new[(qM, s2, qR)] = np.ascontiguousarray(SVt[:, b0:b1])
        else:
            US = Uk * Sk[None, :]
            for qL, s1 in left_keys: a0, a1 = l_off[(qL, s1)]; A_k_new[(qL, s1, qM)] = np.ascontiguousarray(US[a0:a1, :])
            for s2, qR in right_keys: b0, b1 = r_off[(s2, qR)]; A_kp1_new[(qM, s2, qR)] = np.ascontiguousarray(Vtk[:, b0:b1])
    return e0, A_k_new, A_kp1_new


def optimize_1site_f32(k, L_k, R_kp1, A_k, A_next, trans_k, direction, n_lanczos=4):
    dL_map = {qb: M.shape[0] for (qb, qk, w), M in L_k.items() if qb == qk}
    dR_map = {qb: M.shape[0] for (qb, qk, w), M in R_kp1.items() if qb == qk}
    keys = []; offsets = []; shapes = []; tot = 0
    for qL, dL in sorted(dL_map.items()):
        for s in range(4):
            qR = (qL[0] + QN_LOC[s][0], qL[1] + QN_LOC[s][1])
            dR = dR_map.get(qR)
            if dR is not None:
                keys.append((qL, s, qR)); offsets.append((tot, tot + dL * dR)); shapes.append((dL, dR)); tot += dL * dR
    key_to_idx = {ky: i for i, ky in enumerate(keys)}
    x0 = np.zeros(tot, dtype=np.float32)
    for ky, M in A_k.items():
        idx = key_to_idx.get(ky)
        if idx is not None: a0, a1 = offsets[idx]; x0[a0:a1] = M.ravel()
    nrm = float(np.linalg.norm(x0))
    if nrm < 1e-10:
        x0 = np.random.default_rng(999 + k).standard_normal(tot).astype(np.float32); nrm = float(np.linalg.norm(x0))
    x0 /= np.float32(nrm)

    t_by_wL = {}
    for wL, wR, op, cf in trans_k:
        for so, si, v in OPS_SPARSE[op]: t_by_wL.setdefault(wL, []).append((wR, so, si, np.float32(cf * v)))
    L_by_qk_wL = {}
    for (qbL, qkL, wL), Lmat in L_k.items():
        if wL in t_by_wL: L_by_qk_wL.setdefault((qkL, wL), []).append((qbL, Lmat))
    R_by_qk_wR = {}
    for (qbR, qkR, wR), Rmat in R_kp1.items():
        R_by_qk_wR.setdefault((qkR, wR), []).append((qbR, np.ascontiguousarray(Rmat.T)))
    a_by_qk_si = {}
    for idx, (qL, s, qR) in enumerate(keys): a_by_qk_si.setdefault((qL, s), []).append((idx, qR))

    mid_to_id = {}; step1_plan = []; step2_plan = []
    for (qkL, wL), llist in L_by_qk_wL.items():
        for wR, so, si, val in t_by_wL[wL]:
            alist = a_by_qk_si.get((qkL, si))
            if not alist: continue
            for qbL, Lmat in llist:
                Lm = Lmat if val == 1.0 else (val * Lmat)
                for idx, qkR in alist:
                    rlist = R_by_qk_wR.get((qkR, wR))
                    if not rlist: continue
                    mkey = (qbL, so, wR, qkR)
                    mid_id = mid_to_id.get(mkey)
                    if mid_id is None:
                        s2_loc = []
                        for qbR, RmatT in rlist:
                            oidx = key_to_idx.get((qbL, so, qbR))
                            if oidx is not None: s2_loc.append((oidx, RmatT))
                        if not s2_loc: continue
                        mid_id = len(mid_to_id); mid_to_id[mkey] = mid_id
                        for oidx, Rm in s2_loc: step2_plan.append((oidx, mid_id, Rm))
                    step1_plan.append((mid_id, Lm, idx))

    n_mid = len(mid_to_id); n_keys = len(keys)
    def matvec(x):
        views = [x[offsets[i][0]:offsets[i][1]].reshape(shapes[i]) for i in range(n_keys)]
        mids = [None] * n_mid
        for mid_id, Lm, idx in step1_plan:
            c = Lm @ views[idx]
            if mids[mid_id] is None: mids[mid_id] = c
            else: mids[mid_id] += c
        y = np.zeros(tot, dtype=np.float32)
        y_views = [y[offsets[i][0]:offsets[i][1]].reshape(shapes[i]) for i in range(n_keys)]
        for oidx, mid_id, Rm in step2_plan: y_views[oidx] += mids[mid_id] @ Rm
        return y

    e0, x_opt = lanczos_ground_f32(matvec, x0, n_iter=n_lanczos)

    if direction == "R":
        by_qR = {}
        for idx, (qL, s, qR) in enumerate(keys):
            by_qR.setdefault(qR, []).append((qL, s, x_opt[offsets[idx][0]:offsets[idx][1]].reshape(shapes[idx])))
        A_k_new = {}; R_mats = {}
        for qR, items in by_qR.items():
            dR = dR_map[qR]; offs = []; r_tot = 0
            for qL, s, M in items: offs.append((r_tot, r_tot + M.shape[0])); r_tot += M.shape[0]
            mat = np.zeros((r_tot, dR), dtype=np.float32)
            for (qL, s, M), (a0, a1) in zip(items, offs): mat[a0:a1, :] = M
            Q, R = np.linalg.qr(mat, mode="reduced")
            R_mats[qR] = R
            for (qL, s, M), (a0, a1) in zip(items, offs): A_k_new[(qL, s, qR)] = np.ascontiguousarray(Q[a0:a1, :])
        A_next_new = {k2: R_mats[k2[0]] @ M2 for k2, M2 in A_next.items() if k2[0] in R_mats}
        return e0, A_k_new, A_next_new
    else:
        by_qL = {}
        for idx, (qL, s, qR) in enumerate(keys):
            by_qL.setdefault(qL, []).append((s, qR, x_opt[offsets[idx][0]:offsets[idx][1]].reshape(shapes[idx])))
        A_k_new = {}; L_mats = {}
        for qL, items in by_qL.items():
            dL = dL_map[qL]; offs = []; c_tot = 0
            for s, qR, M in items: offs.append((c_tot, c_tot + M.shape[1])); c_tot += M.shape[1]
            mat = np.zeros((dL, c_tot), dtype=np.float32)
            for (s, qR, M), (b0, b1) in zip(items, offs): mat[:, b0:b1] = M
            Qt, Rt = np.linalg.qr(mat.T, mode="reduced")
            L_mats[qL] = Rt.T; Q = Qt.T
            for (s, qR, M), (b0, b1) in zip(items, offs): A_k_new[(qL, s, qR)] = np.ascontiguousarray(Q[:, b0:b1])
        A_next_new = {k0: M0 @ L_mats[k0[2]] for k0, M0 in A_next.items() if k0[2] in L_mats}
        return e0, A_k_new, A_next_new


def fit_mpo_times_mps_f32(mps_src, mpo, n_up, n_dn, chi_fit, n_sweeps=1):
    n_sites = len(mps_src)
    phi = [{ky: M.copy() for ky, M in A.items()} for A in mps_src]
    src_2s = []
    for k in range(n_sites - 1):
        by_qM = {}
        for (qL, s1, qM), M1 in mps_src[k].items(): by_qM.setdefault(qM, []).append((qL, s1, M1))
        th = {}
        for (qM, s2, qR), M2 in mps_src[k + 1].items():
            for qL, s1, M1 in by_qM.get(qM, ()):
                ky = (qL, s1, s2, qR); c = M1 @ M2
                if ky in th: th[ky] += c
                else: th[ky] = c
        src_2s.append(th)
    t1_list = []; t2_list = []
    for k in range(n_sites):
        d1 = {}; d2 = {}
        for wL, wR, op, cf in mpo[k]:
            for so, si, v in OPS_SPARSE[op]:
                d1.setdefault(wL, []).append((wR, so, si, np.float32(cf * v)))
                d2.setdefault((wL, si), []).append((wR, so, np.float32(cf * v)))
        t1_list.append(d1); t2_list.append(d2)

    L_w = [None] * (n_sites + 1); R_w = [None] * (n_sites + 1)
    L_w[0] = {((0, 0), (0, 0), 0): np.ones((1, 1), dtype=np.float32)}
    R_w[n_sites] = {((n_up, n_dn), (n_up, n_dn), 0): np.ones((1, 1), dtype=np.float32)}
    for k in range(n_sites - 1, -1, -1):
        R_w[k] = build_R_mix_f32(R_w[k + 1], phi[k], mps_src[k], mpo[k])

    def update_bond(k, direction):
        th_src = src_2s[k]; L_k = L_w[k]; R_kp2 = R_w[k + 2]
        t1_by_wL = t1_list[k]; t2_by_wM_s2i = t2_list[k + 1]
        th_by_qk_s1i = {}
        for (qkL, s1i, s2i, qkR), M in th_src.items():
            th_by_qk_s1i.setdefault((qkL, s1i), []).append((s2i, qkR, M))
        mids = {}
        for (qbL, qkL, wL), Lmat in L_k.items():
            t1 = t1_by_wL.get(wL)
            if not t1: continue
            for wM, s1o, s1i, val1 in t1:
                tlist = th_by_qk_s1i.get((qkL, s1i))
                if not tlist: continue
                Lm = Lmat if val1 == 1.0 else (val1 * Lmat)
                for s2i, qkR, M in tlist:
                    if (wM, s2i) not in t2_by_wM_s2i: continue
                    mk = (qbL, s1o, wM, s2i, qkR); c = Lm @ M
                    if mk in mids: mids[mk] += c
                    else: mids[mk] = c
        R_by_qk_wR = {}
        for (qbR, qkR, wR), Rmat in R_kp2.items():
            R_by_qk_wR.setdefault((qkR, wR), []).append((qbR, np.ascontiguousarray(Rmat.T)))
        out = {}
        for (qbL, s1o, wM, s2i, qkR), Mid in mids.items():
            for wR, s2o, val2 in t2_by_wM_s2i[(wM, s2i)]:
                rlist = R_by_qk_wR.get((qkR, wR))
                if not rlist: continue
                for qbR, RmT in rlist:
                    ky = (qbL, s1o, s2o, qbR)
                    c = (val2 * (Mid @ RmT)) if val2 != 1.0 else (Mid @ RmT)
                    if ky in out: out[ky] += c
                    else: out[ky] = c
        blocks = {}
        for (qL, s1, s2, qR), M in out.items():
            qM = (qL[0] + QN_LOC[s1][0], qL[1] + QN_LOC[s1][1])
            blocks.setdefault(qM, []).append((qL, s1, s2, qR, M))
        svds = {}; all_sv = []
        for qM, items in blocks.items():
            dL_loc = {qL: M.shape[0] for qL, _, _, _, M in items}
            dR_loc = {qR: M.shape[1] for _, _, _, qR, M in items}
            l_keys = sorted(set((qL, s1) for qL, s1, _, _, _ in items))
            r_keys = sorted(set((s2, qR) for _, _, s2, qR, _ in items))
            l_off = {}; lt = 0
            for qL, s1 in l_keys: d = dL_loc[qL]; l_off[(qL, s1)] = (lt, lt + d); lt += d
            r_off = {}; rt = 0
            for s2, qR in r_keys: d = dR_loc[qR]; r_off[(s2, qR)] = (rt, rt + d); rt += d
            mat = np.zeros((lt, rt), dtype=np.float32)
            for qL, s1, s2, qR, M in items:
                a0, a1 = l_off[(qL, s1)]; b0, b1 = r_off[(s2, qR)]; mat[a0:a1, b0:b1] = M
            U, S, Vt = np.linalg.svd(mat, full_matrices=False)
            svds[qM] = (U, S, Vt, l_keys, r_keys, l_off, r_off)
            for i, sv in enumerate(S): all_sv.append((float(sv), qM, i))
        all_sv.sort(key=lambda t: t[0], reverse=True)
        keep = {}
        for sv, qM, _ in all_sv[:chi_fit]:
            if sv > 1e-7: keep[qM] = keep.get(qM, 0) + 1
        if not keep:
            _, qM0, _ = all_sv[0]; keep[qM0] = 1
        nrm2 = sum(float(np.sum(svds[qM][1][:kc].astype(np.float64) ** 2)) for qM, kc in keep.items())
        inv_n = np.float32(1.0 / math.sqrt(max(nrm2, 1e-30)))
        Ak_n = {}; Akp1_n = {}
        for qM, kc in keep.items():
            U, S, Vt, l_keys, r_keys, l_off, r_off = svds[qM]
            Uk = U[:, :kc]; Sk = S[:kc] * inv_n; Vtk = Vt[:kc, :]
            if direction == "R":
                SVt = Sk[:, None] * Vtk
                for qL, s1 in l_keys: a0, a1 = l_off[(qL, s1)]; Ak_n[(qL, s1, qM)] = np.ascontiguousarray(Uk[a0:a1, :])
                for s2, qR in r_keys: b0, b1 = r_off[(s2, qR)]; Akp1_n[(qM, s2, qR)] = np.ascontiguousarray(SVt[:, b0:b1])
            else:
                US = Uk * Sk[None, :]
                for qL, s1 in l_keys: a0, a1 = l_off[(qL, s1)]; Ak_n[(qL, s1, qM)] = np.ascontiguousarray(US[a0:a1, :])
                for s2, qR in r_keys: b0, b1 = r_off[(s2, qR)]; Akp1_n[(qM, s2, qR)] = np.ascontiguousarray(Vtk[:, b0:b1])
        phi[k] = Ak_n; phi[k + 1] = Akp1_n

    for _ in range(n_sweeps):
        for k in range(n_sites - 1):
            update_bond(k, "R")
            L_w[k + 1] = build_L_mix_f32(L_w[k], phi[k], mps_src[k], mpo[k])
        for k in range(n_sites - 2, -1, -1):
            update_bond(k, "L")
            R_w[k + 1] = build_R_mix_f32(R_w[k + 2], phi[k + 1], mps_src[k + 1], mpo[k + 1])
    return phi


def right_iso_norm_rigorous(A_k, k_idx):
    """Implementation-independent upper bound on max_{qL} ||M_{k,qL}||_2 (zero eigvalsh trust)."""
    by_qL = {}
    for (qL, s, qR), M in A_k.items():
        by_qL.setdefault(qL, []).append(M)
    mx = 0.0
    for qL, ms in by_qL.items():
        dL = ms[0].shape[0]
        c_tot = sum(M.shape[1] for M in ms)
        M_mat = np.concatenate(ms, axis=1)
        m_fn = frob_upper(M_mat)
        if k_idx == 0 and dL == 1:
            mx = max(mx, m_fn)
        else:
            gm = gam(c_tot)
            G = M_mat @ M_mat.T
            e_gemm = gm * m_fn * m_fn + dL * c_tot * ETA_SUB
            diff_fn = frob_upper(G - np.eye(dL, dtype=np.float64))
            eps_iso = (diff_fn + e_gemm) * (1.0 + 16.0 * U_EPS)
            mx = max(mx, math.sqrt(1.0 + eps_iso) * (1.0 + 4.0 * U_EPS))
    return mx


def right_canonicalize_f64(mps_f64):
    n_sites = len(mps_f64)
    mps = [{ky: M.copy() for ky, M in A.items()} for A in mps_f64]
    for k in range(n_sites - 1, 0, -1):
        by_qL = {}
        for (qL, s, qR), M in mps[k].items(): by_qL.setdefault(qL, []).append((s, qR, M))
        new_Ak = {}; L_mats = {}
        for qL, items in by_qL.items():
            dL = items[0][2].shape[0]; offs = []; c_tot = 0
            for s, qR, M in items: offs.append((c_tot, c_tot + M.shape[1])); c_tot += M.shape[1]
            mat = np.zeros((dL, c_tot), dtype=np.float64)
            for (s, qR, M), (b0, b1) in zip(items, offs): mat[:, b0:b1] = M
            Qt, Rt = np.linalg.qr(mat.T, mode="reduced")
            L_mats[qL] = Rt.T; Q = Qt.T
            for (s, qR, M), (b0, b1) in zip(items, offs): new_Ak[(qL, s, qR)] = np.ascontiguousarray(Q[:, b0:b1])
        mps[k] = new_Ak
        mps[k - 1] = {ky: M0 @ L_mats[ky[2]] for ky, M0 in mps[k - 1].items() if ky[2] in L_mats}
    nrm2 = sum(float(np.sum(M * M)) for M in mps[0].values())
    inv = 1.0 / math.sqrt(nrm2)
    mps[0] = {ky: M * inv for ky, M in mps[0].items()}
    return mps


def precompute_mps_cert_norms(mps_f64, n_up, n_dn):
    n_sites = len(mps_f64)
    for k in range(n_sites):
        for (qL, s, qR), M in mps_f64[k].items():
            check(qR == (qL[0] + QN_LOC[s][0], qL[1] + QN_LOC[s][1]), "MPS QN conservation mismatch")
            if k == 0:
                check(qL == (0, 0) and M.shape[0] == 1, "MPS left boundary QN mismatch")
            if k == n_sites - 1:
                check(qR == (n_up, n_dn) and M.shape[1] == 1, "MPS right boundary QN mismatch")
    n_iso = [right_iso_norm_rigorous(mps_f64[k], k) for k in range(n_sites)]
    f_blk = [{ky: frob_upper(M) for ky, M in mps_f64[k].items()} for k in range(n_sites)]
    return n_iso, f_blk


def certify_pair_higham(bra_f64, n_bra, fb_bra, ket_f64, n_ket, fb_ket, mpo_tor, n_up, n_dn):
    n_sites = len(bra_f64)
    R_n = {((n_up, n_dn), (n_up, n_dn)): np.ones((1, 1), dtype=np.float64)}
    d_n = 0.0
    for k in range(n_sites - 1, -1, -1):
        by_qRs_k = {}; by_qRs_b = {}
        fk = fb_ket[k]; fb = fb_bra[k]
        for ky, M in ket_f64[k].items(): by_qRs_k.setdefault((ky[2], ky[1]), []).append((ky[0], M, fk[ky]))
        for ky, M in bra_f64[k].items(): by_qRs_b.setdefault((ky[2], ky[1]), []).append((ky[0], M, fb[ky]))
        R_prev = {}; loc_err = 0.0; n_loc = 0
        for (qbR, qkR), Rmat in R_n.items():
            r_fn = frob_upper(Rmat)
            for s in range(4):
                kl = by_qRs_k.get((qkR, s)); bl = by_qRs_b.get((qbR, s))
                if not kl or not bl: continue
                for qkL, Ak, ak_fn in kl:
                    d1 = Ak.shape[1]; g1 = gam(d1)
                    tmp = Ak @ Rmat.T
                    e_tmp = g1 * ak_fn * r_fn + math.sqrt(tmp.size) * d1 * ETA_SUB
                    for qbL, Ab, ab_fn in bl:
                        d2 = Ab.shape[1]; g2 = gam(d2)
                        c = Ab @ tmp.T
                        e_c = ab_fn * e_tmp + g2 * ab_fn * (ak_fn * r_fn + e_tmp) + math.sqrt(c.size) * d2 * ETA_SUB
                        ky = (qbL, qkL)
                        if ky in R_prev:
                            R_prev[ky] = R_prev[ky] + c
                            loc_err += e_c + U_EPS * frob_upper(R_prev[ky])
                            n_loc += 2
                        else:
                            R_prev[ky] = c
                            loc_err += e_c
                            n_loc += 1
        R_n = R_prev
        d_n = (n_bra[k] * n_ket[k] * d_n + loc_err / (1.0 - gam(n_loc + 4))) * (1.0 + 32.0 * U_EPS)
    Sm = float(R_n.get(((0, 0), (0, 0)), np.zeros((1, 1)))[0, 0])
    Sr = float(d_n)

    R = {((n_up, n_dn), (n_up, n_dn), 0): np.ones((1, 1), dtype=np.float64)}
    delta_w = {0: 0.0}
    for k in range(n_sites - 1, -1, -1):
        by_qRs_k = {}; by_qRs_b = {}
        fk = fb_ket[k]; fb = fb_bra[k]
        for ky, M in ket_f64[k].items(): by_qRs_k.setdefault((ky[2], ky[1]), []).append((ky[0], M, fk[ky]))
        for ky, M in bra_f64[k].items(): by_qRs_b.setdefault((ky[2], ky[1]), []).append((ky[0], M, fb[ky]))
        by_wR = {}
        for wL, wR, op, cf in mpo_tor[k]:
            for so, si, v in OPS_SPARSE[op]:
                by_wR.setdefault(wR, []).append((wL, so, si, float(cf * v)))

        prop_w = {}; cnt_p = {}
        nb_nk = n_bra[k] * n_ket[k]
        for wL, wR, op, cf in mpo_tor[k]:
            dw = delta_w.get(wR, 0.0)
            if dw != 0.0:
                prop_w[wL] = prop_w.get(wL, 0.0) + abs(float(cf)) * nb_nk * dw
                cnt_p[wL] = cnt_p.get(wL, 0) + 1

        R_prev = {}; loc_w = {}; cnt_l = {}
        for (qbR, qkR, wR), Rmat in R.items():
            tl = by_wR.get(wR)
            if not tl: continue
            r_fn = frob_upper(Rmat)
            tmp_cache = {}
            for wL, so, si, val in tl:
                kl = by_qRs_k.get((qkR, si)); bl = by_qRs_b.get((qbR, so))
                if not kl or not bl: continue
                tlist = tmp_cache.get(si)
                if tlist is None:
                    tlist = []
                    for qkL, Ak, ak_fn in kl:
                        d1 = Ak.shape[1]; g1 = gam(d1)
                        tmp = Ak @ Rmat.T
                        e_tmp = g1 * ak_fn * r_fn + math.sqrt(tmp.size) * d1 * ETA_SUB
                        tlist.append((qkL, ak_fn, np.ascontiguousarray(tmp.T), e_tmp))
                    tmp_cache[si] = tlist
                for qkL, ak_fn, tmpT, e_tmp in tlist:
                    for qbL, Ab, ab_fn in bl:
                        d2 = Ab.shape[1]; g2 = gam(d2)
                        c_raw = Ab @ tmpT
                        e_raw = ab_fn * e_tmp + g2 * ab_fn * (ak_fn * r_fn + e_tmp) + math.sqrt(c_raw.size) * d2 * ETA_SUB
                        c = val * c_raw if val != 1.0 else c_raw
                        e_c = (abs(val) * e_raw + U_EPS * frob_upper(c)) if val != 1.0 else e_raw
                        ky = (qbL, qkL, wL)
                        if ky in R_prev:
                            R_prev[ky] = R_prev[ky] + c
                            loc_w[wL] = loc_w.get(wL, 0.0) + e_c + U_EPS * frob_upper(R_prev[ky])
                            cnt_l[wL] = cnt_l.get(wL, 0) + 2
                        else:
                            R_prev[ky] = c
                            loc_w[wL] = loc_w.get(wL, 0.0) + e_c
                            cnt_l[wL] = cnt_l.get(wL, 0) + 1
        R = R_prev
        delta_w = {}
        for w in set(prop_w) | set(loc_w):
            v = (prop_w.get(w, 0.0) / (1.0 - gam(cnt_p.get(w, 0) + 4))
                 + loc_w.get(w, 0.0) / (1.0 - gam(cnt_l.get(w, 0) + 4)))
            delta_w[w] = v * (1.0 + 32.0 * U_EPS)
    Hm = float(R.get(((0, 0), (0, 0), 0), np.zeros((1, 1)))[0, 0])
    Hr = float(delta_w.get(0, 0.0))
    return Sm, Sr, Hm, Hr



def matrices():
 I=np.eye(4,dtype=np.int64);P=np.diag([1,-1,-1,1]);D=np.diag([0,0,0,1])
 c=[]
 for sig in [0,1]:
  a=np.zeros((4,4),np.int64)
  for j in range(4):
   if j>>sig&1:a[j^(1<<sig),j]=(-1)**((j&((1<<sig)-1)).bit_count())
  c.append(a)
 Cu,Cd=c
 expected=dict(I=I,P=P,nd=D,cpuP=Cu.T@P,Pcu=P@Cu,cpdP=Cd.T@P,Pcd=P@Cd,cu=Cu,cpu=Cu.T,cd=Cd,cpd=Cd.T)
 assert set(expected)==set(orig.OPS_SPARSE)
 for name,m in expected.items():
  a=np.zeros((4,4),np.int64)
  for i,j,v in orig.OPS_SPARSE[name]:
   assert int(v)==v;a[i,j]+=int(v)
  assert np.array_equal(m,a),name
  # Every local transition is a partial signed permutation, operator norm exactly one.
  assert max(abs(a).sum(0))==max(abs(a).sum(1))==1
 return expected

def path_terms(mpo):
 states={0:Counter({():1})}
 for t in mpo:
  nxt=defaultdict(Counter)
  for l,r,op,c in t:
   assert int(c)==c
   for k,v in states.get(l,{}).items():nxt[r][k+(op,)]+=int(c)*v
  states=nxt
 assert set(states)=={0}
 return states[0]

def expected_terms(n,bonds,U):
 out=Counter()
 for i in range(n):
  if U: s=['I']*n;s[i]='nd';out[tuple(s)]+=U
 for i,j in bonds:
  for x,y in [('cpuP','cu'),('Pcu','cpu'),('cpdP','cd'),('Pcd','cpd')]:
   s=['I']*n;s[i]=x;s[j]=y
   for k in range(i+1,j):s[k]='P'
   out[tuple(s)]-=1
 return out

def check_torus():
 coords=[(x,y) for x in range(8) for y in (0,7,1,6,2,5,3,4)]
 # Independent all-pairs definition, not the original +x/+y construction.
 bonds=[];cyl=[];wrap=[]
 for i,a in enumerate(coords):
  for j,b in enumerate(coords[:i]):
   dx=min(abs(a[0]-b[0]),8-abs(a[0]-b[0]));dy=min(abs(a[1]-b[1]),8-abs(a[1]-b[1]))
   if dx+dy==1:
    bonds.append((j,i))
    if abs(a[0]-b[0])==7:wrap.append((j,i))
    else:cyl.append((j,i))
 assert len(bonds)==128 and len(cyl)==120 and len(wrap)==8
 deg=Counter(k for b in bonds for k in b);assert all(deg[i]==4 for i in range(64))
 for label,bs,U in [('torus',bonds,8),('cylinder',cyl,8),('wrap',wrap,0)]:
  actual=path_terms(orig.build_sparse_mpo(64,bs,float(U)))
  expected=expected_terms(64,bs,U);assert actual==expected
  print(label,'bonds',len(bs),'operator products',len(actual),'PASS exact JW/CAR path equality')
 return bonds

def make_mps(n,nu,nd,seed):
 rng=np.random.default_rng(seed)
 # Construct all reachable charges with finite explicit dyadic tensor entries.
 qset=[]
 for k in range(n+1):
  qset.append({(u,d) for u in range(k+1) for d in range(k+1) if 0<=nu-u<=n-k and 0<=nd-d<=n-k})
 dims=[{q:(1 if k in (0,n) else int(rng.integers(1,4))) for q in sorted(qset[k])} for k in range(n+1)]
 out=[]
 for k in range(n):
  a={}
  for q in sorted(qset[k]):
   for s,(u,d) in enumerate(orig.QN_LOC):
    r=q[0]+u,q[1]+d
    if r in qset[k+1]:
     a[q,s,r]=(rng.integers(-5,6,size=(dims[k][q],dims[k+1][r])).astype(float)/8 if seed%3==0 else rng.uniform(-0.8,0.8,size=(dims[k][q],dims[k+1][r])))
  out.append(a)
 return out

def amplitudes(mps,nu,nd):
 n=len(mps);out={}
 for s in product(range(4),repeat=n):
  if sum(j&1 for j in s)!=nu or sum((j>>1)&1 for j in s)!=nd:continue
  q=(0,0);row=[F(1)]
  for k,j in enumerate(s):
   v=orig.QN_LOC[j];r=q[0]+v[0],q[1]+v[1];A=mps[k].get((q,j,r))
   if A is None:row=[F(0)];break
   row=[sum((row[i]*F(float(A[i,l])) for i in range(len(row))),F(0)) for l in range(A.shape[1])];q=r
  assert len(row)==1;word=sum(j<<(2*k) for k,j in enumerate(s));out[word]=row[0]
 return out

def fock_pair(br,ke,bonds,U,n):
 S=sum((br[k]*v for k,v in ke.items()),F(0));H=F(0)
 for word,v in ke.items():
  H+=br[word]*v*U*sum((word>>(2*i)&3)==3 for i in range(n))
  for i,j in bonds:
   for spin in [0,1]:
    for dst,src in [(2*i+spin,2*j+spin),(2*j+spin,2*i+spin)]:
     if word>>src&1 and not word>>dst&1:
      between=(1<<max(dst,src))-(1<<(min(dst,src)+1))
      w=word^(1<<dst)^(1<<src)
      H-=(-1)**((word&between).bit_count())*br[w]*v
 return S,H

def check_small():
 n=4;bonds=[(0,1),(0,3),(1,2),(2,3)];mpo=orig.build_sparse_mpo(n,bonds,8.0)
 count=0;worst=F(0)
 for nu,nd in [(0,0),(1,2),(2,2),(4,3)]:
  for seed in range(3):
   A=make_mps(n,nu,nd,seed);B=make_mps(n,nu,nd,seed+37)
   for a,b in [(A,A),(B,B),(A,B)]:
    n1,f1=orig.precompute_mps_cert_norms(a,nu,nd);n2,f2=orig.precompute_mps_cert_norms(b,nu,nd)
    sm,sr,hm,hr=orig.certify_pair_higham(a,n1,f1,b,n2,f2,mpo,nu,nd)
    S,H=fock_pair(amplitudes(a,nu,nd),amplitudes(b,nu,nd),bonds,8,n)
    for center,radius,exact in [(sm,sr,S),(hm,hr,H)]:
     e=abs(F(center)-exact);r=F(radius);assert e<=r,(e,r,exact)
     if r:worst=max(worst,e/r)
    count+=1
 print('exact small Fock overlap/H pair tests',count,'max error/radius',float(worst),'PASS')

# Adapted only for trial generation from raidwaleed LTS #349888, Apache-2.0.
def train_baseline():
    Lx, Ly = 8, 8; n_sites = 64; n_up = 28; n_dn = 28
    y_seq = [0, 7, 1, 6, 2, 5, 3, 4]
    coords = [(x, y) for x in range(Lx) for y in y_seq]
    idx_of = {c: i for i, c in enumerate(coords)}

    bonds_cyl, bonds_tor, bonds_wrap = [], [], []
    for x in range(Lx):
        for y in range(Ly):
            a = idx_of[(x, y)]
            by = idx_of[(x, (y + 1) % Ly)]
            bonds_cyl.append((min(a, by), max(a, by)))
            bonds_tor.append((min(a, by), max(a, by)))
            bx = idx_of[((x + 1) % Lx, y)]
            bonds_tor.append((min(a, bx), max(a, bx)))
            if x + 1 < Lx:
                bonds_cyl.append((min(a, bx), max(a, bx)))
            else:
                bonds_wrap.append((min(a, bx), max(a, bx)))
    bonds_cyl = sorted(set(bonds_cyl))
    bonds_tor = sorted(set(bonds_tor))
    bonds_wrap = sorted(set(bonds_wrap))
    check(len(bonds_tor) == 128 and len(bonds_wrap) == 8 and len(bonds_cyl) == 120, "Torus bond count mismatch")

    mpo_cyl = build_sparse_mpo(n_sites, bonds_cyl, 8.0)
    mpo_tor = build_sparse_mpo(n_sites, bonds_tor, 8.0)
    mpo_wrap = build_sparse_mpo(n_sites, bonds_wrap, 0.0)

    # Anti-phase period-4 vertical stripe product state in exact (N_up=28, N_dn=28) sector
    holes = {(1, 0), (1, 2), (1, 4), (1, 6), (5, 1), (5, 3), (5, 5), (5, 7)}
    pat = [0 if (x, y) in holes else (1 if ((x + y + (1 if 1 < x < 5 else 0)) % 2 == 0) else 2) for x, y in coords]
    check(sum(1 for s in pat if s == 1) == n_up and sum(1 for s in pat if s == 2) == n_dn, "Initial particle count mismatch")
    mps = []; q = (0, 0)
    for k in range(n_sites):
        s = pat[k]
        qn = (q[0] + QN_LOC[s][0], q[1] + QN_LOC[s][1])
        mps.append({(q, s, qn): np.ones((1, 1), dtype=np.float32)})
        q = qn
    check(q == (n_up, n_dn), "Initial MPS quantum number mismatch")

    R_env = [None] * (n_sites + 1); L_env = [None] * (n_sites + 1)
    R_env[n_sites] = {((n_up, n_dn), (n_up, n_dn), 0): np.ones((1, 1), dtype=np.float32)}
    for k in range(n_sites - 1, -1, -1):
        R_env[k] = build_R_mix_f32(R_env[k + 1], mps[k], mps[k], mpo_cyl[k])
    L_env[0] = {((0, 0), (0, 0), 0): np.ones((1, 1), dtype=np.float32)}

    for chi in (96, 224, 416, 672, 1024):
        print("baseline sweep",chi,"elapsed",time.time()-START,flush=True)
        for k in range(n_sites - 1):
            _, mps[k], mps[k + 1] = optimize_2site_f32(
                k, L_env[k], R_env[k + 2], mps[k], mps[k + 1], mpo_cyl[k], mpo_cyl[k + 1], chi, "R", n_lanczos=4)
            L_env[k + 1] = build_L_mix_f32(L_env[k], mps[k], mps[k], mpo_cyl[k])
        for k in range(n_sites - 2, -1, -1):
            _, mps[k], mps[k + 1] = optimize_2site_f32(
                k, L_env[k], R_env[k + 2], mps[k], mps[k + 1], mpo_cyl[k], mpo_cyl[k + 1], chi, "L", n_lanczos=4)
            R_env[k + 1] = build_R_mix_f32(R_env[k + 2], mps[k + 1], mps[k + 1], mpo_cyl[k + 1])

    for k in range(n_sites - 1):
        _, mps[k], mps[k + 1] = optimize_1site_f32(
            k, L_env[k], R_env[k + 1], mps[k], mps[k + 1], mpo_cyl[k], "R", n_lanczos=4)
        L_env[k + 1] = build_L_mix_f32(L_env[k], mps[k], mps[k], mpo_cyl[k])
    for k in range(n_sites - 1, 0, -1):
        _, mps[k], mps[k - 1] = optimize_1site_f32(
            k, L_env[k], R_env[k + 1], mps[k], mps[k - 1], mpo_cyl[k], "L", n_lanczos=4)
        R_env[k] = build_R_mix_f32(R_env[k + 1], mps[k], mps[k], mpo_cyl[k])

    print("baseline cylinder polished", time.time()-START,flush=True)
    del L_env, R_env, mpo_cyl
    phi_wrap = fit_mpo_times_mps_f32(mps, mpo_wrap, n_up, n_dn, chi_fit=448, n_sweeps=1)
    del mpo_wrap

    print("baseline wrap fit ready",time.time()-START,flush=True)
    return mps,phi_wrap,mpo_tor,bonds_tor

def validate(mps):
 assert len(mps)==64 and all(mps)
 prev={(0,0):1};count=0;orphans=0
 for k,A in enumerate(mps):
  l={};r={}
  for (q,s,t),a in A.items():
   assert s in (0,1,2,3) and t==(q[0]+QN_LOC[s][0],q[1]+QN_LOC[s][1]) and np.all(np.isfinite(a))
   assert 0<=q[0]<=28 and 0<=q[1]<=28 and 0<=t[0]<=28 and 0<=t[1]<=28
   assert a.ndim==2 and min(a.shape)>0
   assert q not in l or l[q]==a.shape[0];l[q]=a.shape[0]
   assert t not in r or r[t]==a.shape[1];r[t]=a.shape[1]
   count+=1
  # Any unused charge labels are allowed, but active shared links must agree.
  assert all(prev[q]==l[q] for q in set(prev)&set(l))
  # Absent charge sectors are exact zero blocks on adjacent site, not incompatible dimensions.
  # Contracting only compatible paths equals zero-padding the missing blocks.
  orphans+=len(set(prev)^set(l))
  prev=r
 assert prev=={(28,28):1}
 if orphans:print('zero-padded orphan charge sectors',orphans,flush=True)
 return count
def canonical(mps):
 b=orig.right_canonicalize_f64([{ky:M.astype(np.float64) for ky,M in A.items()} for A in mps]);print('validated blocks',validate(b),flush=True);n,f=orig.precompute_mps_cert_norms(b,28,28);return b,n,f

def pair(a,b,mpo):
 t=time.time();x=orig.certify_pair_higham(*a,*b,mpo,28,28);print('pair',list(x),'s',time.time()-t,flush=True);return x

def enclosure(Pairs,ids,inflate=16):
 m=len(ids);S=np.zeros((m,m));H=np.zeros((m,m));Sr=np.zeros((m,m));Hr=np.zeros((m,m))
 for i,a in enumerate(ids):
  for j,b in enumerate(ids):
   s,sr,h,hr=Pairs[tuple(sorted((a,b)))];S[i,j]=s;H[i,j]=h;Sr[i,j]=sr;Hr[i,j]=hr
 if m==1:w=[F(1)]
 else:
  L=np.linalg.cholesky(S);Li=np.linalg.inv(L);_,v=np.linalg.eigh(Li@H@Li.T);c=Li.T@v[:,0];c/=np.linalg.norm(c);w=[F(float(x)).limit_denominator(100000) for x in c]
 dm=sum(w[i]*w[j]*F(float(S[i,j])) for i in range(m) for j in range(m))
 de=sum(abs(w[i]*w[j])*F(float(Sr[i,j])) for i in range(m) for j in range(m))*inflate
 nm=sum(w[i]*w[j]*F(float(H[i,j])) for i in range(m) for j in range(m))
 ne=sum(abs(w[i]*w[j])*F(float(Hr[i,j])) for i in range(m) for j in range(m))*inflate
 assert dm>de and nm+ne<0
 hi=(nm+ne)/(64*(dm+de));lo=(nm-ne)/(64*(dm-de))
 return dict(ids=ids,weights=list(map(str,w)),den_lo=str(dm-de),den_hi=str(dm+de),num_hi=str(nm+ne),raw_upper=str(hi),upper_decimal=orig.frac_ceil_dec(hi,8),trial_lower=str(lo),inflate=inflate,central=float(nm/(64*dm)))


def polish(mps,mpo,deadline=720):
 n=len(mps);R=[None]*(n+1);L=[None]*(n+1);R[n]={((28,28),(28,28),0):np.ones((1,1),dtype=np.float32)}
 for k in range(n-1,-1,-1):
  R[k]=build_R_mix_f32(R[k+1],mps[k],mps[k],mpo[k])
  if k%16==0:print('torus right env',k,'elapsed',time.time()-START,'RSS',rss(),flush=True)
 assert rss()<2400*1024
 L[0]={((0,0),(0,0),0):np.ones((1,1),dtype=np.float32)}
 for k in range(n-1):
  e,mps[k],mps[k+1]=optimize_1site_f32(k,L[k],R[k+1],mps[k],mps[k+1],mpo[k],"R",n_lanczos=4)
  L[k+1]=build_L_mix_f32(L[k],mps[k],mps[k],mpo[k]);R[k]=None
  if k%8==0:print('torus forward',k,'local E/site',e/64,'elapsed',time.time()-START,'RSS',rss(),flush=True)
 # Save a full forward pass before attempting reverse.
 for k in range(n-1,0,-1):
  e,mps[k],mps[k-1]=optimize_1site_f32(k,L[k],R[k+1],mps[k],mps[k-1],mpo[k],"L",n_lanczos=4)
  R[k]=build_R_mix_f32(R[k+1],mps[k],mps[k],mpo[k]);L[k+1]=None
  if k%8==0:print('torus reverse',k,'local E/site',e/64,'elapsed',time.time()-START,'RSS',rss(),flush=True)
 return mps


def forward1280(mps,mpo,chi=1280):
 n=len(mps);R=[None]*(n+1);L=[None]*(n+1);R[n]={((28,28),(28,28),0):np.ones((1,1),dtype=np.float32)}
 for k in range(n-1,-1,-1):R[k]=build_R_mix_f32(R[k+1],mps[k],mps[k],mpo[k])
 L[0]={((0,0),(0,0),0):np.ones((1,1),dtype=np.float32)}
 for k in range(n-1):
  en,mps[k],mps[k+1]=optimize_2site_f32(k,L[k],R[k+2],mps[k],mps[k+1],mpo[k],mpo[k+1],chi,"R",n_lanczos=4)
  L[k+1]=build_L_mix_f32(L[k],mps[k],mps[k],mpo[k]);R[k]=None
  if k%8==0:print('two-site forward',k,'local E/site',en/64,'elapsed',(time.time()-START),'RSS',rss(),flush=True)
 return mps


def free_lower():
    # U D >=0. Exact integer radical enclosure of all free one-particle levels.
    Z=1<<60;r=math.isqrt(Z*Z//2);assert 2*r*r<=Z*Z<2*(r+1)**2
    c=[Z,r+1,0,-r,-Z,-r,0,r+1]  # outward upper to cos(2π k/8)
    vals=sorted(-2*(x+y) for x in c for y in c)
    return F(2*sum(vals[:28]),64*Z)

def main():
    matrices();check_torus();check_small()
    mps,phi,mpo,bonds=train_baseline()
    mps=polish(mps,mpo)
    mps=forward1280(mps,mpo)
    b4=canonical(mps);del mps;gc.collect()
    b1=canonical(phi);del phi;gc.collect()
    couples={(1,1):pair(b1,b1,mpo),(4,4):pair(b4,b4,mpo),(1,4):pair(b1,b4,mpo)}
    best=min((enclosure(couples,[4]),enclosure(couples,[1,4])),key=lambda x:F(x['raw_upper']))
    lo=free_lower();hi=F(best['raw_upper'])
    print('# time',time.time()-START,'RSS KiB',rss(),'raw upper',str(hi),flush=True)
    print(json.dumps({'interval':[frac_floor_dec(lo,5),frac_ceil_dec(hi,8)]}))
if __name__=='__main__':main()
