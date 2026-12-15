from __future__ import annotations
import itertools
import numpy as np
from scipy import stats

N_BOOT = 10_000
RNG_SEED = 20261130


def pooled_rate(v, n):
    return float(np.sum(v)) / float(np.sum(n))


def _boot_index(rng, S, C, B):
    return rng.integers(0, S, size=(B, S)), rng.integers(0, C, size=(B, C))


def _gather(M, i, j):
    rows = M[i]
    return np.take_along_axis(rows, np.broadcast_to(j[:, None, :], rows.shape), axis=2).sum(axis=(1, 2))


def bootstrap_rate(v, n, n_boot=N_BOOT, seed=RNG_SEED, level=0.95):
    v, n = np.atleast_2d(np.asarray(v, float)), np.atleast_2d(np.asarray(n, float))
    S, C = v.shape
    i, j = _boot_index(np.random.default_rng(seed), S, C, n_boot)
    r = _gather(v, i, j) / _gather(n, i, j)
    a = 100 * (1 - level) / 2
    lo, hi = np.percentile(r, [a, 100 - a])
    return pooled_rate(v, n), float(lo), float(hi)


def bootstrap_diff(va, na, vb, nb, n_boot=N_BOOT, seed=RNG_SEED, level=0.95):
    va, na = np.atleast_2d(np.asarray(va, float)), np.atleast_2d(np.asarray(na, float))
    vb, nb = np.atleast_2d(np.asarray(vb, float)), np.atleast_2d(np.asarray(nb, float))
    vb, nb = np.broadcast_to(vb, va.shape), np.broadcast_to(nb, va.shape)
    S, C = va.shape
    i, j = _boot_index(np.random.default_rng(seed), S, C, n_boot)
    d = _gather(va, i, j) / _gather(na, i, j) - _gather(vb, i, j) / _gather(nb, i, j)
    a = 100 * (1 - level) / 2
    lo, hi = np.percentile(d, [a, 100 - a])
    return pooled_rate(va, na) - pooled_rate(vb, nb), float(lo), float(hi)


def sign_flip_test(d):
    d = np.asarray(d, float)
    n = d.size
    if n > 20:
        raise ValueError("sign_flip_test enumerates 2^n patterns; n must be at most 20")
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
    t = np.abs(signs @ d)
    obs = abs(float(d.sum()))
    return float(np.mean(t >= obs - 1e-12 * max(1.0, obs)))


def sign_flip_less(d):
    d = np.asarray(d, float)
    n = d.size
    if n > 20:
        raise ValueError("sign_flip_less enumerates 2^n patterns; n must be at most 20")
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
    obs = float(d.sum())
    return float(np.mean(signs @ d <= obs + 1e-12 * max(1.0, abs(obs))))


def absolute_reliability(v, n, delta, n_boot=N_BOOT, seed=RNG_SEED, level=0.95):
    v, n = np.atleast_2d(np.asarray(v, float)), np.atleast_2d(np.asarray(n, float))
    S, C = v.shape
    r = v.sum(axis=1) / n.sum(axis=1)
    i, j = _boot_index(np.random.default_rng(seed), S, C, n_boot)
    ub = float(np.percentile(_gather(v, i, j) / _gather(n, i, j), 100 * level))
    return dict(per_seed=r.tolist(), pooled=pooled_rate(v, n), upper=ub, meets=ub <= delta,
                p=sign_flip_less(r - delta) if S > 1 else float("nan"), S=int(S))


def noninferiority(va, na, vb, nb, margin_pp):
    c = compare_counts(va, na, vb, nb)
    if c is None:
        return None
    c = dict(c)
    c["p_ni"] = sign_flip_less(np.asarray(c["per_seed"]) - margin_pp) if c["S"] > 1 else float("nan")
    c["non_inferior"] = c["hi"] <= margin_pp
    return c


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def clopper_pearson_upper(k, n, level=0.95):
    if k >= n:
        return 1.0
    return float(stats.beta.ppf(level, k + 1, n - k))


def k_worse(d):
    return int(np.sum(np.asarray(d, float) > 0))


def paired_vs_reference(values, ref):
    d = np.asarray(values, float) - float(ref)
    return dict(d=d.tolist(), mean=float(d.mean()), worse=k_worse(d), S=int(d.size),
                p=sign_flip_test(d) if d.size > 1 else float("nan"))


def seeds_meeting(v, n, delta, n_boot=N_BOOT, seed=RNG_SEED, level=0.95):
    v, n = np.atleast_2d(np.asarray(v, float)), np.atleast_2d(np.asarray(n, float))
    S, C = v.shape
    rng = np.random.default_rng(seed)
    point, cp, boot = [], [], []
    for s in range(S):
        point.append(pooled_rate(v[s], n[s]))
        cp.append(clopper_pearson_upper(int(v[s].sum()), int(n[s].sum()), level))
        j = rng.integers(0, C, size=(n_boot, C))
        r = v[s][j].sum(axis=1) / n[s][j].sum(axis=1)
        boot.append(float(np.percentile(r, 100 * level)))
    return dict(point=sum(x <= delta for x in point), cp=sum(x <= delta for x in cp),
                boot=sum(x <= delta for x in boot), per_seed=dict(point=point, cp=cp, boot=boot))


def compare_counts(va, na, vb, nb):
    va, na = np.atleast_2d(np.asarray(va, float)), np.atleast_2d(np.asarray(na, float))
    vb, nb = np.atleast_2d(np.asarray(vb, float)), np.atleast_2d(np.asarray(nb, float))
    if vb.shape[0] not in (1, va.shape[0]) or vb.shape[1] != va.shape[1]:
        return None
    ra = va.sum(axis=1) / na.sum(axis=1)
    rb = np.broadcast_to(vb.sum(axis=1) / nb.sum(axis=1), ra.shape)
    d = 100 * (ra - rb)
    m, lo, hi = bootstrap_diff(va, na, vb, nb)
    return dict(d=100 * m, lo=100 * lo, hi=100 * hi, per_seed=d.tolist(), worse=k_worse(d), S=int(d.size),
                p=sign_flip_test(d) if d.size > 1 else float("nan"))


def count_matrices(rows):
    cells = [c["cell"] for c in rows[0]["per_cell"]]
    for r in rows:
        if [c["cell"] for c in r["per_cell"]] != cells:
            raise ValueError("rows were evaluated on different cells")
    v = np.array([[c["n_viol"] for c in r["per_cell"]] for r in rows], float)
    n = np.array([[c["n_tasks"] for c in r["per_cell"]] for r in rows], float)
    return v, n, cells
