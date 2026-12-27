"""How does m-bar (average posting lists per vector under GMM multi-assignment) change with K?

A small CPU stand-in for the multi-assignment rule in Flash-GMM (Bloch et al. 2026,
arXiv 2606.10896, Sec. 4.3): fit an isotropic GMM (one variance per component),
then store each vector in the top-2 clusters whose responsibility r_ik > tau, tau = 1/K.
m-bar is the average number of lists per vector.

Training follows the paper's warm start: 10 Lloyd k-means iterations, then 90 EM
iterations. This is plain NumPy on the CPU, not the Flash-GMM Triton kernel, and the
k-means is a plain Lloyd loop, not FAISS.

usage: python3 mbar_vs_k.py --data sift_base.fvecs --n 200000 --k 1024 --seed 0 --out result.json
"""

import argparse
import json
import time

import numpy as np

CHUNK = 8192


def read_fvecs(path, n=None):
    raw = np.fromfile(path, dtype=np.int32)
    d = raw[0]
    x = raw.reshape(-1, d + 1)[:, 1:].view(np.float32)
    return x if n is None else x[:n]


def sq_dists(x, x2, mu, mu2):
    # ||x - mu||^2 for a chunk of rows, clipped at 0 for float rounding
    d = x2[:, None] + mu2[None, :] - 2.0 * (x @ mu.T)
    np.maximum(d, 0.0, out=d)
    return d


def kmeans(x, k, iters, rng):
    n = x.shape[0]
    mu = x[rng.choice(n, k, replace=False)].copy()
    x2 = (x * x).sum(1)
    for _ in range(iters):
        mu2 = (mu * mu).sum(1)
        lab = np.empty(n, dtype=np.int64)
        for s in range(0, n, CHUNK):
            lab[s:s + CHUNK] = sq_dists(x[s:s + CHUNK], x2[s:s + CHUNK], mu, mu2).argmin(1)
        cnt = np.bincount(lab, minlength=k).astype(np.float64)
        sums = np.zeros((k, x.shape[1]), dtype=np.float64)
        np.add.at(sums, lab, x)
        empty = cnt == 0
        mu[~empty] = (sums[~empty] / cnt[~empty, None]).astype(np.float32)
        if empty.any():  # reseed empty clusters with random points
            mu[empty] = x[rng.choice(n, int(empty.sum()), replace=False)]
    return mu, lab


def log_z(x, x2, mu, mu2, log_pi, sig2):
    d = x.shape[1]
    dist = sq_dists(x, x2, mu, mu2)
    return log_pi[None, :] - 0.5 * d * np.log(2 * np.pi * sig2)[None, :] - dist / (2 * sig2[None, :]), dist


def count_lists(r, taus):
    # top-2 responsibilities per row; lists = how many of the top 2 clear tau
    top2 = -np.partition(-r, 1, axis=1)[:, :2]
    return {t: (top2 > t).sum(1) for t in taus}, top2


def estep_stats(x, x2, mu, log_pi, sig2, taus, want_stats=True):
    """One pass: log-likelihood, sufficient statistics and list counts at the CURRENT params."""
    n, d = x.shape
    k = mu.shape[0]
    mu2 = (mu * mu).sum(1)
    nk = np.zeros(k, np.float64)
    macc = np.zeros((k, d), np.float64)
    sacc = np.zeros(k, np.float64)
    ll = 0.0
    lists = {t: np.zeros(n, np.int8) for t in taus}
    second = np.zeros(n, np.float32)
    for s in range(0, n, CHUNK):
        xc, xc2 = x[s:s + CHUNK], x2[s:s + CHUNK]
        lz, dist = log_z(xc, xc2, mu, mu2, log_pi, sig2)
        m = lz.max(1, keepdims=True)
        lZ = m[:, 0] + np.log(np.exp(lz - m).sum(1))
        ll += float(lZ.sum())
        r = np.exp(lz - lZ[:, None])
        if not want_stats:  # list counts only where they are reported
            c, top2 = count_lists(r, taus)
            for t in taus:
                lists[t][s:s + CHUNK] = c[t]
            second[s:s + CHUNK] = top2.min(1)
        else:
            nk += r.sum(0)
            macc += r.T @ xc
            sacc += (r * dist).sum(0)
    return ll / n, nk, macc, sacc, lists, second


def run(x, k, seed, km_iters=10, em_iters=90, taus_rel=(0.5, 1.0, 2.0)):
    n, d = x.shape
    rng = np.random.default_rng(seed)
    taus = [t / k for t in taus_rel]
    x2 = (x * x).sum(1)
    t0 = time.time()
    mu, lab = kmeans(x, k, km_iters, rng)
    # GMM init from the k-means partition
    cnt = np.bincount(lab, minlength=k).astype(np.float64)
    mu2 = (mu * mu).sum(1)
    within = np.zeros(k)
    for s in range(0, n, CHUNK):
        dd = sq_dists(x[s:s + CHUNK], x2[s:s + CHUNK], mu, mu2)
        l = lab[s:s + CHUNK]
        np.add.at(within, l, dd[np.arange(len(l)), l])
    pi = np.maximum(cnt, 1) / np.maximum(cnt, 1).sum()
    floor = 1e-3 * float(((x - x.mean(0)) ** 2).sum(1).mean()) / d
    sig2 = np.maximum(within / (d * np.maximum(cnt, 1)), floor).astype(np.float32)
    log_pi = np.log(pi).astype(np.float32)

    def summary(lists, second, ll):
        return {
            "mbar": {f"{tr:g}/K": float(lists[t].mean()) for tr, t in zip(taus_rel, taus)},
            "loglik_per_point": ll,
            "median_sigma2": float(np.median(sig2)),
            "median_second_resp_times_K": float(np.median(second) * k),
        }

    ll, *_rest = estep_stats(x, x2, mu, log_pi, sig2, taus, want_stats=False)
    lists0, second0 = _rest[3], _rest[4]
    before = summary(lists0, second0, ll)
    for it in range(em_iters):
        ll, nk, macc, sacc, lists, second = estep_stats(x, x2, mu, log_pi, sig2, taus)
        ok = nk > 1e-8
        new_mu = mu.copy()
        new_mu[ok] = (macc[ok] / nk[ok, None]).astype(np.float32)
        # exact Eq. (3): sum r ||x - mu_new||^2 = sum r ||x - mu_old||^2 - N_k ||mu_new - mu_old||^2
        shift = ((new_mu.astype(np.float64) - mu) ** 2).sum(1)
        s2 = (sacc - nk * shift) / (d * np.maximum(nk, 1e-12))
        sig2 = np.where(ok, np.maximum(s2, floor), sig2).astype(np.float32)
        mu = new_mu
        log_pi = np.log(np.maximum(nk / n, 1e-12)).astype(np.float32)
    # final responsibilities at the final parameters
    ll, _, _, _, lists, second = estep_stats(x, x2, mu, log_pi, sig2, taus, want_stats=False)
    after = summary(lists, second, ll)
    return {
        "n": n, "k": k, "d": d, "seed": seed, "points_per_cluster": n / k,
        "km_iters": km_iters, "em_iters": em_iters,
        "warm_start_before_em": before, "after_em": after,
        "share_with_2_lists_at_1/K": float((lists[taus[1]] == 2).mean()),
        "seconds": round(time.time() - t0, 1),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--subset_seed", type=int, default=0)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--em_iters", type=int, default=90)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    x_all = read_fvecs(a.data)
    if a.n < len(x_all):
        idx = np.sort(np.random.default_rng(a.subset_seed).choice(len(x_all), a.n, replace=False))
        x = np.ascontiguousarray(x_all[idx], dtype=np.float32)
    else:
        x = np.ascontiguousarray(x_all, dtype=np.float32)
    del x_all
    res = run(x, a.k, a.seed, em_iters=a.em_iters)
    res["subset_seed"] = a.subset_seed
    res["dataset"] = "SIFT1M base"
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res))
