"""Diagonal-covariance Gaussian HMM in NumPy with a causal forward filter.

Training (Baum-Welch) runs in log-space. The online filter implements exactly

    alpha_t(j) = b_j(o_t) * sum_i alpha_{t-1}(i) * a_ij
    P(state j | o_1..o_t) = alpha_t(j) / sum_k alpha_t(k)

with per-step normalisation (scaling) and max-subtraction on the log emission
likelihoods so it never underflows. Missing observations (NaN rows, e.g. after
a data gap) skip the emission update: the posterior becomes the one-step
prediction, which honestly widens uncertainty instead of inventing data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import REGIMES, HMMConfig

LOG2PI = np.log(2.0 * np.pi)


def logsumexp(a: np.ndarray, axis=None, keepdims=False) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    out = np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True)) + m
    return out if keepdims else np.squeeze(out, axis=axis)


@dataclass
class GaussianHMM:
    startprob: np.ndarray
    transmat: np.ndarray
    means: np.ndarray      # (K, D) in scaled feature units
    variances: np.ndarray  # (K, D)
    loglik: float = float("nan")
    n_iter_run: int = 0

    @property
    def n_states(self) -> int:
        return len(self.startprob)

    # -- likelihoods ---------------------------------------------------------
    def log_emission(self, X: np.ndarray) -> np.ndarray:
        """(T, K) log b_j(o_t); rows with any NaN contribute 0 (uninformative)."""
        X = np.atleast_2d(X)
        miss = np.isnan(X).any(axis=1)
        Xf = np.where(np.isnan(X), 0.0, X)
        diff = Xf[:, None, :] - self.means[None, :, :]
        ll = -0.5 * (np.sum(np.log(self.variances), axis=1)[None, :]
                     + np.sum(diff ** 2 / self.variances[None, :, :], axis=2)
                     + X.shape[1] * LOG2PI)
        ll[miss] = 0.0
        return ll

    # -- causal filter -------------------------------------------------------
    def filter(self, X: np.ndarray) -> tuple[np.ndarray, float]:
        """Forward-filtered posteriors P(s_t | o_1..o_t) for every t, and log-lik."""
        logb = self.log_emission(X)
        T, K = logb.shape
        post = np.empty((T, K))
        total = 0.0
        prev = None
        for t in range(T):
            pred = self.startprob if prev is None else prev @ self.transmat
            m = logb[t].max()
            alpha = pred * np.exp(logb[t] - m)          # alpha_t(j), rescaled by e^-m
            c = alpha.sum()
            if not np.isfinite(c) or c <= 0:             # pathological: fall back to prediction
                alpha, c = pred.copy(), 1.0
            total += np.log(c) + m
            prev = alpha / c
            post[t] = prev
        return post, float(total)

    # -- smoothing (training only) -------------------------------------------
    def _forward_backward(self, logb: np.ndarray):
        T, K = logb.shape
        logA = np.log(self.transmat)
        la = np.empty((T, K))
        lb = np.zeros((T, K))
        la[0] = np.log(self.startprob) + logb[0]
        for t in range(1, T):
            la[t] = logb[t] + logsumexp(la[t - 1][:, None] + logA, axis=0)
        for t in range(T - 2, -1, -1):
            lb[t] = logsumexp(logA + (logb[t + 1] + lb[t + 1])[None, :], axis=1)
        ll = logsumexp(la[-1])
        lg = la + lb - ll
        gamma = np.exp(lg)
        # expected transition counts
        xi = np.zeros((K, K))
        for t in range(T - 1):
            m = la[t][:, None] + logA + (logb[t + 1] + lb[t + 1])[None, :] - ll
            xi += np.exp(m)
        return gamma, xi, float(ll)


def _kmeans_pp(X: np.ndarray, k: int, rng: np.random.Generator, iters: int = 20) -> np.ndarray:
    centers = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d2 = np.min(((X[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
        p = d2 / d2.sum() if d2.sum() > 0 else None
        centers.append(X[rng.choice(len(X), p=p)])
    C = np.array(centers)
    for _ in range(iters):
        lab = np.argmin(((X[:, None, :] - C[None]) ** 2).sum(-1), axis=1)
        for j in range(k):
            if np.any(lab == j):
                C[j] = X[lab == j].mean(0)
    return C


def fit_hmm(X: np.ndarray, cfg: HMMConfig) -> GaussianHMM:
    """Fit by Baum-Welch on the TRAINING window only (rows with NaN are skipped)."""
    Xc = X[~np.isnan(X).any(axis=1)]
    if len(Xc) < 50 * cfg.n_states:
        raise ValueError(f"need >= {50 * cfg.n_states} clean training rows, got {len(Xc)}")
    K, D = cfg.n_states, X.shape[1]
    rng = np.random.default_rng(cfg.seed)
    best: GaussianHMM | None = None
    for _ in range(cfg.n_restarts):
        C = _kmeans_pp(Xc, K, rng)
        lab = np.argmin(((Xc[:, None, :] - C[None]) ** 2).sum(-1), axis=1)
        var = np.array([Xc[lab == j].var(0) if np.sum(lab == j) > 1 else np.ones(D) for j in range(K)])
        A = np.full((K, K), (1 - cfg.sticky_prior) / (K - 1))
        np.fill_diagonal(A, cfg.sticky_prior)
        m = GaussianHMM(np.full(K, 1.0 / K), A, C.copy(), np.maximum(var, cfg.var_floor))
        prev_ll = -np.inf
        for it in range(cfg.n_iter):
            gamma, xi, ll = m._forward_backward(m.log_emission(Xc))
            m.startprob = np.clip(gamma[0], 1e-6, None)
            m.startprob /= m.startprob.sum()
            A = xi + 1e-6
            m.transmat = A / A.sum(axis=1, keepdims=True)
            w = gamma.sum(0) + 1e-12
            m.means = (gamma.T @ Xc) / w[:, None]
            diff2 = (Xc[:, None, :] - m.means[None]) ** 2
            m.variances = np.maximum((gamma[:, :, None] * diff2).sum(0) / w[:, None], cfg.var_floor)
            m.loglik, m.n_iter_run = ll, it + 1
            if abs(ll - prev_ll) < cfg.tol * abs(ll):
                break
            prev_ll = ll
        if best is None or m.loglik > best.loglik:
            best = m
    return best


@dataclass
class StateLabeling:
    state_to_regime: dict       # int -> regime name
    reasoning: list             # human-readable lines
    table: list                 # per-state dicts of empirical properties
    warnings: list

    def regime_index(self) -> np.ndarray:
        """Permutation so that posterior[:, perm] is ordered like config.REGIMES."""
        inv = {v: k for k, v in self.state_to_regime.items()}
        return np.array([inv[r] for r in REGIMES])


def label_states(model: GaussianHMM, raw_means: np.ndarray, feature_names: tuple,
                 occupancy: np.ndarray) -> StateLabeling:
    """Assign interpretable names from EMPIRICAL properties of each fitted state.

    Rule (documented, inspectable, not intrinsic truth):
      1. SQUEEZE    = state with the lowest mean realized volatility.
      2. Among the rest, trend score = z(ret_n) + z(ma_dist) (scaled means):
         TREND_UP = highest score, TREND_DOWN = lowest, CHOP = the remaining one.
    """
    fi = {n: i for i, n in enumerate(feature_names)}
    K = model.n_states
    rv = raw_means[:, fi["rvol"]]
    squeeze = int(np.argmin(rv))
    score = model.means[:, fi["ret_n"]] + model.means[:, fi["ma_dist"]]
    rest = [k for k in range(K) if k != squeeze]
    up = max(rest, key=lambda k: score[k])
    down = min(rest, key=lambda k: score[k])
    chop = [k for k in rest if k not in (up, down)][0]
    mapping = {squeeze: "SQUEEZE", up: "TREND_UP", down: "TREND_DOWN", chop: "CHOP"}

    table, reasoning, warnings = [], [], []
    for k in range(K):
        row = {"state": k, "label": mapping[k], "train_occupancy": float(occupancy[k]),
               "trend_score_z": float(score[k]), "self_transition": float(model.transmat[k, k])}
        for n, i in fi.items():
            row[f"mean_{n}"] = float(raw_means[k, i])
        table.append(row)
    reasoning.append(f"State {squeeze} → SQUEEZE: lowest mean realized vol "
                     f"({rv[squeeze]:.5f} vs others {', '.join(f'{rv[k]:.5f}' for k in rest)}).")
    reasoning.append(f"State {up} → TREND UP: highest trend score z(ret_n)+z(ma_dist) = {score[up]:+.2f}.")
    reasoning.append(f"State {down} → TREND DOWN: lowest trend score = {score[down]:+.2f}.")
    reasoning.append(f"State {chop} → CHOP: remaining state, trend score {score[chop]:+.2f}.")
    if score[up] <= 0:
        warnings.append("TREND UP state has a non-positive trend score — label is weak.")
    if score[down] >= 0:
        warnings.append("TREND DOWN state has a non-negative trend score — label is weak.")
    if abs(score[chop]) > min(abs(score[up]), abs(score[down])):
        warnings.append("CHOP state trends more than a TREND state — labels may be unreliable.")
    sorted_rv = np.sort(rv)
    if sorted_rv[1] < 1.15 * sorted_rv[0]:
        warnings.append("SQUEEZE volatility barely below the next state — label is weak.")
    return StateLabeling(mapping, reasoning, table, warnings)
