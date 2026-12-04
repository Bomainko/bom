import itertools

import numpy as np
import pytest

from regime_lab.hmm import GaussianHMM


def small_model():
    return GaussianHMM(
        startprob=np.array([0.5, 0.3, 0.2]),
        transmat=np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.25, 0.25, 0.5]]),
        means=np.array([[0.0, 0.0], [2.0, -1.0], [-2.0, 1.0]]),
        variances=np.array([[1.0, 1.0], [0.5, 2.0], [1.5, 0.7]]),
    )


def gauss(x, m, v):
    return np.prod(np.exp(-0.5 * (x - m) ** 2 / v) / np.sqrt(2 * np.pi * v))


def test_posteriors_normalized():
    m = small_model()
    X = np.random.default_rng(0).normal(size=(200, 2)) * 2
    post, _ = m.filter(X)
    assert np.allclose(post.sum(axis=1), 1.0)
    assert (post >= 0).all()


def test_forward_filter_matches_brute_force_enumeration():
    """P(s_t | o_1..o_t) from the filter == exact sum over all state paths."""
    m = small_model()
    X = np.random.default_rng(1).normal(size=(5, 2))
    post, ll = m.filter(X)
    K = 3
    for t in range(len(X)):
        joint = np.zeros(K)
        for path in itertools.product(range(K), repeat=t + 1):
            p = m.startprob[path[0]] * gauss(X[0], m.means[path[0]], m.variances[path[0]])
            for u in range(1, t + 1):
                p *= m.transmat[path[u - 1], path[u]] * gauss(X[u], m.means[path[u]], m.variances[path[u]])
            joint[path[-1]] += p
        assert np.allclose(post[t], joint / joint.sum(), atol=1e-10)
        if t == len(X) - 1:
            assert ll == pytest.approx(np.log(joint.sum()), rel=1e-9)


def test_single_step_matches_documented_formula():
    m = small_model()
    X = np.random.default_rng(2).normal(size=(2, 2))
    post, _ = m.filter(X)
    b = np.array([gauss(X[1], m.means[j], m.variances[j]) for j in range(3)])
    alpha = b * (post[0] @ m.transmat)   # alpha_t(j) = b_j(o_t) * sum_i alpha_{t-1}(i) a_ij
    assert np.allclose(post[1], alpha / alpha.sum())


def test_no_underflow_on_extreme_observations():
    m = small_model()
    X = np.array([[1e3, -1e3], [5e2, 5e2], [0.0, 0.0]] * 50)
    post, ll = m.filter(X)
    assert np.isfinite(post).all() and np.allclose(post.sum(1), 1)
    assert np.isfinite(ll)


def test_missing_observation_is_prediction_only():
    m = small_model()
    X = np.random.default_rng(3).normal(size=(3, 2))
    X[1] = np.nan
    post, _ = m.filter(X)
    assert np.allclose(post[1], post[0] @ m.transmat)
    assert np.allclose(post.sum(1), 1)


def test_filter_is_causal_prefix_invariant():
    m = small_model()
    X = np.random.default_rng(4).normal(size=(60, 2))
    full, _ = m.filter(X)
    X2 = X.copy()
    X2[30:] = 99.0  # change the future
    part, _ = m.filter(X2)
    assert np.allclose(full[:30], part[:30])
