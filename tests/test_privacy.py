import numpy as np
import pytest
from scipy.stats import norm
from ppel import privacy as P

rng = lambda: np.random.default_rng(7)


@pytest.mark.parametrize("eps", [0.1, 1, 5])
def test_gaussian_sigma_is_tight(eps):
    def leak(s): return norm.cdf(6/(2*s) - eps*s/6) - np.exp(eps) * norm.cdf(-6/(2*s) - eps*s/6)
    s = P.gaussian_sigma(eps, 6)
    assert leak(s) <= P.DELTA * 1.001 and leak(s * .99) > P.DELTA


def test_one_home_cannot_move_total_more_than_cap():
    x = rng().random((5, 24)) * 100
    diff = P.clip_day(x).sum(0) - P.clip_day(x[1:]).sum(0)
    assert np.linalg.norm(diff) <= P.DAY_NORM + 1e-9


@pytest.mark.parametrize("eps", [0.5, 1, 4])
@pytest.mark.parametrize("v", [-1, -.3, .8])
def test_piecewise_unbiased_and_bounded(eps, v):
    out = P.piecewise(np.full(400_000, v), eps, rng())
    c = (np.exp(eps/2)+1)/(np.exp(eps/2)-1)
    assert np.abs(out).max() <= c + 1e-9
    assert abs(out.mean() - v) < 5 * out.std() / np.sqrt(len(out))


@pytest.mark.parametrize("eps", [1, 2])
def test_piecewise_probability_ratio(eps):
    """The LDP guarantee itself: no output is more than e^eps likelier under one input."""
    c = (np.exp(eps/2)+1)/(np.exp(eps/2)-1)
    bins = np.linspace(-c, c, 25)
    a, b = (np.histogram(P.piecewise(np.full(1_000_000, v), eps, rng()), bins)[0] for v in (-1., 1.))
    assert (a / b).max() < np.exp(eps) * 1.03 and (b / a).max() < np.exp(eps) * 1.03


def test_randomized_response():
    bits = (np.random.default_rng(1).random(400_000) < .1).astype(int)  # separate seed from the mechanism's
    rep = P.randomized_response(bits, 1, rng())
    assert abs((rep == bits).mean() - np.e/(np.e+1)) < .005
    assert abs(P.rr_estimate_rate(rep, 1) - bits.mean()) < .01


@pytest.mark.parametrize("eps", [1, 8])
def test_ldp_totals_unbiased(eps):
    x = np.broadcast_to(rng().random((60, 24)) * 3, (4000, 60, 24))
    est = P.ldp_totals(x, eps, rng())
    assert (np.abs(est.mean(0) - x[0].sum(0)) < 5 * est.std(0) / np.sqrt(4000)).all()


def test_masks_cancel_and_hide():
    x = rng().random((120, 24)) * 2
    up, wh = P.masked_uploads(x, 2, seed=3)
    assert np.allclose(P.unmask_total(up), wh.sum(0) / 1000)
    assert abs(np.corrcoef(up.ravel(), x.ravel())[0, 1]) < .08
    # noise shares add up to the central mechanism's noise
    err = [P.unmask_total(P.masked_uploads(x, 2, seed=s)[0]) - P.clip_day(x).sum(0) for s in range(60)]
    assert np.std(err) == pytest.approx(P.gaussian_sigma(2, P.DAY_NORM), rel=.08)


@pytest.mark.parametrize("k", [3, 5, 10])
def test_k_anonymity(k):
    x = rng().random((97, 24))
    pub, g = P.k_anonymous_profiles(x, k)
    assert np.bincount(g).min() >= k
    assert np.unique(pub.round(9), axis=0, return_counts=True)[1].min() >= k
    assert np.allclose(pub.mean(0), x.mean(0))


def test_compression_suppresses_private_direction():
    r = rng(); n = 4000
    u, s = r.integers(0, 2, n), r.integers(0, 2, n)
    x = r.normal(size=(n, 5)); x[:, 0] += 3*u; x[:, 1] += 3*s; x[:, 2] += 2*u + 2*s
    w = P.compressive_projection(x, u, s, 1, weight=50)
    z = (x @ w)[:, 0]
    gap = lambda y: abs(z[y == 1].mean() - z[y == 0].mean()) / z.std()
    assert gap(u) > 1 and gap(s) < .1
