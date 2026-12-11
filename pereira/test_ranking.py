import numpy as np
from ranking import loo_rankings, tau_null, pair_agreement


def world(shared, noise, n=6, m=8, L=3, seed=0):
    rng = np.random.default_rng(seed)
    quality = np.linspace(0, 1, m)[:, None] * np.ones((1, L))
    return shared * quality[None] + noise * rng.standard_normal((n, m, L))


def test_shared_ordering_gives_high_tau():
    r = loo_rankings(world(1.0, 0.05))
    assert np.median(r["tau"]) > 0.9


def test_no_shared_ordering_gives_tau_near_zero():
    taus = [np.median(loo_rankings(world(0.0, 1.0, seed=s))["tau"]) for s in range(40)]
    assert abs(np.mean(taus)) < 0.12


def test_leave_one_out_has_no_leak():
    x = world(1.0, 0.3)
    a = loo_rankings(x)
    y = x.copy(); y[2] = np.random.default_rng(9).standard_normal(y[2].shape) * 50   # wreck person 2 only
    b = loo_rankings(y)
    # person 2's own group score and layer choice depend on the others only, so they must not move
    assert np.allclose(a["group_score"][2], b["group_score"][2]) and (a["layer"][2] == b["layer"][2]).all()


def test_ragged_layers_ignore_nan_padding():
    x = world(1.0, 0.1); x[:, 0, 1:] = np.nan                    # model 0 has one layer only
    r = loo_rankings(x)
    assert (r["layer"][:, 0] == 0).all() and np.isfinite(r["group_score"]).all()


def test_ties_are_averaged_and_pairs_count():
    ps = np.array([[1., 1., 0.], [1., 0., 0.], [0., 1., 0.]]); gs = ps.copy()
    rows = pair_agreement(ps, gs, ["a", "b", "c"])
    assert any(r[0] == "a" and r[1] == "b" and r[2] == 2 and r[3] == 3 for r in rows)   # the tied person does not count as agreeing


def test_null_is_centered():
    r = loo_rankings(world(1.0, 0.05))
    null = tau_null(r["person_score"], r["group_score"], n_perm=300)
    assert abs(null.mean()) < 0.1 and np.median(r["tau"]) > np.percentile(null, 99)


def test_needs_three_people():
    import pytest
    with pytest.raises(ValueError):
        loo_rankings(np.zeros((2, 3, 1)))
