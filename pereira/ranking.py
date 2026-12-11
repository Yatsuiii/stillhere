"""Leave-one-person-out model ranking. Pure numpy/scipy, no data and no models (PREREG.md section 5)."""
import warnings
import numpy as np
from scipy.stats import kendalltau, rankdata


def best_layer(group_scores):
    """group_scores: [n_models, n_layers] mean score over the other people, NaN where a model has fewer layers. Returns argmax layer per model."""
    g = np.where(np.isfinite(group_scores), group_scores, -np.inf)
    return g.argmax(axis=1)


def loo_rankings(scores):
    """scores: [n_people, n_models, n_layers] (NaN-padded). For each person s the layer of each model is chosen from the OTHER people only.

    Returns dict with person_score, group_score, person_rank, group_rank (all [n_people, n_models], rank 1 = best, ties averaged),
    layer [n_people, n_models], tau [n_people] (Kendall tau-b between person_score and group_score over models).
    """
    scores = np.asarray(scores, float)
    n, m, _ = scores.shape
    if n < 3:
        raise ValueError("need at least 3 people")
    ps = np.zeros((n, m)); gs = np.zeros((n, m)); layer = np.zeros((n, m), int)
    for s in range(n):
        others = [j for j in range(n) if j != s]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN layer padding
            g = np.nanmean(scores[others], axis=0)          # [m, L]
        layer[s] = best_layer(g)
        idx = np.arange(m)
        gs[s] = g[idx, layer[s]]
        ps[s] = scores[s, idx, layer[s]]
    rk = lambda x: rankdata(-x, method="average")
    person_rank = np.array([rk(r) for r in ps]); group_rank = np.array([rk(r) for r in gs])
    tau = np.array([kendalltau(ps[s], gs[s]).statistic for s in range(n)])
    return dict(person_score=ps, group_score=gs, person_rank=person_rank, group_rank=group_rank, layer=layer, tau=tau)


def tau_null(person_score, group_score, n_perm=1000, seed=0):
    """Median tau across people when each person's model scores are permuted independently (PREREG C3)."""
    rng = np.random.default_rng(seed)
    n, m = person_score.shape
    out = np.empty(n_perm)
    for i in range(n_perm):
        taus = [kendalltau(rng.permutation(person_score[s]), group_score[s]).statistic for s in range(n)]
        out[i] = np.median(taus)
    return out


def pair_agreement(person_score, group_score, names):
    """For every model pair, the number of people who order it the same way as the group (ties count as disagreement)."""
    n, m = person_score.shape
    rows = []
    for a in range(m):
        for b in range(a + 1, m):
            g = np.sign(group_score[:, a] - group_score[:, b]); p = np.sign(person_score[:, a] - person_score[:, b])
            rows.append((names[a], names[b], int(((g == p) & (p != 0)).sum()), n))
    return rows
