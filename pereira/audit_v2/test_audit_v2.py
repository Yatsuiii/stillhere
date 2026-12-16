"""Phase 2 synthetic ground-truth, adversarial leakage, and numerical equivalence tests."""
import sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import KFold

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "pereira"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import encode  # noqa: E402
import fast_encode  # noqa: E402
import ranking  # noqa: E402


def _make_grouped_X(seed=0, n=240, d=60, stories=24):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d))
    groups = np.repeat(np.arange(stories), n // stories).astype(str)
    return X, groups


def test_fast_encode_matches_encode_exactly():
    for seed, (n, d, v) in [(0, (120, 30, 25)), (1, (100, 180, 20))]:
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((n, d))
        X[:, 0] = 3.14  # constant feature column edge case
        W = rng.standard_normal((d, v)) * 0.4
        Y = X @ W + 0.6 * rng.standard_normal((n, v))
        g = np.repeat(np.arange(10), n // 10).astype(str)
        ref = encode.subject_score(X, Y, g)
        cache = fast_encode.build_cv_cache(X, g)
        fast = fast_encode.score_from_cache(cache, Y)
        assert abs(ref - fast) < 1e-12


def test_1_iid_gaussian_noise_null():
    X, g = _make_grouped_X(seed=10, n=200, d=50, stories=20)
    cache = fast_encode.build_cv_cache(X, g)
    rng = np.random.default_rng(11)
    vals = [fast_encode.score_from_cache(cache, rng.standard_normal((200, 300))) for _ in range(30)]
    assert abs(np.mean(vals)) < 0.015
    assert np.std(vals) < 0.03


def test_2_spatially_correlated_noise_inflates_spread_without_bias():
    X, g = _make_grouped_X(seed=12, n=240, d=100, stories=24)
    cache = fast_encode.build_cv_cache(X, g)
    rng = np.random.default_rng(13)
    iid_vals, corr_vals = [], []
    for _ in range(40):
        Y_iid = rng.standard_normal((240, 400))
        iid_vals.append(fast_encode.score_from_cache(cache, Y_iid))
        # Strong shared latent factor (like fMRI global/PC1 covariance across voxels)
        z = rng.standard_normal((240, 2))
        B = rng.standard_normal((2, 400))
        Y_corr = z @ B + 0.25 * rng.standard_normal((240, 400))
        corr_vals.append(fast_encode.score_from_cache(cache, Y_corr))
    assert abs(np.mean(corr_vals)) < 0.03
    assert np.std(corr_vals) > 2.0 * np.std(iid_vals)


def test_3_shared_true_ranking_recovery():
    rng = np.random.default_rng(20)
    n, stories, n_subj, n_models, n_layers = 200, 20, 6, 7, 4
    g = np.repeat(np.arange(stories), n // stories).astype(str)
    feats = [[rng.standard_normal((n, 15)) for _ in range(n_layers)] for _ in range(n_models)]
    caches = [[fast_encode.build_cv_cache(feats[m][l], g) for l in range(n_layers)] for m in range(n_models)]
    weights = np.linspace(0.15, 1.2, n_models)
    W_true = [rng.standard_normal((15, 40)) for _ in range(n_models)]
    Y_shared = sum(weights[m] * (feats[m][2] @ W_true[m]) for m in range(n_models))
    scores = np.zeros((n_subj, n_models, n_layers))
    for s in range(n_subj):
        Y_s = Y_shared + 1.0 * rng.standard_normal((n, 40))
        for m in range(n_models):
            for l in range(n_layers):
                scores[s, m, l] = fast_encode.score_from_cache(caches[m][l], Y_s)
    res = ranking.loo_rankings(scores)
    assert np.median(res["tau"]) > 0.85


def test_4_person_specific_rankings_high_r_zero_tau():
    rng = np.random.default_rng(30)
    n, stories, n_subj, n_models = 200, 20, 6, 7
    g = np.repeat(np.arange(stories), n // stories).astype(str)
    feats = [rng.standard_normal((n, 20)) for _ in range(n_models)]
    caches = [fast_encode.build_cv_cache(X, g) for X in feats]
    base_weights = np.linspace(0.05, 1.0, n_models)
    world_medians = []
    max_r = 0.0
    for w_seed in range(5):
        wrng = np.random.default_rng(300 + w_seed)
        scores = np.zeros((n_subj, n_models, 1))
        for s in range(n_subj):
            # Independent per-subject permutation of model strengths -> high individual r, ~0 cross-subject tau
            perm = wrng.permutation(base_weights)
            Y_s = sum(perm[m] * (feats[m] @ wrng.standard_normal((20, 30))) for m in range(n_models))
            Y_s += 0.3 * wrng.standard_normal((n, 30))
            for m in range(n_models):
                scores[s, m, 0] = fast_encode.score_from_cache(caches[m], Y_s)
        max_r = max(max_r, float(np.max(scores)))
        world_medians.append(float(np.median(ranking.loo_rankings(scores)["tau"])))
    assert max_r > 0.4
    assert abs(np.mean(world_medians)) < 0.25


def test_5_unequal_voxel_counts_pooled_vs_equal_person():
    # 1 subject with 2000 voxels prefers Model A (0.4 vs 0.1)
    # 5 subjects with 50 voxels each prefer Model B (0.3 vs 0.1)
    rng = np.random.default_rng(40)
    subj_voxels_A = [rng.normal(0.4, 0.02, 2000)] + [rng.normal(0.1, 0.02, 50) for _ in range(5)]
    subj_voxels_B = [rng.normal(0.1, 0.02, 2000)] + [rng.normal(0.3, 0.02, 50) for _ in range(5)]
    pooled_A = np.median(np.concatenate(subj_voxels_A))
    pooled_B = np.median(np.concatenate(subj_voxels_B))
    eq_person_A = np.mean([np.median(v) for v in subj_voxels_A])
    eq_person_B = np.mean([np.median(v) for v in subj_voxels_B])
    assert pooled_A > pooled_B
    assert eq_person_B > eq_person_A


def test_6_shuffled_labels_uniform_and_block():
    rng = np.random.default_rng(50)
    n, stories = 240, 24
    X, g = _make_grouped_X(seed=51, n=n, d=40, stories=stories)
    W = rng.standard_normal((40, 50)) * 0.5
    Y = X @ W + 0.5 * rng.standard_normal((n, 50))
    cache = fast_encode.build_cv_cache(X, g)
    assert fast_encode.score_from_cache(cache, Y) > 0.55

    # Uniform row shuffle
    p_unif = rng.permutation(n)
    assert abs(fast_encode.score_from_cache(cache, Y[p_unif])) < 0.12

    # Whole-story block shuffle (every story has 10 rows)
    blocks = [np.where(g == str(i))[0] for i in range(stories)]
    perm_blocks = [blocks[i] for i in rng.permutation(stories)]
    p_block = np.concatenate(perm_blocks)
    assert abs(fast_encode.score_from_cache(cache, Y[p_block])) < 0.12


def test_7_story_id_only_features_blocked():
    n, v, stories = 240, 40, 24
    rng = np.random.default_rng(60)
    g = np.repeat(np.arange(stories), n // stories).astype(str)
    story_mean = rng.standard_normal((stories, v))
    Y = story_mean[np.repeat(np.arange(stories), n // stories)] + 0.1 * rng.standard_normal((n, v))
    X = np.eye(stories)[np.repeat(np.arange(stories), n // stories)]
    s = fast_encode.score_from_cache(fast_encode.build_cv_cache(X, g), Y)
    assert abs(s) < 1e-12


def test_8_accidental_row_misalignment_destroys_signal():
    rng = np.random.default_rng(70)
    n, stories = 240, 24
    X, g = _make_grouped_X(seed=71, n=n, d=40, stories=stories)
    Y = X @ (rng.standard_normal((40, 40)) * 0.5) + 0.4 * rng.standard_normal((n, 40))
    cache = fast_encode.build_cv_cache(X, g)
    aligned = fast_encode.score_from_cache(cache, Y)
    shifted = fast_encode.score_from_cache(cache, np.roll(Y, 1, axis=0))
    assert aligned > 0.6
    assert abs(shifted) < 0.12


def test_9_deliberate_leakage_detectors():
    # Leak A: alpha selection on outer test fold inflates score above clean nested CV on pure noise
    rng = np.random.default_rng(80)
    n, d, v, stories = 160, 80, 40, 16
    X, g = _make_grouped_X(seed=81, n=n, d=d, stories=stories)
    cache = fast_encode.build_cv_cache(X, g)
    clean_scores, leak_a_scores = [], []
    for seed in range(25):
        Yn = np.random.default_rng(200 + seed).standard_normal((n, v))
        clean_scores.append(fast_encode.score_from_cache(cache, Yn))
        rs = []
        for tr, te in encode.GroupKFold(n_splits=5).split(X, groups=g):
            Xtr, Xte = encode._standardize(X[tr], X[te])
            preds = encode._ridge_preds(Xtr, Yn[tr], Xte, encode.ALPHAS)
            # Deliberate leak: choose alpha that maximizes correlation on test fold te
            cand = [float(np.nanmedian(encode._pearson_cols(preds[k], Yn[te]))) for k in range(len(encode.ALPHAS))]
            rs.append(max(cand))
        leak_a_scores.append(np.mean(rs))
    diff = np.array(leak_a_scores) - np.array(clean_scores)
    se = np.std(diff, ddof=1) / np.sqrt(len(diff))
    assert np.mean(leak_a_scores) > 0.01 and np.mean(diff) > 5.0 * se

    # Leak B: non-grouped KFold on story-ID features must fail (score high)
    story_mean = rng.standard_normal((stories, v))
    Y_story = story_mean[np.repeat(np.arange(stories), n // stories)] + 0.1 * rng.standard_normal((n, v))
    X_story = np.eye(stories)[np.repeat(np.arange(stories), n // stories)]
    leaky_rs = []
    for tr, te in KFold(n_splits=5, shuffle=True, random_state=0).split(X_story):
        Xtr, Xte = encode._standardize(X_story[tr], X_story[te])
        pred = encode._ridge_preds(Xtr, Y_story[tr], Xte, [1.0])[0]
        leaky_rs.append(np.nanmedian(encode._pearson_cols(pred, Y_story[te])))
    assert np.mean(leaky_rs) > 0.8  # non-grouped CV leaks story identity!

    # Leak C1: including held-out person s in group reference inflates tau on pure noise
    # Leak C2: self-selecting each model's best layer on held-out person s inflates mean score on pure noise
    pure_noise_taus_clean, pure_noise_taus_leak_c1 = [], []
    clean_scores_all, self_best_scores_all = [], []
    for seed in range(30):
        sc = np.random.default_rng(1000 + seed).standard_normal((6, 10, 25))
        res_clean = ranking.loo_rankings(sc)
        pure_noise_taus_clean.append(np.median(res_clean["tau"]))
        clean_scores_all.append(float(np.mean(res_clean["person_score"])))
        self_best_scores_all.append(float(np.mean(sc.max(axis=2))))
        g_all = np.nanmean(sc, axis=0)
        best_l = ranking.best_layer(g_all)
        idx = np.arange(10)
        taus_c1 = [
            ranking.kendalltau(sc[s, idx, best_l], g_all[idx, best_l]).statistic
            for s in range(6)
        ]
        pure_noise_taus_leak_c1.append(np.median(taus_c1))
    assert abs(np.mean(pure_noise_taus_clean)) < 0.08
    se_c1 = np.std(pure_noise_taus_leak_c1, ddof=1) / np.sqrt(len(pure_noise_taus_leak_c1))
    assert np.mean(pure_noise_taus_leak_c1) > 0.10 and np.mean(pure_noise_taus_leak_c1) > 5.0 * se_c1
    assert np.mean(self_best_scores_all) - np.mean(clean_scores_all) > 1.0


def test_11_reliability_regret_shared_truth_noise():
    import reliability_regret as rr

    S, M, L, K = 6, 7, 8, 5
    # Near-tied true model curve with moderate fold-to-fold noise -> naive regret > 0, OOS regret <= 0
    true_curve = np.linspace(0.12, 0.135, M)[None, :, None, None] * np.ones((S, M, L, K))
    oos_vals, naive_vals = [], []
    for seed in range(30):
        rng = np.random.default_rng(500 + seed)
        fs = true_curve + 0.04 * rng.standard_normal((S, M, L, K))
        reg = rr.compute_nested_oos_regret(fs)["all_models"]
        oos_vals.append(reg["group_mean_regret_model_only"])
        naive_vals.append(reg["group_mean_naive_model"])
    assert np.mean(naive_vals) > 0.01
    assert np.mean(oos_vals) <= 0.002


def test_12_reliability_regret_person_specific_signal():
    import reliability_regret as rr

    R, S, M, L, K = 10, 6, 7, 5, 5
    rng = np.random.default_rng(600)
    truth = np.empty((S, M, L), dtype=np.float64)
    for s in range(3):
        truth[s] = np.linspace(0.35, 0.10, M)[:, None]
    for s in range(3, 6):
        truth[s] = np.linspace(0.10, 0.35, M)[:, None]
    scores_a = truth[None] + 0.02 * rng.standard_normal((R, S, M, L))
    scores_b = truth[None] + 0.02 * rng.standard_normal((R, S, M, L))
    sh = rr.split_half_tau_summary(scores_a, scores_b)["all_models"]["independent_half_loo_layers"]
    assert sh["overall_mean_within_tau"] > 0.70
    assert sh["mean_within_minus_between"] > 0.70

    fs = truth[..., None] + 0.02 * rng.standard_normal((S, M, L, K))
    reg = rr.compute_nested_oos_regret(fs)["all_models"]
    assert reg["group_mean_regret_model_only"] > 0.15
    assert reg["frac_subj_positive_model_only"] == 1.0
