"""Unit tests for pereira/audit_v2/subject_ranking.py.

All core tests run with numpy, scipy, and scikit-learn only (no xarray/torch/transformers),
matching .github/workflows/tests.yml. Optional xarray tests use pytest.importorskip("xarray").
"""
from pathlib import Path
import sys
import numpy as np
import pytest
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold

AUDIT_DIR = Path(__file__).resolve().parent
PEREIRA_DIR = AUDIT_DIR.parent
sys.path.insert(0, str(PEREIRA_DIR))
sys.path.insert(0, str(AUDIT_DIR))

import subject_ranking as sr  # noqa: E402


class _MockScore:
    def __init__(self, values, subject_ids=None, raw=None, layer_scores=None):
        self.values = np.asarray(values, dtype=np.float64)
        self.coords = {}
        if subject_ids is not None:
            self.coords["subject_id"] = np.asarray(subject_ids)
        self.attrs = {}
        if raw is not None:
            self.attrs["raw"] = raw
        if layer_scores is not None:
            self.attrs["layer_scores"] = layer_scores


def test_extract_neuroid_scores_traverses_layer_scores_and_raw():
    subjs = ["061", "061", "085", "085", "088"]
    raw0 = _MockScore([0.1, 0.2, 0.3, 0.4, 0.5], subject_ids=subjs)
    wrapped0 = _MockScore(0.3, raw=raw0)
    raw1 = _MockScore([0.5, 0.4, 0.3, 0.2, 0.1], subject_ids=subjs)
    wrapped1 = _MockScore(0.3, raw=_MockScore(0.3, raw=raw1))
    top = _MockScore(0.3, layer_scores={"layer_0": wrapped0, "layer_1": wrapped1})

    parsed = sr.extract_neuroid_scores(top)
    assert sorted(parsed.keys()) == ["layer_0", "layer_1"]
    assert np.allclose(parsed["layer_0"]["values"], [0.1, 0.2, 0.3, 0.4, 0.5])
    assert np.array_equal(parsed["layer_0"]["subject_ids"], np.array(subjs))
    assert np.allclose(parsed["layer_1"]["values"], [0.5, 0.4, 0.3, 0.2, 0.1])

    # Single nested dict fallback
    single = {"attrs": {"raw": {"values": [1.0, 2.0, 3.0], "subject_ids": ["1", "1", "2"]}}}
    parsed_single = sr.extract_neuroid_scores(single)
    assert list(parsed_single.keys()) == ["default"]
    assert np.allclose(parsed_single["default"]["values"], [1.0, 2.0, 3.0])


def test_unbalanced_fedorenko_like_subject1_dominance():
    # Exact Fedorenko2016 neuroid distribution: {1: 47, 2: 8, 3: 9, 4: 15, 5: 18} (total 97)
    counts = {"1": 47, "2": 8, "3": 9, "4": 15, "5": 18}
    subj_ids = []
    vals_a = []
    vals_b = []
    rng = np.random.default_rng(123)
    for s, c in counts.items():
        subj_ids.extend([s] * c)
        if s == "1":
            vals_a.append(rng.normal(0.45, 0.01, c))
            vals_b.append(rng.normal(0.10, 0.01, c))
        else:
            vals_a.append(rng.normal(0.10, 0.01, c))
            vals_b.append(rng.normal(0.35, 0.01, c))

    arr_a = np.concatenate(vals_a)
    arr_b = np.concatenate(vals_b)
    delta_a_med = sr.compute_aggregation_delta(arr_a, subj_ids, agg="median")
    delta_b_med = sr.compute_aggregation_delta(arr_b, subj_ids, agg="median")
    delta_a_mean = sr.compute_aggregation_delta(arr_a, subj_ids, agg="mean")
    delta_b_mean = sr.compute_aggregation_delta(arr_b, subj_ids, agg="mean")

    assert delta_a_med["dominant_subject"] == "1"
    assert abs(delta_a_med["dominant_share"] - (47 / 97)) < 1e-12
    assert abs(delta_a_med["equal_weight_share"] - 0.2) < 1e-12
    # Subject 1 alone pulls pooled mean above Model B, while equal-person mean prefers Model B
    assert delta_a_mean["pooled_score"] > delta_b_mean["pooled_score"]
    assert delta_b_mean["equal_person_mean"] > delta_a_mean["equal_person_mean"]
    assert delta_a_mean["loo_pooled_shift_without_subject"]["1"] < -0.15
    # For median, 47/97 (48.5%) sits on the cliff edge: pooled_a is driven by just 2 neuroids of another subject,
    # and equal-person median strongly prefers Model B while pooled mean/median diverge.
    assert delta_b_med["equal_person_median"] > delta_a_med["equal_person_median"]
    assert delta_a_med["equal_person_mean"] < delta_b_med["equal_person_mean"]
    assert delta_a_mean["delta_pooled_minus_equal_mean"] > 0.08


def test_shared_true_ranking_and_oos_regret():
    rng = np.random.default_rng(7)
    S, M, L, K = 5, 7, 3, 8
    true_model = np.linspace(0.05, 0.50, M)
    layer_bump = np.array([0.0, 0.08, 0.02])
    fold_scores = (
        true_model[None, :, None, None]
        + layer_bump[None, None, :, None]
        + rng.normal(0.0, 0.015, size=(S, M, L, K))
    )
    mean_scores = fold_scores.mean(axis=3)
    models = [f"m{i}" for i in range(M)]
    subjects = [f"s{i}" for i in range(S)]

    rep = sr.audit_subject_panel(
        mean_scores,
        subjects=subjects,
        model_names=models,
        trained_indices=list(range(5)),
        fold_scores=fold_scores,
        n_tau_null=200,
        seed=0,
    )
    assert rep.all_models_tau_null["observed_median_tau"] > 0.90
    assert rep.all_models_tau_null["p_value_ge"] < 0.05
    reg = rep.nested_oos_regret["all_models"]
    # When all subjects share one true winner, selecting own-winner adds noise so R_OOS <= ~0
    assert reg["group_mean_regret_model_only"] <= 0.005
    assert reg["group_mean_naive_model"] >= reg["group_mean_regret_model_only"]
    js = rep.to_summary_dict()
    assert js["subjects"] == subjects
    assert "all_models_loo" in js and "trained_only_loo" in js


def test_person_specific_ranking_split_half_and_positive_regret():
    rng = np.random.default_rng(19)
    S, M, L, K = 6, 7, 2, 8
    base = np.linspace(0.05, 0.55, M)
    subj_means = np.zeros((S, M, L))
    for s in range(S):
        perm = np.roll(base, s)
        subj_means[s, :, 0] = perm
        subj_means[s, :, 1] = perm - 0.04

    fold_scores = subj_means[:, :, :, None] + rng.normal(0.0, 0.02, size=(S, M, L, K))
    scores_a = subj_means[None, :, :, :] + rng.normal(0.0, 0.025, size=(5, S, M, L))
    scores_b = subj_means[None, :, :, :] + rng.normal(0.0, 0.025, size=(5, S, M, L))

    sh = sr.split_half_tau_summary(scores_a, scores_b, trained_indices=list(range(M)))
    indep = sh["all_models"]["independent_half_loo_layers"]
    assert indep["overall_median_of_subject_within_tau"] > 0.70
    assert indep["mean_within_minus_between"] > 0.40

    reg = sr.compute_nested_oos_regret(fold_scores)
    assert reg["all_models"]["group_mean_regret_model_only"] > 0.05
    assert reg["all_models"]["frac_subj_positive_model_only"] == 1.0


def test_noise_null_and_loo_zero_leakage_invariance():
    rng = np.random.default_rng(42)
    S, M, L = 5, 10, 4
    scores = rng.normal(0.0, 0.03, size=(S, M, L))
    subjects = [f"s{i}" for i in range(S)]
    models = [f"m{i}" for i in range(M)]
    rep = sr.audit_subject_panel(scores, subjects, models, n_tau_null=200, seed=1)
    assert abs(rep.all_models_tau_null["observed_median_tau"]) < 0.45

    # Changing subject s=0 scores MUST NOT alter subject s=0's selected layers or group scores
    perturbed = scores.copy()
    perturbed[0] = rng.normal(5.0, 2.0, size=(M, L))
    rep_p = sr.audit_subject_panel(perturbed, subjects, models, n_tau_null=50, seed=1)
    assert np.array_equal(rep.all_models_loo["layer"][0], rep_p.all_models_loo["layer"][0])
    assert np.allclose(rep.all_models_loo["group_score"][0], rep_p.all_models_loo["group_score"][0])


def test_ridge_gcv_cv_scores_and_gram_null_match_sklearn():
    rng = np.random.default_rng(101)
    n, d, v_total = 96, 120, 45
    groups = np.repeat(np.arange(8), 12).astype(str)
    X1 = rng.standard_normal((n, d))
    X2 = rng.standard_normal((n, 2))  # low-dim control case (d < n)
    Y = 0.3 * (X1[:, :10] @ rng.standard_normal((10, v_total))) + rng.standard_normal((n, v_total))
    subj_slices = {"a": slice(0, 15), "b": slice(15, 25), "c": slice(25, 45)}
    splits = list(GroupKFold(n_splits=4, shuffle=True, random_state=1234).split(X1, groups=groups))

    for X in (X1, X2):
        res = sr.ridge_gcv_cv_scores(X, Y, splits, subject_slices=subj_slices)
        sk_pooled = []
        sk_sub = {s: [] for s in subj_slices}
        for tr, te in splits:
            reg = RidgeCV(alphas=sr.UPSTREAM_ALPHAS, fit_intercept=True, scoring=None)
            reg.fit(X[tr], Y[tr])
            pred = reg.predict(X[te])
            rv = sr.pearsonr_1e8(pred, Y[te])
            sk_pooled.append(float(np.nanmedian(rv)))
            for s, sl in subj_slices.items():
                reg_s = RidgeCV(alphas=sr.UPSTREAM_ALPHAS, fit_intercept=True, scoring=None)
                reg_s.fit(X[tr], Y[tr, sl])
                pred_s = reg_s.predict(X[te])
                sk_sub[s].append(float(np.nanmedian(sr.pearsonr_1e8(pred_s, Y[te, sl]))))
        assert abs(res["pooled_raw"] - float(np.mean(sk_pooled))) < 1e-10
        for si, s in enumerate(sorted(subj_slices)):
            assert abs(res["per_subj_scores"][si] - float(np.mean(sk_sub[s]))) < 1e-10

    # Gram-cached null equivalence vs direct RidgeCV on 3 permutations
    perms = [rng.permutation(n) for _ in range(3)]
    g_scores = sr.gram_null_scores([X1, X2], Y, splits, subj_slices, perms)
    for bi, p in enumerate(perms):
        Yp = Y[p]
        for ci, X in enumerate([X1, X2]):
            direct = sr.ridge_gcv_cv_scores(X, Yp, splits, subject_slices=subj_slices)
            assert np.max(np.abs(g_scores[bi, :, ci] - direct["per_subj_scores"])) < 1e-10


def test_circular_shift_and_trimmed_block_perm():
    stories = np.array(["A"] * 40 + ["B"] * 50 + ["C"] * 45)
    rng = np.random.default_rng(77)
    p = sr.circular_shift_within_story(stories, rng, min_shift=10)
    # Every row stays strictly inside its own story and moves by at least 10
    assert np.array_equal(stories[p], stories)
    assert np.all(p != np.arange(len(stories)))

    bp, valid = sr.make_length_trimmed_block_perm(stories, rng, derangement=True)
    # Valid rows preserve monotonic order within each matched story block
    assert valid.sum() >= 3 * 40
    for st in ["A", "B", "C"]:
        dst = np.where((stories == st) & valid)[0]
        src = bp[dst]
        assert len(set(stories[src].tolist())) == 1
        assert stories[src[0]] != st  # derangement
        assert np.all(np.diff(src) == 1)

    pref = sr.make_fixed_prefix_indices(stories)
    assert len(pref) == 3 * 40


def test_xarray_assembly_loader_optional():
    xr = pytest.importorskip("xarray")
    import tempfile

    n_p, n_n = 12, 5
    rng = np.random.default_rng(5)
    data = xr.DataArray(
        rng.standard_normal((n_p, n_n)),
        dims=("presentation", "neuroid"),
        coords={
            "stimulus_id": ("presentation", [f"s{i}" for i in range(n_p)]),
            "story": ("presentation", ["B"] * 6 + ["A"] * 6),
            "timepoint_value": ("presentation", [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6]),
            "subject_id": ("neuroid", ["085", "061", "085", "061", "090"]),
            "roi": ("neuroid", ["r1", "r1", "r2", "r2", "r1"]),
        },
        name="data",
    )
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "tmp.nc"
        data.to_dataset().to_netcdf(p)
        loaded = sr.load_brainscore_assembly_xy(
            p, subject_col="subject_id", group_col="story", stimulus_order_by_group=True
        )
    assert loaded["subjects"] == ["061", "085", "090"]
    assert loaded["subj_slices"] == {"061": slice(0, 2), "085": slice(2, 4), "090": slice(4, 5)}
    assert loaded["groups"][0] == "A"
    assert loaded["n_nan"] == 0


def test_kernel_eigh_tri_gram_and_fast_encode_eigh_parity():
    import fast_encode

    rng = np.random.default_rng(2026)
    n, d_hi, v_total = 96, 140, 45
    groups = np.repeat(np.arange(8), 12).astype(str)
    X_hi = rng.standard_normal((n, d_hi))
    X_lo = rng.standard_normal((n, 1))
    Y = 0.25 * (X_hi[:, :8] @ rng.standard_normal((8, v_total))) + rng.standard_normal((n, v_total))
    subj_slices = {"a": slice(0, 12), "b": slice(12, 27), "c": slice(27, 45)}
    splits = list(GroupKFold(n_splits=4, shuffle=True, random_state=1234).split(X_hi, groups=groups))

    # 1. build_kernel_ridge_gcv_cache parity vs literal sklearn RidgeCV for D > n and D = 1
    for X in (X_hi, X_lo):
        kcache = sr.build_kernel_ridge_gcv_cache(X, splits)
        for label, sl in [("pooled", slice(None))] + list(subj_slices.items()):
            got = sr.score_ridge_gcv_from_cache(kcache, Y[:, sl])
            sk_meds = []
            for tr, te in splits:
                reg = RidgeCV(alphas=sr.UPSTREAM_ALPHAS, fit_intercept=True, scoring=None)
                reg.fit(X[tr], Y[tr, sl])
                sk_meds.append(float(np.nanmedian(sr.pearsonr_1e8(reg.predict(X[te]), Y[te, sl]))))
            assert abs(got - float(np.mean(sk_meds))) < 1e-10, f"mismatch on {label}"

    # 2. eval_fold_tri_gram_nulls parity vs direct ridge_gcv_cv_scores across 3 perms & uneven slices
    perms = [rng.permutation(n) for _ in range(3)]
    fold_sum = np.zeros((3, len(subj_slices), 2), dtype=np.float64)
    for tr, te in splits:
        fold_sum += sr.eval_fold_tri_gram_nulls(
            [X_hi, X_lo], Y, tr, te, subj_slices, perms, cell_chunk=1, perm_chunk=2
        )
    tri_scores = fold_sum / len(splits)
    for bi, p in enumerate(perms):
        for ci, X in enumerate((X_hi, X_lo)):
            ref = sr.ridge_gcv_cv_scores(X, Y[p], splits, subject_slices=subj_slices)["per_subj_scores"]
            assert np.max(np.abs(tri_scores[bi, :, ci] - ref)) < 1e-10

    # 3. fast_encode_eigh_score parity vs fast_encode.score_from_cache
    X_const = X_hi.copy()
    X_const[:, 0] = 2.5
    fe_cache = fast_encode.build_cv_cache(X_const, groups, n_outer=4, n_inner=3)
    Y_list = [Y[:, sl] for sl in subj_slices.values()]
    ref_fe = np.array([fast_encode.score_from_cache(fe_cache, Ys) for Ys in Y_list])
    got_fe = sr.fast_encode_eigh_score(X_const, Y_list, groups, n_outer=4, n_inner=3)
    assert np.max(np.abs(got_fe - ref_fe)) < 1e-11


def test_eval_fold_batched_nulls_parity_and_lazy_specs():
    import tempfile

    rng = np.random.default_rng(303)
    n_full, d_hi, v_total = 108, 130, 40
    row_idx = np.arange(0, 96)
    n = len(row_idx)
    groups = np.repeat(np.arange(8), 12).astype(str)
    X_hi_full = rng.standard_normal((n_full, d_hi))
    X_lo_full = rng.standard_normal((n_full, 1))
    X_zero_full = np.ones((n_full, 3))  # rank-0 constant feature edge case
    Y = 0.2 * (X_hi_full[row_idx, :6] @ rng.standard_normal((6, v_total))) + rng.standard_normal((n, v_total))
    subj_slices = {"a": slice(0, 9), "b": slice(9, 25), "c": slice(25, 40)}
    splits = list(GroupKFold(n_splits=4, shuffle=True, random_state=1234).split(row_idx, groups=groups))
    perms = [rng.permutation(n) for _ in range(5)]

    with tempfile.TemporaryDirectory() as td:
        p_hi = Path(td) / "hi.npy"
        p_lo = Path(td) / "lo.npy"
        p_zr = Path(td) / "zr.npy"
        np.save(p_hi, X_hi_full[None, :, :])
        np.save(p_lo, X_lo_full[None, :, :])
        np.save(p_zr, X_zero_full[None, :, :])
        specs = [(str(p_hi), 0), (str(p_lo), 0), (str(p_zr), 0)]

        sum_f64 = np.zeros((len(perms), len(subj_slices), 3), dtype=np.float64)
        sum_f32 = np.zeros((len(perms), len(subj_slices), 3), dtype=np.float64)
        for tr, te in splits:
            sum_f64 += sr.eval_fold_batched_nulls(
                specs, Y, tr, te, subj_slices, perms, row_idx=row_idx, perm_chunk=2, gcv_dtype=np.float64
            )
            sum_f32 += sr.eval_fold_batched_nulls(
                specs, Y, tr, te, subj_slices, perms, row_idx=row_idx, perm_chunk=2, gcv_dtype=np.float32
            )
        got_f64 = sum_f64 / len(splits)
        got_f32 = sum_f32 / len(splits)

    for bi, p in enumerate(perms):
        for ci, X in enumerate((X_hi_full[row_idx], X_lo_full[row_idx], X_zero_full[row_idx])):
            ref = sr.ridge_gcv_cv_scores(X, Y[p], splits, subject_slices=subj_slices)["per_subj_scores"]
            assert np.max(np.abs(got_f64[bi, :, ci] - ref)) < 1e-10
            assert np.max(np.abs(got_f32[bi, :, ci] - ref)) < 1e-5
