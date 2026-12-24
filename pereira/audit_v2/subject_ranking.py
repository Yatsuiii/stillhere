"""Reusable Brain-Score subject-level ranking and aggregation audit library.

Core functions depend only on numpy, scipy, and scikit-learn so CI jobs that install
only requirements-dev.txt + requirements-score.txt (without xarray/torch/transformers)
can import and test this module directly. Optional xarray helpers import xarray lazily.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.stats import kendalltau

_PEREIRA_DIR = Path(__file__).resolve().parents[1]
if str(_PEREIRA_DIR) not in sys.path:
    sys.path.insert(0, str(_PEREIRA_DIR))

import ranking  # noqa: E402

PEARSON_EPS = 1e-8
UPSTREAM_ALPHAS = np.logspace(-3, 3, 7)


def pearsonr_1e8(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Upstream Brain-Score batched Pearson r across columns with +1e-8 denominator epsilon."""
    pm = pred - pred.mean(axis=0, keepdims=True)
    ym = y - y.mean(axis=0, keepdims=True)
    num = np.sum(pm * ym, axis=0)
    den = np.sqrt(np.sum(pm ** 2, axis=0) * np.sum(ym ** 2, axis=0)) + PEARSON_EPS
    return num / den


def _extract_single_raw(obj: Any) -> tuple[np.ndarray, np.ndarray | None]:
    """Extract raw per-neuroid scores and optional subject coordinates from a Score-like object."""
    cur = obj
    seen: set[int] = set()
    while id(cur) not in seen:
        seen.add(id(cur))
        attrs = getattr(cur, "attrs", None)
        if isinstance(attrs, Mapping) and "raw" in attrs and attrs["raw"] is not None:
            cur = attrs["raw"]
            continue
        if isinstance(cur, Mapping):
            if "attrs" in cur and isinstance(cur["attrs"], Mapping) and "raw" in cur["attrs"] and cur["attrs"]["raw"] is not None:
                cur = cur["attrs"]["raw"]
                continue
            if "raw" in cur and cur["raw"] is not None:
                cur = cur["raw"]
                continue
        break

    if isinstance(cur, Mapping) and "values" in cur:
        values = np.asarray(cur["values"], dtype=np.float64)
        subj = cur.get("subject_ids")
        subj_arr = np.asarray([str(s) for s in subj]) if subj is not None else None
        return values, subj_arr

    values = np.asarray(getattr(cur, "values", cur), dtype=np.float64)
    subj_arr = None
    coords = getattr(cur, "coords", None)
    if coords is not None:
        for key in ("subject_id", "subject_UID", "subject"):
            if key in coords:
                coord_val = coords[key]
                subj_arr = np.asarray([str(s) for s in getattr(coord_val, "values", coord_val)])
                break
    return values, subj_arr


def extract_neuroid_scores(score_obj: Any) -> dict[str, dict[str, Any]]:
    """Traverse Brain-Score Score attrs['layer_scores'] and nested attrs['raw'] objects.

    Returns a dict mapping layer_name -> {"values": np.ndarray, "subject_ids": np.ndarray | None}.
    Supports xarray DataArrays, Brain-Score Score wrappers, and plain dict/object mocks.
    """
    attrs = getattr(score_obj, "attrs", None)
    layer_scores = None
    if isinstance(attrs, Mapping) and "layer_scores" in attrs:
        layer_scores = attrs["layer_scores"]
    elif isinstance(score_obj, Mapping) and "layer_scores" in score_obj:
        layer_scores = score_obj["layer_scores"]

    if layer_scores is not None:
        out: dict[str, dict[str, Any]] = {}
        if isinstance(layer_scores, Mapping):
            for layer_name, item in layer_scores.items():
                vals, subj = _extract_single_raw(item)
                out[str(layer_name)] = {"values": vals, "subject_ids": subj}
            return out
        # Handle xarray DataArray with a 'layer' coordinate
        coords = getattr(layer_scores, "coords", None)
        dims = getattr(layer_scores, "dims", ())
        if coords is not None and "layer" in coords and "layer" in dims:
            layer_vals = getattr(coords["layer"], "values", coords["layer"])
            for l_name in layer_vals:
                sub = layer_scores.sel(layer=l_name)
                vals, subj = _extract_single_raw(sub)
                out[str(l_name)] = {"values": vals, "subject_ids": subj}
            return out

    vals, subj = _extract_single_raw(score_obj)
    return {"default": {"values": vals, "subject_ids": subj}}


def _reduce_last_axis(arr: np.ndarray, agg: str) -> np.ndarray:
    if agg == "median":
        return np.nanmedian(arr, axis=-1)
    if agg == "mean":
        return np.nanmean(arr, axis=-1)
    raise ValueError(f"Unsupported aggregation: {agg!r} (expected 'median' or 'mean')")


def aggregate_by_subject(
    neuroid_scores: np.ndarray,
    subject_ids: np.ndarray | list[Any],
    agg: str = "median",
) -> dict[str, Any]:
    """Aggregate per-neuroid scores [..., V] into pooled and equal-person subject summaries."""
    arr = np.asarray(neuroid_scores, dtype=np.float64)
    subj_vec = np.asarray([str(s) for s in subject_ids])
    if arr.shape[-1] != subj_vec.shape[0]:
        raise ValueError(
            f"neuroid axis length {arr.shape[-1]} != subject_ids length {subj_vec.shape[0]}"
        )
    subjects = sorted(set(subj_vec.tolist()))
    counts = {}
    per_subj = []
    for s in subjects:
        mask = subj_vec == s
        counts[s] = int(mask.sum())
        per_subj.append(_reduce_last_axis(arr[..., mask], agg=agg))
    per_subject_scores = np.stack(per_subj, axis=-1)  # [..., S]
    pooled = _reduce_last_axis(arr, agg=agg)
    equal_mean = np.nanmean(per_subject_scores, axis=-1)
    equal_median = np.nanmedian(per_subject_scores, axis=-1)
    return {
        "subjects": subjects,
        "counts": counts,
        "per_subject_scores": per_subject_scores,
        "pooled_score": pooled,
        "equal_person_mean": equal_mean,
        "equal_person_median": equal_median,
    }


def compute_aggregation_delta(
    neuroid_scores: np.ndarray,
    subject_ids: np.ndarray | list[Any],
    agg: str = "median",
) -> dict[str, Any]:
    """Quantify pooled vs equal-person aggregation bias and single-subject dominance."""
    base = aggregate_by_subject(neuroid_scores, subject_ids, agg=agg)
    subjects = base["subjects"]
    counts = base["counts"]
    total_v = sum(counts.values())
    shares = {s: float(counts[s] / total_v) for s in subjects}
    dominant_subject = max(subjects, key=lambda s: counts[s])

    arr = np.asarray(neuroid_scores, dtype=np.float64)
    subj_vec = np.asarray([str(s) for s in subject_ids])
    loo_pooled_shift = {}
    for s in subjects:
        mask_other = subj_vec != s
        pooled_wo = _reduce_last_axis(arr[..., mask_other], agg=agg)
        loo_pooled_shift[s] = pooled_wo - base["pooled_score"]

    pooled = base["pooled_score"]
    eq_mean = base["equal_person_mean"]
    eq_med = base["equal_person_median"]
    return {
        "subjects": subjects,
        "counts": counts,
        "total_neuroids": total_v,
        "shares": shares,
        "dominant_subject": dominant_subject,
        "dominant_share": shares[dominant_subject],
        "equal_weight_share": float(1.0 / len(subjects)),
        "pooled_score": pooled,
        "per_subject_scores": base["per_subject_scores"],
        "equal_person_mean": eq_mean,
        "equal_person_median": eq_med,
        "delta_pooled_minus_equal_mean": pooled - eq_mean,
        "delta_pooled_minus_equal_median": pooled - eq_med,
        "loo_pooled_shift_without_subject": loo_pooled_shift,
    }


def compute_nested_oos_regret(
    fold_scores: np.ndarray,
    model_names: list[str] | None = None,
    trained_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Estimate unbiased K-fold nested out-of-sample model-selection regret R_OOS(s).

    Args:
        fold_scores: array [S, M, L, K] of outer-fold scores, NaN-padded across L.
    Returns:
        Dict with model-only regret (layer matched at LOO group-best on -k),
        joint (model, layer) regret, naive optimistic in-sample regret, and summaries.
    """
    fold_scores = np.asarray(fold_scores, dtype=np.float64)
    S, M, L, K = fold_scores.shape
    if S < 3:
        raise ValueError("need at least 3 subjects for LOO regret")
    if K < 2:
        raise ValueError("need at least 2 outer folds for nested OOS regret")

    subsets = {"all_models": list(range(M))}
    if trained_indices is not None:
        subsets["trained_only"] = list(trained_indices)

    out: dict[str, Any] = {}
    for sub_name, m_idx in subsets.items():
        sub_fs = fold_scores[:, m_idx, :, :]
        M_sub = len(m_idx)

        r_model_only = np.empty((S, K), dtype=np.float64)
        r_joint = np.empty((S, K), dtype=np.float64)
        own_model_scores = np.empty((S, K), dtype=np.float64)
        grp_model_scores = np.empty((S, K), dtype=np.float64)
        own_joint_scores = np.empty((S, K), dtype=np.float64)

        for k in range(K):
            tr_folds = [f for f in range(K) if f != k]
            tr_mean = np.mean(sub_fs[:, :, :, tr_folds], axis=3)
            for s in range(S):
                others = [j for j in range(S) if j != s]
                g_mean = np.nanmean(tr_mean[others], axis=0)
                l_g = ranking.best_layer(g_mean)
                g_at_lg = g_mean[np.arange(M_sub), l_g]
                m_g = int(np.argmax(g_at_lg))
                l_g_win = int(l_g[m_g])

                s_at_lg = tr_mean[s, np.arange(M_sub), l_g]
                m_own_m = int(np.argmax(s_at_lg))
                l_own_m = int(l_g[m_own_m])

                sc_own_m = float(sub_fs[s, m_own_m, l_own_m, k])
                sc_grp = float(sub_fs[s, m_g, l_g_win, k])
                own_model_scores[s, k] = sc_own_m
                grp_model_scores[s, k] = sc_grp
                r_model_only[s, k] = sc_own_m - sc_grp

                s_flat = np.where(np.isfinite(tr_mean[s]), tr_mean[s], -np.inf)
                best_flat = int(np.argmax(s_flat))
                m_own_j, l_own_j = divmod(best_flat, L)
                sc_own_j = float(sub_fs[s, m_own_j, l_own_j, k])
                own_joint_scores[s, k] = sc_own_j
                r_joint[s, k] = sc_own_j - sc_grp

        full_mean = np.mean(sub_fs, axis=3)
        full_loo = ranking.loo_rankings(full_mean)
        naive_model = np.empty(S, dtype=np.float64)
        naive_joint = np.empty(S, dtype=np.float64)
        for s in range(S):
            m_g_full = int(np.argmax(full_loo["group_score"][s]))
            grp_s_val = float(full_loo["person_score"][s, m_g_full])
            naive_model[s] = float(np.max(full_loo["person_score"][s]) - grp_s_val)
            naive_joint[s] = float(np.nanmax(full_mean[s]) - grp_s_val)

        subj_r_model = np.mean(r_model_only, axis=1)
        subj_r_joint = np.mean(r_joint, axis=1)
        out[sub_name] = {
            "per_subject_regret_model_only": [float(x) for x in subj_r_model],
            "per_subject_regret_joint": [float(x) for x in subj_r_joint],
            "per_subject_naive_model": [float(x) for x in naive_model],
            "per_subject_naive_joint": [float(x) for x in naive_joint],
            "group_mean_regret_model_only": float(np.mean(subj_r_model)),
            "group_median_regret_model_only": float(np.median(subj_r_model)),
            "group_se_across_subj_model_only": float(np.std(subj_r_model, ddof=1) / np.sqrt(S)),
            "frac_subj_positive_model_only": float(np.mean(subj_r_model > 0.0)),
            "group_mean_regret_joint": float(np.mean(subj_r_joint)),
            "group_median_regret_joint": float(np.median(subj_r_joint)),
            "group_se_across_subj_joint": float(np.std(subj_r_joint, ddof=1) / np.sqrt(S)),
            "frac_subj_positive_joint": float(np.mean(subj_r_joint > 0.0)),
            "group_mean_naive_model": float(np.mean(naive_model)),
            "group_mean_naive_joint": float(np.mean(naive_joint)),
            "fold_mean_own_model_score": float(np.mean(own_model_scores)),
            "fold_mean_group_score": float(np.mean(grp_model_scores)),
            "fold_mean_own_joint_score": float(np.mean(own_joint_scores)),
        }
        if model_names is not None:
            out[sub_name]["models"] = [model_names[i] for i in m_idx]
    return out


def split_half_tau_summary(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    trained_indices: list[int] | None = None,
    fixed_layers: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute within-person vs between-person split-half Kendall tau-b from disjoint halves [R, S, M, L]."""
    scores_a = np.asarray(scores_a, dtype=np.float64)
    scores_b = np.asarray(scores_b, dtype=np.float64)
    R, S, M, _ = scores_a.shape
    subsets = {"all_models": list(range(M))}
    if trained_indices is not None:
        subsets["trained_only"] = list(trained_indices)

    def _eval_mode(idx_list: list[int], use_fixed: bool) -> dict[str, Any]:
        within = np.empty((R, S), dtype=np.float64)
        between = np.empty((R, S), dtype=np.float64)
        for r in range(R):
            if use_fixed and fixed_layers is not None:
                sa = np.empty((S, len(idx_list)), dtype=np.float64)
                sb = np.empty((S, len(idx_list)), dtype=np.float64)
                ga = np.empty((S, len(idx_list)), dtype=np.float64)
                gb = np.empty((S, len(idx_list)), dtype=np.float64)
                for s in range(S):
                    others = [j for j in range(S) if j != s]
                    ls = fixed_layers[s, idx_list]
                    sa[s] = scores_a[r, s, idx_list, ls]
                    sb[s] = scores_b[r, s, idx_list, ls]
                    ga[s] = np.nanmean(scores_a[r][others][:, idx_list, ls], axis=0)
                    gb[s] = np.nanmean(scores_b[r][others][:, idx_list, ls], axis=0)
            else:
                ra = ranking.loo_rankings(scores_a[r][:, idx_list, :])
                rb = ranking.loo_rankings(scores_b[r][:, idx_list, :])
                sa, ga = ra["person_score"], ra["group_score"]
                sb, gb = rb["person_score"], rb["group_score"]
            for s in range(S):
                tw = kendalltau(sa[s], sb[s]).statistic
                t1 = kendalltau(sa[s], gb[s]).statistic
                t2 = kendalltau(sb[s], ga[s]).statistic
                within[r, s] = 0.0 if np.isnan(tw) else float(tw)
                between[r, s] = 0.5 * (
                    (0.0 if np.isnan(t1) else float(t1))
                    + (0.0 if np.isnan(t2) else float(t2))
                )
        per_s_w = np.mean(within, axis=0)
        per_s_b = np.mean(between, axis=0)
        diffs = per_s_w - per_s_b
        return {
            "R": int(R),
            "per_subject_within_tau_mean": [float(x) for x in per_s_w],
            "per_subject_between_tau_mean": [float(x) for x in per_s_b],
            "overall_median_of_subject_within_tau": float(np.median(per_s_w)),
            "overall_mean_within_tau": float(np.mean(per_s_w)),
            "overall_mean_within_split_sd": (
                float(np.std(within.mean(axis=1), ddof=1)) if R > 1 else 0.0
            ),
            "overall_median_of_subject_between_tau": float(np.median(per_s_b)),
            "overall_mean_between_tau": float(np.mean(per_s_b)),
            "mean_within_minus_between": float(np.mean(diffs)),
            "median_within_minus_between": float(np.median(diffs)),
        }

    out: dict[str, Any] = {}
    for sub_name, m_idx in subsets.items():
        entry = {"independent_half_loo_layers": _eval_mode(m_idx, use_fixed=False)}
        if fixed_layers is not None:
            entry["fixed_full_loo_layers"] = _eval_mode(m_idx, use_fixed=True)
        out[sub_name] = entry
    return out


@dataclass
class SubjectAuditReport:
    """Structured output of audit_subject_panel for one benchmark/mode."""

    subjects: list[str]
    model_names: list[str]
    trained_models: list[str]
    all_models_loo: dict[str, Any]
    trained_only_loo: dict[str, Any] | None
    all_models_tau_null: dict[str, Any]
    trained_only_tau_null: dict[str, Any] | None
    pair_agreement_all: list[tuple[str, str, int, int]]
    pair_agreement_trained: list[tuple[str, str, int, int]] | None
    nested_oos_regret: dict[str, Any] | None = None
    aggregation_delta: dict[str, Any] | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        """Convert report arrays into JSON-serializable summary dict."""
        def _pack_loo(loo: dict[str, Any], names: list[str]) -> dict[str, Any]:
            tau = np.asarray(loo["tau"], dtype=np.float64)
            return {
                "models": names,
                "per_subject_tau": [float(x) for x in tau],
                "median_tau": float(np.nanmedian(tau)),
                "mean_tau": float(np.nanmean(tau)),
                "person_score": np.asarray(loo["person_score"], dtype=np.float64).tolist(),
                "group_score": np.asarray(loo["group_score"], dtype=np.float64).tolist(),
                "person_rank": np.asarray(loo["person_rank"], dtype=np.float64).tolist(),
                "group_rank": np.asarray(loo["group_rank"], dtype=np.float64).tolist(),
                "layer": np.asarray(loo["layer"], dtype=int).tolist(),
            }

        out: dict[str, Any] = {
            "subjects": list(self.subjects),
            "model_names": list(self.model_names),
            "trained_models": list(self.trained_models),
            "all_models_loo": _pack_loo(self.all_models_loo, self.model_names),
            "all_models_tau_null": self.all_models_tau_null,
            "pair_agreement_all": [list(row) for row in self.pair_agreement_all],
        }
        if self.trained_only_loo is not None:
            out["trained_only_loo"] = _pack_loo(self.trained_only_loo, self.trained_models)
            out["trained_only_tau_null"] = self.trained_only_tau_null
            out["pair_agreement_trained"] = [
                list(row) for row in (self.pair_agreement_trained or [])
            ]
        if self.nested_oos_regret is not None:
            out["nested_oos_regret"] = self.nested_oos_regret
        if self.aggregation_delta is not None:
            out["aggregation_delta"] = {
                k: (v.tolist() if isinstance(v, np.ndarray) else (
                    {sk: sv.tolist() if isinstance(sv, np.ndarray) else sv for sk, sv in v.items()}
                    if isinstance(v, dict) else v
                ))
                for k, v in self.aggregation_delta.items()
            }
        return out


def _summarize_tau_null(obs_tau: np.ndarray, null_dist: np.ndarray) -> dict[str, Any]:
    obs_med = float(np.nanmedian(obs_tau))
    p_ge = float((1 + np.sum(null_dist >= obs_med)) / (len(null_dist) + 1))
    return {
        "n_perm": int(len(null_dist)),
        "observed_median_tau": obs_med,
        "null_median": float(np.median(null_dist)),
        "null_p95": float(np.quantile(null_dist, 0.95)),
        "null_p99": float(np.quantile(null_dist, 0.99)),
        "p_value_ge": p_ge,
    }


def audit_subject_panel(
    scores: np.ndarray,
    subjects: list[str],
    model_names: list[str],
    trained_indices: list[int] | None = None,
    fold_scores: np.ndarray | None = None,
    neuroid_scores: np.ndarray | None = None,
    neuroid_subject_ids: list[str] | np.ndarray | None = None,
    n_tau_null: int = 1000,
    seed: int = 0,
) -> SubjectAuditReport:
    """Run full LOO subject-ranking audit delegating core ranking math to pereira/ranking.py."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape[0] != len(subjects) or scores.shape[1] != len(model_names):
        raise ValueError(
            f"scores shape {scores.shape} incompatible with {len(subjects)} subjects "
            f"and {len(model_names)} models"
        )

    loo_all = ranking.loo_rankings(scores)
    null_all = ranking.tau_null(
        loo_all["person_score"], loo_all["group_score"], n_perm=n_tau_null, seed=seed
    )
    pair_all = ranking.pair_agreement(loo_all["person_score"], loo_all["group_score"], model_names)

    loo_tr = None
    null_tr_sum = None
    pair_tr = None
    tr_names: list[str] = []
    if trained_indices is not None:
        tr_names = [model_names[i] for i in trained_indices]
        loo_tr = ranking.loo_rankings(scores[:, trained_indices, :])
        null_tr = ranking.tau_null(
            loo_tr["person_score"], loo_tr["group_score"], n_perm=n_tau_null, seed=seed + 1
        )
        null_tr_sum = _summarize_tau_null(loo_tr["tau"], null_tr)
        pair_tr = ranking.pair_agreement(loo_tr["person_score"], loo_tr["group_score"], tr_names)

    regret = None
    if fold_scores is not None:
        regret = compute_nested_oos_regret(
            fold_scores, model_names=model_names, trained_indices=trained_indices
        )

    agg_delta = None
    if neuroid_scores is not None and neuroid_subject_ids is not None:
        agg_delta = compute_aggregation_delta(neuroid_scores, neuroid_subject_ids, agg="median")

    return SubjectAuditReport(
        subjects=list(subjects),
        model_names=list(model_names),
        trained_models=tr_names,
        all_models_loo=loo_all,
        trained_only_loo=loo_tr,
        all_models_tau_null=_summarize_tau_null(loo_all["tau"], null_all),
        trained_only_tau_null=null_tr_sum,
        pair_agreement_all=pair_all,
        pair_agreement_trained=pair_tr,
        nested_oos_regret=regret,
        aggregation_delta=agg_delta,
    )


def ridge_gcv_svd_fit_predict(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te: np.ndarray,
    alphas: np.ndarray = UPSTREAM_ALPHAS,
) -> tuple[np.ndarray, float]:
    """Exact SVD implementation of sklearn RidgeCV(alphas=alphas, fit_intercept=True, scoring=None)."""
    n = X_tr.shape[0]
    xm = X_tr.mean(axis=0)
    ym = Y_tr.mean(axis=0)
    Xc = X_tr - xm
    Yc = Y_tr - ym
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    S2 = S ** 2
    UtY = U.T @ Yc
    U2 = U ** 2
    sum_U2 = U2.sum(axis=1)
    ones = np.ones(n, dtype=np.float64)
    U_1 = U.T @ ones
    U_U_1 = U @ U_1
    U_UtY = U @ UtY

    best_mse = None
    best_alpha = float(alphas[0])
    for a in alphas:
        a = float(a)
        D = 1.0 / (S2 + a)
        c = U @ (D[:, None] * UtY) + (Yc - U_UtY) / a
        diag_Ginv = U2 @ D + (1.0 - sum_U2) / a
        Ginv_1 = U @ (D * U_1) + (ones - U_U_1) / a
        d = diag_Ginv - Ginv_1 / n
        looe = c / d[:, None]
        mse = float(np.mean(looe ** 2))
        if best_mse is None or mse < best_mse:
            best_mse = mse
            best_alpha = a

    pred = (X_te - xm) @ (Vt.T @ ((S / (S2 + best_alpha))[:, None] * UtY)) + ym
    return pred, best_alpha


def build_ridge_gcv_cv_cache(
    X: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    alphas: np.ndarray = UPSTREAM_ALPHAS,
) -> list[dict[str, Any]]:
    """Precompute SVD GCV hat/LOOCV operators across CV splits."""
    X = np.asarray(X, dtype=np.float64)
    cache: list[dict[str, Any]] = []
    for tr, te in splits:
        n = len(tr)
        xm = X[tr].mean(axis=0)
        Xc = X[tr] - xm
        Xc_te = X[te] - xm
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        S2 = S ** 2
        U2 = U ** 2
        sum_U2 = U2.sum(axis=1)
        ones = np.ones(n, dtype=np.float64)
        U_1 = U.T @ ones
        U_U_1 = U @ U_1
        XcVt = Xc_te @ Vt.T

        alpha_ops = []
        for a in alphas:
            a = float(a)
            D = 1.0 / (S2 + a)
            diag_Ginv = U2 @ D + (1.0 - sum_U2) / a
            Ginv_1 = U @ (D * U_1) + (ones - U_U_1) / a
            d = (diag_Ginv - Ginv_1 / n)[:, None]
            M_out = (XcVt * (S * D)[None, :]) @ U.T
            alpha_ops.append((a, D[:, None], d, M_out))
        cache.append({"tr": tr, "te": te, "U": U, "alpha_ops": alpha_ops})
    return cache


def score_ridge_gcv_from_cache(
    cache: list[dict[str, Any]],
    Y: np.ndarray,
    subj_slices: Mapping[str, slice] | None = None,
    subjects: list[str] | None = None,
    return_details: bool = False,
) -> float | dict[str, Any]:
    """Score Y [N, V] using precomputed SVD RidgeGCV CV cache."""
    fold_medians = []
    chosen_alphas = []
    split_r = []
    subj_fold_meds = {s: [] for s in (subjects or [])} if subj_slices is not None else None
    for f in cache:
        Y_tr = Y[f["tr"]]
        Y_te = Y[f["te"]]
        ym = Y_tr.mean(axis=0)
        Yc = Y_tr - ym
        U = f["U"]
        UtY = U.T @ Yc
        full_basis = bool(f.get("full_basis", False))
        rem_Y = None if full_basis else (Yc - U @ UtY)

        best_mse = None
        best_a = None
        best_M = None
        for a, D_col, d_col, M_out in f["alpha_ops"]:
            if full_basis:
                c = U @ (D_col * UtY)
            else:
                c = U @ (D_col * UtY) + rem_Y / a
            looe = c / d_col
            mse = float(np.mean(looe ** 2))
            if best_mse is None or mse < best_mse:
                best_mse = mse
                best_a = a
                best_M = M_out
        pred = best_M @ Yc + ym
        r_vec = pearsonr_1e8(pred, Y_te)
        fold_medians.append(float(np.nanmedian(r_vec)))
        if return_details:
            chosen_alphas.append(float(best_a))
            split_r.append(r_vec)
            if subj_slices is not None and subjects is not None:
                for s in subjects:
                    subj_fold_meds[s].append(float(np.nanmedian(r_vec[subj_slices[s]])))
    score = float(np.mean(fold_medians))
    if not return_details:
        return score
    out: dict[str, Any] = {
        "score": score,
        "fold_medians": np.array(fold_medians, dtype=np.float64),
        "chosen_alphas": np.array(chosen_alphas, dtype=np.float64),
        "mean_neuroid_r": np.mean(np.stack(split_r, axis=0), axis=0),
    }
    if subj_slices is not None and subjects is not None:
        out["per_subj_fold_medians"] = np.array(
            [subj_fold_meds[s] for s in subjects], dtype=np.float64
        )
        out["per_subj_medians"] = np.array(
            [float(np.mean(subj_fold_meds[s])) for s in subjects], dtype=np.float64
        )
    return out


def ridge_gcv_cv_scores(
    X: np.ndarray,
    Y_all: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    subject_slices: Mapping[str, slice] | None = None,
    alphas: np.ndarray = UPSTREAM_ALPHAS,
) -> dict[str, Any]:
    """Evaluate exact upstream RidgeCV (+1e-8 Pearson r) in pooled_alpha and per_subject_alpha modes."""
    X = np.asarray(X, dtype=np.float64)
    Y_all = np.asarray(Y_all, dtype=np.float64)
    cache = build_ridge_gcv_cv_cache(X, splits, alphas=alphas)

    subjects = sorted(subject_slices) if subject_slices is not None else None
    pooled_det = score_ridge_gcv_from_cache(
        cache, Y_all, subj_slices=subject_slices, subjects=subjects, return_details=True
    )
    out: dict[str, Any] = {
        "pooled_raw": pooled_det["score"],
        "pooled_fold_medians": pooled_det["fold_medians"],
        "pooled_alphas": pooled_det["chosen_alphas"],
        "pooled_neuroid_r": pooled_det["mean_neuroid_r"],
    }
    if subject_slices is not None and subjects is not None:
        out["subjects"] = subjects
        out["pooled_subj_medians"] = pooled_det["per_subj_medians"]
        out["pooled_subj_fold_medians"] = pooled_det["per_subj_fold_medians"]

        n_s = len(subjects)
        n_k = len(splits)
        ps_scores = np.empty(n_s, dtype=np.float64)
        ps_folds = np.empty((n_s, n_k), dtype=np.float64)
        ps_alphas = np.empty((n_s, n_k), dtype=np.float64)
        ps_neuroid_r: dict[str, np.ndarray] = {}
        for si, s in enumerate(subjects):
            det = score_ridge_gcv_from_cache(cache, Y_all[:, subject_slices[s]], return_details=True)
            ps_scores[si] = det["score"]
            ps_folds[si] = det["fold_medians"]
            ps_alphas[si] = det["chosen_alphas"]
            ps_neuroid_r[s] = det["mean_neuroid_r"]
        out["per_subj_scores"] = ps_scores
        out["per_subj_fold_medians"] = ps_folds
        out["per_subj_alphas"] = ps_alphas
        out["per_subj_neuroid_r"] = ps_neuroid_r
    return out


def build_fold_qm_pack(
    X_list: list[np.ndarray],
    tr: np.ndarray,
    te: np.ndarray,
    alphas: np.ndarray = UPSTREAM_ALPHAS,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact GCV quadratic forms Q_flat [C*A, n^2] and prediction matrices M_all [C, A, n_te, n]."""
    n_cells = len(X_list)
    n_alphas = len(alphas)
    n_tr = len(tr)
    n_te = len(te)
    ones = np.ones(n_tr, dtype=np.float64)
    I_n = np.eye(n_tr, dtype=np.float64)

    Q_flat = np.empty((n_cells * n_alphas, n_tr * n_tr), dtype=np.float64)
    M_all = np.empty((n_cells, n_alphas, n_te, n_tr), dtype=np.float64)

    for ci, X in enumerate(X_list):
        xm = X[tr].mean(axis=0)
        Xc = X[tr] - xm
        Xc_te = X[te] - xm
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        S2 = S ** 2
        U2 = U ** 2
        sum_U2 = U2.sum(axis=1)
        U_1 = U.T @ ones
        U_U_1 = U @ U_1
        XcVt = Xc_te @ Vt.T

        for k, a in enumerate(alphas):
            a = float(a)
            D = 1.0 / (S2 + a)
            diag_Ginv = U2 @ D + (1.0 - sum_U2) / a
            Ginv_1 = U @ (D * U_1) + (ones - U_U_1) / a
            d = diag_Ginv - Ginv_1 / n_tr
            R_a = (U * (D - 1.0 / a)[None, :]) @ U.T + (1.0 / a) * I_n
            A_a = R_a / d[:, None]
            Q_a = A_a.T @ A_a
            Q_flat[ci * n_alphas + k] = Q_a.ravel()
            M_all[ci, k] = (XcVt * (S * D)[None, :]) @ U.T

    return Q_flat, M_all


def gram_null_scores(
    X_list: list[np.ndarray],
    Y_all: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    subject_slices: Mapping[str, slice],
    perms: list[np.ndarray],
    alphas: np.ndarray = UPSTREAM_ALPHAS,
) -> np.ndarray:
    """Evaluate exact per-subject RidgeGCV scores [B, S, C] across permutations via Q_flat @ K_flat."""
    subjects = sorted(subject_slices)
    n_subj = len(subjects)
    n_cells = len(X_list)
    n_alphas = len(alphas)
    n_perms = len(perms)
    scores = np.zeros((n_perms, n_subj, n_cells), dtype=np.float64)

    for tr, te in splits:
        n_tr = len(tr)
        Q_flat, M_all = build_fold_qm_pack(X_list, tr, te, alphas=alphas)
        for si, s in enumerate(subjects):
            Ys = Y_all[:, subject_slices[s]]
            Yc_list = []
            ym_list = []
            Yte_list = []
            K_flat = np.empty((n_tr * n_tr, n_perms), dtype=np.float64)
            for b, p in enumerate(perms):
                Yp = Ys[p]
                Y_tr = Yp[tr]
                ym = Y_tr.mean(axis=0)
                Yc = Y_tr - ym
                Yc_list.append(Yc)
                ym_list.append(ym)
                Yte_list.append(Yp[te])
                K_flat[:, b] = (Yc @ Yc.T).ravel()

            sse_mat = (Q_flat @ K_flat).reshape(n_cells, n_alphas, n_perms)
            best_a = np.argmin(sse_mat, axis=1)
            for ci in range(n_cells):
                for b in range(n_perms):
                    pred = M_all[ci, best_a[ci, b]] @ Yc_list[b] + ym_list[b]
                    scores[b, si, ci] += float(np.nanmedian(pearsonr_1e8(pred, Yte_list[b])))

    scores /= len(splits)
    return scores


def build_kernel_ridge_gcv_cache(
    X_or_K: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    alphas: np.ndarray = UPSTREAM_ALPHAS,
    is_kernel: bool = False,
) -> list[dict[str, Any]]:
    """Precompute exact RidgeGCV operators via symmetric kernel eigendecomposition (eigh).

    Matches sklearn.linear_model.RidgeCV(alphas=alphas, fit_intercept=True, scoring=None)
    to < 1e-10 while being substantially faster than SVD for high-dimensional features.
    """
    arr = np.asarray(X_or_K, dtype=np.float64)
    if is_kernel:
        K_full = arr
    else:
        X0 = arr - arr.mean(axis=0, keepdims=True)
        K_full = X0 @ X0.T

    cache: list[dict[str, Any]] = []
    for tr, te in splits:
        n = len(tr)
        K_tr = K_full[np.ix_(tr, tr)]
        rm = K_tr.mean(axis=1, keepdims=True)
        cm = K_tr.mean(axis=0, keepdims=True)
        tm = float(K_tr.mean())
        Kc_tr = K_tr - rm - cm + tm
        Kc_tr = 0.5 * (Kc_tr + Kc_tr.T)

        K_te = K_full[np.ix_(te, tr)]
        Kc_te = K_te - K_te.mean(axis=1, keepdims=True) - cm + tm

        eigvals, U = np.linalg.eigh(Kc_tr)
        S2 = np.maximum(eigvals, 0.0)
        U2 = U ** 2
        ones = np.ones(n, dtype=np.float64)
        U_1 = U.T @ ones
        Kc_te_U = Kc_te @ U

        alpha_ops = []
        for a in alphas:
            a = float(a)
            inv = 1.0 / (S2 + a)
            diag_Ginv = U2 @ inv
            Ginv_1 = U @ (inv * U_1)
            d = (diag_Ginv - Ginv_1 / n)[:, None]
            M_out = (Kc_te_U * inv[None, :]) @ U.T
            alpha_ops.append((a, inv[:, None], d, M_out))

        cache.append({
            "tr": tr,
            "te": te,
            "U": U,
            "full_basis": True,
            "alpha_ops": alpha_ops,
        })
    return cache


def eval_fold_tri_gram_nulls(
    X_list: list[np.ndarray],
    Y_all: np.ndarray,
    tr: np.ndarray,
    te: np.ndarray,
    subject_slices: Mapping[str, slice],
    perms: list[np.ndarray],
    alphas: np.ndarray = UPSTREAM_ALPHAS,
    cell_chunk: int = 6,
    perm_chunk: int = 55,
) -> np.ndarray:
    """Evaluate exact per-subject RidgeGCV fold medians [n_perms, n_subj, n_cells] for one CV fold.

    Uses symmetric kernel eigh and packed upper-triangle quadratic forms Q_tri @ K_tri in
    memory-safe cell/perm chunks so large-N benchmarks stay well under ~500 MB RAM per worker.
    """
    Y_all = np.asarray(Y_all, dtype=np.float64)
    subjects = sorted(subject_slices)
    n_subj = len(subjects)
    n_cells = len(X_list)
    n_alphas = len(alphas)
    n_perms = len(perms)
    n_tr = len(tr)
    n_te = len(te)

    tri_r, tri_c = np.triu_indices(n_tr)
    n_tri = len(tri_r)
    tri_w = np.where(tri_r == tri_c, 1.0, 2.0)
    ones = np.ones(n_tr, dtype=np.float64)

    out = np.empty((n_perms, n_subj, n_cells), dtype=np.float64)

    for c0 in range(0, n_cells, cell_chunk):
        c1 = min(n_cells, c0 + cell_chunk)
        c_loc = c1 - c0
        Q_tri = np.empty((c_loc * n_alphas, n_tri), dtype=np.float64)
        M_all = np.empty((c_loc, n_alphas, n_te, n_tr), dtype=np.float64)

        for ci_loc in range(c_loc):
            X = np.asarray(X_list[c0 + ci_loc], dtype=np.float64)
            Xtr0 = X[tr] - X[tr].mean(axis=0, keepdims=True)
            Xte0 = X[te] - X[tr].mean(axis=0, keepdims=True)
            Kc_tr = Xtr0 @ Xtr0.T
            Kc_tr = 0.5 * (Kc_tr + Kc_tr.T)
            Kc_te = Xte0 @ Xtr0.T

            eigvals, U = np.linalg.eigh(Kc_tr)
            S2 = np.maximum(eigvals, 0.0)
            U2 = U ** 2
            U_1 = U.T @ ones
            Kc_te_U = Kc_te @ U

            for k, a in enumerate(alphas):
                a = float(a)
                inv = 1.0 / (S2 + a)
                d = U2 @ inv - (U @ (inv * U_1)) / n_tr
                R_a = (U * inv[None, :]) @ U.T
                A_a = R_a / d[:, None]
                Q_a = A_a.T @ A_a
                Q_tri[ci_loc * n_alphas + k] = Q_a[tri_r, tri_c] * tri_w
                M_all[ci_loc, k] = (Kc_te_U * inv[None, :]) @ U.T

        for si, s in enumerate(subjects):
            Ys = Y_all[:, subject_slices[s]]
            for b0 in range(0, n_perms, perm_chunk):
                b1 = min(n_perms, b0 + perm_chunk)
                b_loc = b1 - b0
                Yc_list = []
                ym_list = []
                Yte_list = []
                K_tri = np.empty((n_tri, b_loc), dtype=np.float64)
                for bi_loc, p in enumerate(perms[b0:b1]):
                    Yp = Ys[p]
                    Y_tr = Yp[tr]
                    ym = Y_tr.mean(axis=0)
                    Yc = Y_tr - ym
                    Yc_list.append(Yc)
                    ym_list.append(ym)
                    Yte_list.append(Yp[te])
                    G = Yc @ Yc.T
                    K_tri[:, bi_loc] = G[tri_r, tri_c]

                sse = (Q_tri @ K_tri).reshape(c_loc, n_alphas, b_loc)
                best_a = np.argmin(sse, axis=1)
                for ci_loc in range(c_loc):
                    for bi_loc in range(b_loc):
                        pred = M_all[ci_loc, best_a[ci_loc, bi_loc]] @ Yc_list[bi_loc] + ym_list[bi_loc]
                        out[b0 + bi_loc, si, c0 + ci_loc] = float(
                            np.nanmedian(pearsonr_1e8(pred, Yte_list[bi_loc]))
                        )

    return out


def eval_fold_batched_nulls(
    cell_specs: list[Any],
    Y_all: np.ndarray,
    tr: np.ndarray,
    te: np.ndarray,
    subject_slices: Mapping[str, slice],
    perms: list[np.ndarray],
    alphas: np.ndarray = UPSTREAM_ALPHAS,
    row_idx: np.ndarray | None = None,
    perm_chunk: int = 22,
    gcv_dtype: type = np.float32,
) -> np.ndarray:
    """Evaluate exact per-subject RidgeGCV fold medians [n_perms, n_subj, n_cells] in minimal RAM.

    Loads cells lazily one at a time when cell_specs contains (npy_path, layer_idx) tuples,
    uses exact float64 kernel eigh and float64 predictions/Pearson r, and optionally runs the
    batched low-rank BLAS GCV MSE pass in float32 (verified ~1e-7 max diff vs float64).
    """
    Y_all = np.asarray(Y_all, dtype=np.float64)
    subjects = sorted(subject_slices)
    subj_slices_list = [subject_slices[s] for s in subjects]
    n_subj = len(subjects)
    n_cells = len(cell_specs)
    n_alphas = len(alphas)
    n_perms = len(perms)
    n_tr = len(tr)
    n_te = len(te)
    V_tot = Y_all.shape[1]
    ones = np.ones(n_tr, dtype=np.float64)

    out = np.empty((n_perms, n_subj, n_cells), dtype=np.float64)

    for ci, spec in enumerate(cell_specs):
        if isinstance(spec, tuple) and len(spec) == 2:
            fpath, li = spec
            arr = np.load(fpath, mmap_mode="r")
            X = np.asarray(arr[li][row_idx] if row_idx is not None else arr[li], dtype=np.float64)
            del arr
        else:
            X_raw = np.asarray(spec, dtype=np.float64)
            X = X_raw[row_idx] if row_idx is not None else X_raw

        xm = X[tr].mean(axis=0, keepdims=True)
        Xtr0 = X[tr] - xm
        Xte0 = X[te] - xm
        del X
        Kc_tr = Xtr0 @ Xtr0.T
        Kc_tr = 0.5 * (Kc_tr + Kc_tr.T)
        Kc_te = Xte0 @ Xtr0.T
        del Xtr0, Xte0

        eigvals, U = np.linalg.eigh(Kc_tr)
        del Kc_tr
        S2 = np.maximum(eigvals, 0.0)
        keep = S2 > 1e-10
        if np.any(keep):
            Ur = U[:, keep]
            S2r = S2[keep]
            Kte_Ur = Kc_te @ Ur
        else:
            Ur = np.zeros((n_tr, 0), dtype=np.float64)
            S2r = np.zeros(0, dtype=np.float64)
            Kte_Ur = np.zeros((n_te, 0), dtype=np.float64)
        del Kc_te

        U2 = U ** 2
        U_1 = U.T @ ones
        d_list = []
        M_list = []
        for a in alphas:
            a_f64 = float(a)
            inv = 1.0 / (S2 + a_f64)
            d = (U2 @ inv - (U @ (inv * U_1)) / n_tr)[:, None]
            d_list.append(d)
            if Ur.shape[1] > 0:
                M_list.append((Kte_Ur * (1.0 / (S2r + a_f64))[None, :]) @ Ur.T)
            else:
                M_list.append(np.zeros((n_te, n_tr), dtype=np.float64))
        del U, U2, U_1, Kte_Ur

        Ur_d = np.ascontiguousarray(Ur.astype(gcv_dtype, copy=False))
        UrT_d = np.ascontiguousarray(Ur_d.T)
        S2r_d = S2r.astype(gcv_dtype, copy=False)
        d_d = [d.astype(gcv_dtype, copy=False) for d in d_list]
        del Ur, S2r, d_list

        w_list = [
            ((gcv_dtype(1.0) / (S2r_d + gcv_dtype(a))) - (gcv_dtype(1.0) / gcv_dtype(a)))[:, None]
            for a in alphas
        ]
        inv_a_list = [gcv_dtype(1.0) / gcv_dtype(a) for a in alphas]

        for b0 in range(0, n_perms, perm_chunk):
            b1 = min(n_perms, b0 + perm_chunk)
            B = b1 - b0
            Ytr_f64 = np.empty((n_tr, B, V_tot), dtype=np.float64)
            Yte_f64 = np.empty((n_te, B, V_tot), dtype=np.float64)
            for bi, p in enumerate(perms[b0:b1]):
                Yp = Y_all[p]
                Ytr_f64[:, bi, :] = Yp[tr]
                Yte_f64[:, bi, :] = Yp[te]
            ym_f64 = Ytr_f64.mean(axis=0, keepdims=True)
            Yc_f64 = Ytr_f64 - ym_f64
            del Ytr_f64

            Yc_d = np.ascontiguousarray(Yc_f64.reshape(n_tr, B * V_tot).astype(gcv_dtype, copy=False))
            UtY = (UrT_d @ Yc_d) if Ur_d.shape[1] > 0 else None

            mses = np.empty((n_alphas, B, n_subj), dtype=np.float64)
            for ai in range(n_alphas):
                if UtY is not None:
                    c = Ur_d @ (w_list[ai] * UtY) + Yc_d * inv_a_list[ai]
                else:
                    c = Yc_d * inv_a_list[ai]
                looe2 = ((c / d_d[ai]) ** 2).reshape(n_tr, B, V_tot)
                for si, sl in enumerate(subj_slices_list):
                    mses[ai, :, si] = looe2[:, :, sl].mean(axis=(0, 2))
            del Yc_d, UtY

            best_a = np.argmin(mses, axis=0)  # [B, n_subj]
            for bi in range(B):
                for si, sl in enumerate(subj_slices_list):
                    pred = M_list[int(best_a[bi, si])] @ Yc_f64[:, bi, sl] + ym_f64[0, bi, sl]
                    out[b0 + bi, si, ci] = float(np.nanmedian(pearsonr_1e8(pred, Yte_f64[:, bi, sl])))

    return out


def _standardize_pair(Xtr: np.ndarray, Xte: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (Xtr - m) / sd, (Xte - m) / sd


def _kernel_hat_matrices(Xtr: np.ndarray, Xte: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    """Compute exact centered ridge hat matrices M_a [A, n_te, n_tr] via kernel eigh."""
    xm = Xtr.mean(axis=0, keepdims=True)
    Xc = Xtr - xm
    Xc_te = Xte - xm
    K_tr = Xc @ Xc.T
    K_tr = 0.5 * (K_tr + K_tr.T)
    K_te = Xc_te @ Xc.T
    eigvals, U = np.linalg.eigh(K_tr)
    S2 = np.maximum(eigvals, 0.0)
    K_te_U = K_te @ U
    out = np.empty((len(alphas), Xte.shape[0], Xtr.shape[0]), dtype=np.float64)
    for i, a in enumerate(alphas):
        out[i] = (K_te_U * (1.0 / (S2 + float(a)))[None, :]) @ U.T
    return out


def _pearson_cols_1e12(P: np.ndarray, Y: np.ndarray) -> np.ndarray:
    P = P - P.mean(axis=0)
    Y = Y - Y.mean(axis=0)
    den = np.sqrt((P ** 2).sum(axis=0) * (Y ** 2).sum(axis=0))
    return np.where(den < 1e-12, 0.0, (P * Y).sum(axis=0) / np.where(den < 1e-12, 1.0, den))


def fast_encode_eigh_score(
    X: np.ndarray,
    Y_list: list[np.ndarray],
    groups: np.ndarray,
    alphas: np.ndarray = 10.0 ** np.arange(0, 7),
    n_outer: int = 8,
    n_inner: int = 4,
) -> np.ndarray:
    """Exact standardized nested GroupKFold ridge scoring matching fast_encode.py via kernel eigh."""
    from sklearn.model_selection import GroupKFold  # noqa: PLC0415

    X = np.asarray(X, dtype=np.float64)
    groups = np.asarray(groups)
    n_y = len(Y_list)
    n_a = len(alphas)
    fold_meds = np.empty((n_y, n_outer), dtype=np.float64)

    for fi, (tr, te) in enumerate(GroupKFold(n_splits=n_outer).split(X, groups=groups)):
        Xtr, Xte = _standardize_pair(X[tr], X[te])
        M_outer = _kernel_hat_matrices(Xtr, Xte, alphas)
        inner_ops = []
        for itr, ite in GroupKFold(n_splits=n_inner).split(Xtr, groups=groups[tr]):
            a, b = _standardize_pair(Xtr[itr], Xtr[ite])
            inner_ops.append((itr, ite, _kernel_hat_matrices(a, b, alphas)))

        for yi, Y in enumerate(Y_list):
            Y_tr = Y[tr]
            Y_te = Y[te]
            r2 = np.zeros(n_a, dtype=np.float64)
            for itr, ite, M_in in inner_ops:
                Y_itr = Y_tr[itr]
                Y_ite = Y_tr[ite]
                ym_in = Y_itr.mean(axis=0)
                Yc_in = Y_itr - ym_in
                sst = np.maximum(((Y_ite - Y_ite.mean(axis=0)) ** 2).sum(axis=0), 1e-12)
                for k in range(n_a):
                    pred_in = M_in[k] @ Yc_in + ym_in
                    sse = ((Y_ite - pred_in) ** 2).sum(axis=0)
                    r2[k] += float(np.mean(1.0 - sse / sst))
            best_idx = int(np.argmax(r2))
            ym_out = Y_tr.mean(axis=0)
            pred_out = M_outer[best_idx] @ (Y_tr - ym_out) + ym_out
            fold_meds[yi, fi] = float(np.nanmedian(_pearson_cols_1e12(pred_out, Y_te)))

    return fold_meds.mean(axis=1)


def circular_shift_within_story(
    stories: np.ndarray,
    rng: np.random.Generator,
    min_shift: int = 15,
) -> np.ndarray:
    """Return index permutation applying a random circular shift (>= min_shift) inside each story block."""
    stories_arr = np.asarray([str(s) for s in stories])
    perm = np.arange(len(stories_arr), dtype=np.int64)
    for st in sorted(set(stories_arr.tolist())):
        idx = np.where(stories_arr == st)[0]
        n = len(idx)
        if n < 2 * min_shift:
            raise ValueError(f"Story {st!r} has length {n} < 2 * min_shift ({2 * min_shift})")
        shift = int(rng.integers(min_shift, n - min_shift + 1))
        perm[idx] = np.roll(idx, shift)
    return perm


def make_length_trimmed_block_perm(
    stories: np.ndarray,
    rng: np.random.Generator,
    derangement: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Permute stories of unequal lengths, trimming each (dst, src) pair to min(len_dst, len_src) TRs.

    Returns (perm_indices, valid_mask) where valid_mask[t] is True for kept contiguous prefix TRs.
    Tail TRs beyond min(len_dst, len_src) have valid_mask=False and perm_indices[t]=t (ignored when masked).
    """
    stories_arr = np.asarray([str(s) for s in stories])
    uniq = sorted(set(stories_arr.tolist()))
    story_idx = {st: np.where(stories_arr == st)[0] for st in uniq}
    k = len(uniq)
    if derangement and k >= 2:
        while True:
            order = rng.permutation(k)
            if not np.any(order == np.arange(k)):
                break
    else:
        order = rng.permutation(k)

    perm = np.arange(len(stories_arr), dtype=np.int64)
    valid = np.zeros(len(stories_arr), dtype=bool)
    for dst_pos, src_pos in enumerate(order):
        dst_idx = story_idx[uniq[dst_pos]]
        src_idx = story_idx[uniq[src_pos]]
        m = min(len(dst_idx), len(src_idx))
        perm[dst_idx[:m]] = src_idx[:m]
        valid[dst_idx[:m]] = True
    return perm, valid


def make_fixed_prefix_indices(stories: np.ndarray, prefix_len: int | None = None) -> np.ndarray:
    """Return contiguous prefix indices keeping the first prefix_len TRs of every story (default: min length)."""
    stories_arr = np.asarray([str(s) for s in stories])
    uniq = sorted(set(stories_arr.tolist()))
    story_idx = {st: np.where(stories_arr == st)[0] for st in uniq}
    if prefix_len is None:
        prefix_len = min(len(v) for v in story_idx.values())
    kept = []
    for st in uniq:
        idx = story_idx[st]
        if len(idx) < prefix_len:
            raise ValueError(f"Story {st!r} shorter than prefix_len={prefix_len}")
        kept.append(idx[:prefix_len])
    return np.sort(np.concatenate(kept))


def load_brainscore_assembly_xy(
    nc_path: str | Path,
    subject_col: str,
    group_col: str,
    stimulus_order_by_group: bool = False,
) -> dict[str, Any]:
    """Optional xarray loader returning aligned Y_all [N, V], contiguous subject_slices, and metadata."""
    import xarray as xr  # noqa: PLC0415

    ds = xr.open_dataset(str(nc_path))
    data_var = "data" if "data" in ds.data_vars else list(ds.data_vars)[0]
    da = ds[data_var]
    if "presentation" not in da.dims or "neuroid" not in da.dims:
        da = da.transpose("presentation", "neuroid")

    groups_raw = np.asarray([str(g) for g in da[group_col].values])
    stim_ids_raw = np.asarray([str(s) for s in da["stimulus_id"].values])
    if stimulus_order_by_group:
        # Sort stably by group then timepoint_value if present, else stimulus_id
        order_keys = []
        if "timepoint_value" in da.coords:
            tp = np.asarray(da["timepoint_value"].values, dtype=np.float64)
            order_keys = sorted(range(len(groups_raw)), key=lambda i: (groups_raw[i], tp[i], stim_ids_raw[i]))
        elif "word_num" in da.coords:
            wn = np.asarray(da["word_num"].values, dtype=np.int64)
            order_keys = sorted(range(len(groups_raw)), key=lambda i: (groups_raw[i], wn[i], stim_ids_raw[i]))
        else:
            order_keys = sorted(range(len(groups_raw)), key=lambda i: (groups_raw[i], stim_ids_raw[i]))
        da = da.isel(presentation=order_keys)

    Y_raw = np.asarray(da.values, dtype=np.float64)
    subj_raw = np.asarray([str(s) for s in da[subject_col].values])
    subjects = sorted(set(subj_raw.tolist()))

    # Reorder neuroid axis into contiguous sorted-subject blocks (preserving order within subject)
    neuroid_order = np.concatenate([np.where(subj_raw == s)[0] for s in subjects])
    Y_all = Y_raw[:, neuroid_order]
    subj_vec = subj_raw[neuroid_order]
    subj_slices: dict[str, slice] = {}
    cursor = 0
    for s in subjects:
        cnt = int(np.sum(subj_vec == s))
        subj_slices[s] = slice(cursor, cursor + cnt)
        cursor += cnt

    out = {
        "Y_all": Y_all,
        "subjects": subjects,
        "subj_vec": subj_vec,
        "subj_slices": subj_slices,
        "groups": np.asarray([str(g) for g in da[group_col].values]),
        "stimulus_ids": np.asarray([str(s) for s in da["stimulus_id"].values]),
        "n_nan": int(np.isnan(Y_all).sum()),
        "total_cells": int(Y_all.size),
        "neuroid_order": neuroid_order,
    }
    for coord in ("stimulus", "timepoint_value", "word_num", "roi", "sentence_id", "story"):
        if coord in da.coords:
            out[coord] = np.asarray(da[coord].values)
    for coord in ("roi", "fROI_area", "region", "hemisphere", "electrode"):
        if coord in da.coords and da[coord].dims == ("neuroid",):
            out[f"neuroid_{coord}"] = np.asarray([str(x) for x in da[coord].values])[neuroid_order]
    return out
