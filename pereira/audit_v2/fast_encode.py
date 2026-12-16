"""Exact SVD-cached encoding engine matching pereira/encode.py to < 1e-12, plus uncertainty helpers."""
from dataclasses import dataclass
import numpy as np
from sklearn.model_selection import GroupKFold

ALPHAS = 10.0 ** np.arange(0, 7)
OUTER, INNER = 5, 4


def _standardize(Xtr: np.ndarray, Xte: np.ndarray):
    m = Xtr.mean(0)
    sd = Xtr.std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (Xtr - m) / sd, (Xte - m) / sd


def _hat_matrices(Xtr: np.ndarray, Xte: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    """Compute centered ridge linear operators M_a [A, n_te, n_tr] such that
    pred[a] = M_a @ (Ytr - Ytr.mean(0)) + Ytr.mean(0) == encode._ridge_preds(Xtr, Ytr, Xte, alphas).
    """
    xm = Xtr.mean(0)
    U, S, Vt = np.linalg.svd(Xtr - xm, full_matrices=False)
    XcVt = (Xte - xm) @ Vt.T  # [n_te, k]
    out = np.empty((len(alphas), Xte.shape[0], Xtr.shape[0]), dtype=np.float64)
    for i, a in enumerate(alphas):
        w = S / (S ** 2 + a)
        out[i] = (XcVt * w[None, :]) @ U.T
    return out


def _mean_r2(pred: np.ndarray, Y: np.ndarray) -> float:
    sse = ((Y - pred) ** 2).sum(0)
    sst = ((Y - Y.mean(0)) ** 2).sum(0)
    return float(np.mean(1.0 - sse / np.maximum(sst, 1e-12)))


def _pearson_cols(P: np.ndarray, Y: np.ndarray) -> np.ndarray:
    P = P - P.mean(0)
    Y = Y - Y.mean(0)
    den = np.sqrt((P ** 2).sum(0) * (Y ** 2).sum(0))
    return np.where(den < 1e-12, 0.0, (P * Y).sum(0) / np.where(den < 1e-12, 1.0, den))


@dataclass
class FoldCache:
    tr: np.ndarray
    te: np.ndarray
    M_outer: np.ndarray       # [A, n_te, n_tr]
    inner_splits: list        # list of (itr, ite, M_inner [A, n_ite, n_itr])


def build_cv_cache(X: np.ndarray, groups: np.ndarray, alphas: np.ndarray = ALPHAS, n_outer: int = OUTER, n_inner: int = INNER):
    """Precompute outer and inner ridge hat matrices for feature matrix X [N, D]."""
    X = np.asarray(X, dtype=np.float64)
    groups = np.asarray(groups)
    folds = []
    for tr, te in GroupKFold(n_splits=n_outer).split(X, groups=groups):
        Xtr, Xte = _standardize(X[tr], X[te])
        M_outer = _hat_matrices(Xtr, Xte, alphas)
        inner_splits = []
        for itr, ite in GroupKFold(n_splits=n_inner).split(Xtr, groups=groups[tr]):
            a, b = _standardize(Xtr[itr], Xtr[ite])
            M_inner = _hat_matrices(a, b, alphas)
            inner_splits.append((itr, ite, M_inner))
        folds.append(FoldCache(tr=tr, te=te, M_outer=M_outer, inner_splits=inner_splits))
    return folds


def score_from_cache(folds, Y: np.ndarray, alphas: np.ndarray = ALPHAS, return_details: bool = False):
    """Evaluate subject_score using precomputed FoldCache. Matches encode.subject_score to < 1e-12."""
    fold_medians = []
    chosen_alphas = []
    oof_preds = np.empty_like(Y, dtype=np.float64) if return_details else None
    per_fold_r_voxels = [] if return_details else None

    for f in folds:
        Y_tr = Y[f.tr]
        Y_te = Y[f.te]
        r2 = np.zeros(len(alphas), dtype=np.float64)
        for itr, ite, M_in in f.inner_splits:
            Y_itr = Y_tr[itr]
            Y_ite = Y_tr[ite]
            ym_in = Y_itr.mean(0)
            Yc_in = Y_itr - ym_in
            sst = np.maximum(((Y_ite - Y_ite.mean(0)) ** 2).sum(0), 1e-12)
            for k in range(len(alphas)):
                pred_in = M_in[k] @ Yc_in + ym_in
                sse = ((Y_ite - pred_in) ** 2).sum(0)
                r2[k] += float(np.mean(1.0 - sse / sst))
        best_idx = int(np.argmax(r2))
        ym_out = Y_tr.mean(0)
        pred_out = f.M_outer[best_idx] @ (Y_tr - ym_out) + ym_out
        r_vec = _pearson_cols(pred_out, Y_te)
        fold_medians.append(float(np.nanmedian(r_vec)))
        if return_details:
            chosen_alphas.append(float(alphas[best_idx]))
            oof_preds[f.te] = pred_out
            per_fold_r_voxels.append(r_vec)

    score = float(np.mean(fold_medians))
    if not return_details:
        return score
    return {
        "score": score,
        "fold_medians": fold_medians,
        "chosen_alphas": chosen_alphas,
        "oof_preds": oof_preds,
        "per_fold_r_voxels": per_fold_r_voxels,
    }
