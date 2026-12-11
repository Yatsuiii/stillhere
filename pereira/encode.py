"""Cross-validated ridge encoding of Pereira 2018 language-network voxels (PREREG.md sections 1, 4 and 9). Numpy only."""
import numpy as np
from sklearn.model_selection import GroupKFold

ALPHAS = 10.0 ** np.arange(0, 7)       # 7 values, PREREG section 4
OUTER, INNER = 5, 4


def load_experiment(nc_path, experiment):
    """Returns sentences [N], stories [N], {subject: [N, V] finite voxels only}. Nothing is selected beyond dropping non-finite voxels."""
    import xarray as xr
    ds = xr.open_dataset(nc_path)
    rows = ds["experiment"].values == experiment
    data = ds["data"].values[rows]
    subj = ds["subject"].values
    out = {}
    for s in sorted(set(subj)):
        x = data[:, subj == s]
        ok = np.isfinite(x).all(axis=0)
        if ok.sum() >= 50:
            out[str(s)] = x[:, ok]
    return ds["sentence"].values[rows], ds["story"].values[rows], out


def _standardize(Xtr, Xte):
    m = Xtr.mean(0); sd = Xtr.std(0); sd = np.where(sd < 1e-8, 1.0, sd)
    return (Xtr - m) / sd, (Xte - m) / sd


def _ridge_preds(Xtr, Ytr, Xte, alphas):
    """Ridge for every alpha from one SVD. Returns [A, n_test, V]."""
    xm = Xtr.mean(0); ym = Ytr.mean(0)
    U, S, Vt = np.linalg.svd(Xtr - xm, full_matrices=False)
    UtY = U.T @ (Ytr - ym)
    Xc = Xte - xm
    out = np.empty((len(alphas), Xte.shape[0], Ytr.shape[1]))
    for i, a in enumerate(alphas):
        out[i] = Xc @ (Vt.T @ ((S / (S ** 2 + a))[:, None] * UtY)) + ym
    return out


def _mean_r2(pred, Y):
    sse = ((Y - pred) ** 2).sum(0); sst = ((Y - Y.mean(0)) ** 2).sum(0)
    return float(np.mean(1.0 - sse / np.maximum(sst, 1e-12)))


def _pearson_cols(P, Y):
    P = P - P.mean(0); Y = Y - Y.mean(0)
    den = np.sqrt((P ** 2).sum(0) * (Y ** 2).sum(0))
    return np.where(den < 1e-12, 0.0, (P * Y).sum(0) / np.where(den < 1e-12, 1.0, den))   # constant prediction -> r = 0 (PREREG 10)


def subject_score(X, Y, groups):
    """Mean over the outer folds of the median-over-voxels Pearson r on that fold's test sentences (PREREG section 9).
    X [N, D] features, Y [N, V] brain, groups [N] story labels."""
    rs = []
    for tr, te in GroupKFold(n_splits=OUTER).split(X, groups=groups):
        Xtr, Xte = _standardize(X[tr], X[te])
        inner = list(GroupKFold(n_splits=INNER).split(Xtr, groups=groups[tr]))
        r2 = np.zeros(len(ALPHAS))
        for itr, ite in inner:
            a, b = _standardize(Xtr[itr], Xtr[ite])
            p = _ridge_preds(a, Y[tr][itr], b, ALPHAS)
            r2 += np.array([_mean_r2(p[k], Y[tr][ite]) for k in range(len(ALPHAS))])
        best = ALPHAS[int(np.argmax(r2))]
        pred = _ridge_preds(Xtr, Y[tr], Xte, [best])[0]
        rs.append(np.nanmedian(_pearson_cols(pred, Y[te])))
    return float(np.mean(rs))
