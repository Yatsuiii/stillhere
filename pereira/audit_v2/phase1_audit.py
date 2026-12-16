"""Phase 1 local audit for Pereira 2018 per-person vs leave-one-out Brain-Score analysis."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import xarray as xr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
PEREIRA_DIR = REPO_ROOT / "pereira"
sys.path.insert(0, str(PEREIRA_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import encode  # noqa: E402
import features  # noqa: E402
import paths  # noqa: E402
import ranking  # noqa: E402


def file_hashes(path: Path) -> dict:
    h1 = hashlib.sha1()
    h256 = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h1.update(chunk)
            h256.update(chunk)
    return {"bytes": path.stat().st_size, "sha1": h1.hexdigest(), "sha256": h256.hexdigest()}


def inspect_dataset(nc_path: Path, cache_root: Path) -> dict:
    ds = xr.open_dataset(nc_path)
    info = {
        "nc_file": file_hashes(nc_path),
        "dims": {k: int(v) for k, v in ds.sizes.items()},
        "data_dtype": str(ds["data"].dtype),
        "coords": {
            k: {"dims": list(v.dims), "dtype": str(v.dtype), "shape": list(v.shape)}
            for k, v in ds.coords.items()
        },
        "experiments": {},
    }

    exps = ds["experiment"].values
    all_subj = ds["subject"].values
    unique_subjects = sorted(set(str(s) for s in all_subj))

    subj_overlap = {}
    for exp_name in ("243sentences", "384sentences"):
        rows = exps == exp_name
        data = ds["data"].values[rows]
        sentences = [str(s) for s in ds["sentence"].values[rows]]
        stories = [str(s) for s in ds["story"].values[rows]]
        passages = [str(s) for s in ds["passage_label"].values[rows]]
        passage_idx = [int(x) for x in ds["passage_index"].values[rows]]
        passage_cat = [str(s) for s in ds["passage_category"].values[rows]]

        # Word counts and story/passage structure
        wc = np.array([len(s.split()) for s in sentences], dtype=np.float64)
        uniq_stories = sorted(set(stories))
        story_counts = {st: stories.count(st) for st in uniq_stories}
        uniq_passages = sorted(set(passages))
        passage_counts = {p: passages.count(p) for p in uniq_passages}

        # Between-story R^2 of word count
        wc_centered = wc - wc.mean()
        sst_wc = float(np.sum(wc_centered ** 2))
        ssb_story = sum(
            stories.count(st) * (np.mean(wc[np.array(stories) == st]) - wc.mean()) ** 2
            for st in uniq_stories
        )
        ssb_passage = sum(
            passages.count(p) * (np.mean(wc[np.array(passages) == p]) - wc.mean()) ** 2
            for p in uniq_passages
        )

        # Subject-level neuroid audit
        subjects_info = {}
        kept_subjects = []
        dropped_nonzero = []
        rois = ds["roi"].values if "roi" in ds.coords else None
        for s in unique_subjects:
            mask = all_subj == s
            n_total = int(mask.sum())
            x = data[:, mask]
            finite_mask = np.isfinite(x).all(axis=0)
            n_finite = int(finite_mask.sum())
            n_any_nan = n_total - n_finite
            if 0 < n_finite < 50:
                dropped_nonzero.append({"subject": s, "finite": n_finite, "total": n_total})
            if n_finite >= 50:
                kept_subjects.append(s)
                Y = x[:, finite_mask].astype(np.float64)
                # Voxel correlation & PCA diagnostics
                Yc = Y - Y.mean(axis=0, keepdims=True)
                norms = np.linalg.norm(Yc, axis=0)
                valid_v = norms > 1e-12
                Yn = Yc[:, valid_v] / norms[valid_v]
                # Correlation matrix via SVD to avoid unnecessary memory issues
                _, svals, _ = np.linalg.svd(Yn, full_matrices=False)
                eigs = svals ** 2
                total_var = float(eigs.sum())
                eff_rank = float((total_var ** 2) / np.sum(eigs ** 2)) if total_var > 0 else 0.0
                # Mean pairwise off-diagonal correlation using column sum identity:
                # 1^T R 1 = ||sum_j Yn[:,j]||^2; diag sum = p
                p = Yn.shape[1]
                sum_corr = float(np.sum(Yn.sum(axis=1) ** 2))
                mean_offdiag_r = (sum_corr - p) / (p * (p - 1)) if p > 1 else 0.0
                # Median off-diagonal correlation on full matrix (p <= ~7000)
                if p <= 8000:
                    R = Yn.T @ Yn
                    iu = np.triu_indices(p, k=1)
                    off = R[iu]
                    median_offdiag_r = float(np.median(off))
                    mean_abs_offdiag_r = float(np.mean(np.abs(off)))
                else:
                    median_offdiag_r = None
                    mean_abs_offdiag_r = None
                # Correlation of word count with brain PC1
                u1, _, _ = np.linalg.svd(Yc, full_matrices=False)
                pc1 = u1[:, 0]
                pc1_wc_r = float(abs(np.corrcoef(pc1, wc)[0, 1]))
                roi_counts = {}
                if rois is not None:
                    for rv in rois[mask][finite_mask]:
                        rv_s = str(rv)
                        roi_counts[rv_s] = roi_counts.get(rv_s, 0) + 1
                subjects_info[s] = {
                    "total_neuroids": n_total,
                    "finite_neuroids": n_finite,
                    "nan_neuroids": n_any_nan,
                    "zero_var_voxels": int((~valid_v).sum()),
                    "top1_var_ratio": float(eigs[0] / total_var),
                    "top5_var_ratio": float(eigs[:5].sum() / total_var),
                    "effective_rank": eff_rank,
                    "mean_pairwise_voxel_r": mean_offdiag_r,
                    "median_pairwise_voxel_r": median_offdiag_r,
                    "mean_abs_pairwise_voxel_r": mean_abs_offdiag_r,
                    "pc1_abs_corr_with_word_count": pc1_wc_r,
                    "roi_counts": roi_counts,
                }
            else:
                subjects_info[s] = {
                    "total_neuroids": n_total,
                    "finite_neuroids": n_finite,
                    "nan_neuroids": n_any_nan,
                }

        # Cached feature hashes and exact sentence-order check
        feat_dir = cache_root / exp_name / "features"
        feat_audit = {}
        for m in features.MODELS:
            npy_p = feat_dir / f"{m}.npy"
            txt_p = feat_dir / f"{m}.sentences.txt"
            arr = np.load(npy_p)
            txt_lines = txt_p.read_text(encoding="utf-8").split("\n")
            zero_var_layers = {}
            for li in range(arr.shape[0]):
                sd = arr[li].std(axis=0)
                n_zv = int((sd < 1e-8).sum())
                if n_zv > 0:
                    zero_var_layers[str(li)] = n_zv
            feat_audit[m] = {
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "npy_sha256": file_hashes(npy_p)["sha256"],
                "sentences_exact_match": (txt_lines == sentences),
                "n_sentences_txt": len(txt_lines),
                "finite": bool(np.isfinite(arr).all()),
                "zero_var_cols_by_layer": zero_var_layers,
            }

        subj_overlap[exp_name] = kept_subjects
        info["experiments"][exp_name] = {
            "n_sentences": len(sentences),
            "n_unique_sentences": len(set(sentences)),
            "word_count_stats": {
                "min": int(wc.min()),
                "median": float(np.median(wc)),
                "max": int(wc.max()),
                "mean": float(wc.mean()),
                "sd": float(wc.std()),
                "r2_explained_by_story": float(ssb_story / sst_wc),
                "r2_explained_by_passage": float(ssb_passage / sst_wc),
            },
            "n_stories": len(uniq_stories),
            "story_size_min_max": [min(story_counts.values()), max(story_counts.values())],
            "story_sizes": story_counts,
            "n_passages": len(uniq_passages),
            "passage_size_min_max": [min(passage_counts.values()), max(passage_counts.values())],
            "n_passage_categories": len(set(passage_cat)),
            "kept_subjects": kept_subjects,
            "dropped_nonzero_subjects_under_50_filter": dropped_nonzero,
            "subjects": subjects_info,
            "features": feat_audit,
        }

    s243 = set(subj_overlap["243sentences"])
    s384 = set(subj_overlap["384sentences"])
    info["subject_overlap"] = {
        "243_only": sorted(s243 - s384),
        "384_only": sorted(s384 - s243),
        "both": sorted(s243 & s384),
        "n_both": len(s243 & s384),
    }
    return info


def sklearn_reference_score(X: np.ndarray, Y: np.ndarray, groups: np.ndarray) -> float:
    """Independent sklearn StandardScaler + Ridge implementation of encode.subject_score."""
    alphas = 10.0 ** np.arange(0, 7)
    outer_cv = GroupKFold(n_splits=5)
    inner_cv = GroupKFold(n_splits=4)
    fold_medians = []
    for tr, te in outer_cv.split(X, groups=groups):
        sc_outer = StandardScaler(with_mean=True, with_std=True)
        Xtr = sc_outer.fit_transform(X[tr])
        Xte = sc_outer.transform(X[te])
        # Match encode._standardize sd < 1e-8 -> 1.0 behavior for constant cols (StandardScaler already sets scale_=1.0 for 0 std)
        r2_sum = np.zeros(len(alphas), dtype=np.float64)
        for itr, ite in inner_cv.split(Xtr, groups=groups[tr]):
            sc_in = StandardScaler(with_mean=True, with_std=True)
            a = sc_in.fit_transform(Xtr[itr])
            b = sc_in.transform(Xtr[ite])
            Y_itr = Y[tr][itr]
            Y_ite = Y[tr][ite]
            sst = np.maximum(((Y_ite - Y_ite.mean(axis=0)) ** 2).sum(axis=0), 1e-12)
            for k, alpha in enumerate(alphas):
                reg = Ridge(alpha=float(alpha), fit_intercept=True, solver="svd")
                reg.fit(a, Y_itr)
                pred = reg.predict(b)
                sse = ((Y_ite - pred) ** 2).sum(axis=0)
                r2_sum[k] += float(np.mean(1.0 - sse / sst))
        best_alpha = float(alphas[int(np.argmax(r2_sum))])
        reg_outer = Ridge(alpha=best_alpha, fit_intercept=True, solver="svd")
        reg_outer.fit(Xtr, Y[tr])
        pred_outer = reg_outer.predict(Xte)
        # Pearson r per voxel
        P = pred_outer - pred_outer.mean(axis=0)
        Yt = Y[te] - Y[te].mean(axis=0)
        den = np.sqrt((P ** 2).sum(axis=0) * (Yt ** 2).sum(axis=0))
        r_vec = np.where(den < 1e-12, 0.0, (P * Yt).sum(axis=0) / np.where(den < 1e-12, 1.0, den))
        fold_medians.append(float(np.nanmedian(r_vec)))
    return float(np.mean(fold_medians))


def single_standardize_subject_score(X: np.ndarray, Y: np.ndarray, groups: np.ndarray) -> float:
    """Variant fitting inner scaler on raw X[tr][itr] instead of double-standardizing Xtr[itr]."""
    rs = []
    for tr, te in GroupKFold(n_splits=5).split(X, groups=groups):
        Xtr, Xte = encode._standardize(X[tr], X[te])
        r2 = np.zeros(len(encode.ALPHAS))
        for itr, ite in GroupKFold(n_splits=4).split(Xtr, groups=groups[tr]):
            a, b = encode._standardize(X[tr][itr], X[tr][ite])
            p = encode._ridge_preds(a, Y[tr][itr], b, encode.ALPHAS)
            r2 += np.array([encode._mean_r2(p[k], Y[tr][ite]) for k in range(len(encode.ALPHAS))])
        best = encode.ALPHAS[int(np.argmax(r2))]
        pred = encode._ridge_preds(Xtr, Y[tr], Xte, [best])[0]
        rs.append(np.nanmedian(encode._pearson_cols(pred, Y[te])))
    return float(np.mean(rs))


def verify_ridge_and_double_std(nc_path: Path, cache_root: Path) -> dict:
    # 1. Synthetic d < n and d > n ridge check
    rng = np.random.default_rng(42)
    synth_checks = {}
    for label, (n, d, v) in [("d_lt_n", (100, 20, 15)), ("d_gt_n", (80, 150, 15))]:
        X = rng.standard_normal((n, d))
        W = rng.standard_normal((d, v)) * 0.3
        Y = X @ W + 0.5 * rng.standard_normal((n, v))
        g = np.repeat(np.arange(10), n // 10).astype(str)
        # Direct _ridge_preds vs sklearn Ridge on single train/test split
        Xtr, Xte = encode._standardize(X[:60], X[60:])
        p_enc = encode._ridge_preds(Xtr, Y[:60], Xte, encode.ALPHAS)
        max_pred_diff = 0.0
        for k, alpha in enumerate(encode.ALPHAS):
            reg = Ridge(alpha=float(alpha), fit_intercept=True, solver="svd").fit(Xtr, Y[:60])
            max_pred_diff = max(max_pred_diff, float(np.max(np.abs(p_enc[k] - reg.predict(Xte)))))
        s_enc = encode.subject_score(X, Y, g)
        s_skl = sklearn_reference_score(X, Y, g)
        synth_checks[label] = {
            "max_pred_diff": max_pred_diff,
            "score_diff": abs(s_enc - s_skl),
        }

    # 2. Real-data slice vs sklearn Ridge
    sentences, story, brain = encode.load_experiment(str(nc_path), "243sentences")
    real_slices = []
    for subj in ("018", "426"):
        Y = brain[subj]
        for model, layer in [("gpt2", 0), ("gpt2", 1), ("gpt2", 8), ("static-wte", 0), ("word-count", 0)]:
            X = np.load(cache_root / "243sentences" / "features" / f"{model}.npy")[layer].astype(np.float64)
            s_enc = encode.subject_score(X, Y, story)
            s_skl = sklearn_reference_score(X, Y, story)
            real_slices.append({
                "subject": subj,
                "model": model,
                "layer": layer,
                "encode_score": s_enc,
                "sklearn_score": s_skl,
                "abs_diff": abs(s_enc - s_skl),
            })

    # 3. Double standardization check: scan all 148 layers across 243 & 384 for near-zero std in outer/inner train folds,
    #    plus direct numerical diff on 20 representative layers spanning all 10 models on 243sentences (subject 018).
    zero_var_fold_cols = {}
    for exp_name in ("243sentences", "384sentences"):
        _, st_e, _ = encode.load_experiment(str(nc_path), exp_name)
        zv_hits = []
        for model in features.MODELS:
            arr = np.load(cache_root / exp_name / "features" / f"{model}.npy")
            for li in range(arr.shape[0]):
                X = arr[li].astype(np.float64)
                for tr, _ in GroupKFold(n_splits=5).split(X, groups=st_e):
                    sd_out = X[tr].std(axis=0)
                    if (sd_out < 1e-6).any():
                        zv_hits.append({"model": model, "layer": li, "fold": "outer", "min_sd": float(sd_out.min())})
                    for itr, _ in GroupKFold(n_splits=4).split(X[tr], groups=st_e[tr]):
                        sd_in = X[tr][itr].std(axis=0)
                        if (sd_in < 1e-6).any():
                            zv_hits.append({"model": model, "layer": li, "fold": "inner", "min_sd": float(sd_in.min())})
        zero_var_fold_cols[exp_name] = zv_hits

    rep_layers = [
        ("gpt2", 0), ("gpt2", 1), ("gpt2", 12),
        ("gpt2-medium", 3), ("gpt2-medium", 24),
        ("gpt2-large", 0), ("gpt2-large", 16), ("gpt2-large", 36),
        ("distilgpt2", 1), ("distilgpt2", 6),
        ("roberta-base", 0), ("roberta-base", 4), ("roberta-base", 12),
        ("roberta-large", 0), ("roberta-large", 12), ("roberta-large", 24),
        ("bert-base-uncased", 0), ("bert-base-uncased", 8),
        ("gpt2-untrained", 3), ("static-wte", 0), ("word-count", 0),
    ]
    Y_018 = brain["018"]
    max_dbl_std_diff = 0.0
    max_dbl_std_case = None
    for model, li in rep_layers:
        X = np.load(cache_root / "243sentences" / "features" / f"{model}.npy")[li].astype(np.float64)
        s_dbl = encode.subject_score(X, Y_018, story)
        s_sng = single_standardize_subject_score(X, Y_018, story)
        d = abs(s_dbl - s_sng)
        if d > max_dbl_std_diff:
            max_dbl_std_diff = d
            max_dbl_std_case = {"subject": "018", "model": model, "layer": li, "diff": d}

    return {
        "synthetic_checks": synth_checks,
        "real_slice_sklearn_checks": real_slices,
        "max_real_sklearn_abs_diff": max(x["abs_diff"] for x in real_slices),
        "zero_var_fold_cols": zero_var_fold_cols,
        "double_standardization_check_243_subj018_21_layers": {
            "max_abs_diff": max_dbl_std_diff,
            "worst_case": max_dbl_std_case,
        },
    }


def check_ranking_ties_and_repro(repro_root: Path) -> dict:
    out = {}
    for exp_name in ("243sentences", "384sentences"):
        orig_dir = PEREIRA_DIR / "results" / exp_name
        rep_dir = repro_root / exp_name

        orig_scores = np.load(orig_dir / "scores.npy")
        orig_null = np.load(orig_dir / "shuffle_null.npy")
        orig_res = json.loads((orig_dir / "result.json").read_text())

        # Check ties in best_layer or in person/group scores
        ps = np.array(orig_res["person_score"])
        gs = np.array(orig_res["group_score"])
        layer_ties = 0
        for s in range(orig_scores.shape[0]):
            others = [j for j in range(orig_scores.shape[0]) if j != s]
            g = np.nanmean(orig_scores[others], axis=0)
            for m in range(g.shape[0]):
                vals = g[m][np.isfinite(g[m])]
                if len(vals) > 1 and np.sum(vals == np.max(vals)) > 1:
                    layer_ties += 1

        score_ties_p = sum(len(np.unique(ps[s])) != len(ps[s]) for s in range(ps.shape[0]))
        score_ties_g = sum(len(np.unique(gs[s])) != len(gs[s]) for s in range(gs.shape[0]))

        scores_p = rep_dir / "scores.npy"
        null_p = rep_dir / "shuffle_null.npy"
        res_p = rep_dir / "result.json"

        entry = {
            "status": "complete" if (scores_p.exists() and null_p.exists() and res_p.exists()) else "pending",
            "available_files": {
                "scores.npy": scores_p.exists(),
                "shuffle_null.npy": null_p.exists(),
                "result.json": res_p.exists(),
            },
            "layer_ties_count": layer_ties,
            "person_score_ties_count": score_ties_p,
            "group_score_ties_count": score_ties_g,
        }

        if scores_p.exists():
            rep_scores = np.load(scores_p)
            entry["scores_max_abs_diff"] = float(np.nanmax(np.abs(orig_scores - rep_scores)))
        if null_p.exists():
            rep_null = np.load(null_p)
            entry["shuffle_null_max_abs_diff"] = float(np.nanmax(np.abs(orig_null - rep_null)))
        if res_p.exists():
            rep_res = json.loads(res_p.read_text())
            entry.update({
                "tau_max_abs_diff": float(np.max(np.abs(np.array(orig_res["tau"]) - np.array(rep_res["tau"])))),
                "median_tau_diff": float(abs(orig_res["median_tau"] - rep_res["median_tau"])),
                "null_p95_diff": float(abs(orig_res["null_median_tau_p95"] - rep_res["null_median_tau_p95"])),
                "exact_layers_match": (orig_res["layer"] == rep_res["layer"]),
                "exact_person_rank_match": (orig_res["person_rank"] == rep_res["person_rank"]),
                "exact_group_rank_match": (orig_res["group_rank"] == rep_res["group_rank"]),
                "exact_pair_agreement_match": (orig_res["pair_agreement"] == rep_res["pair_agreement"]),
            })
        out[exp_name] = entry
    return out


def _resolve_intxlnk(p: Path) -> Path:
    """Resolve Linux ntfs-3g IntxLNK symlinks read-only on Windows."""
    cur = p
    for _ in range(5):
        if cur.is_file():
            with open(cur, "rb") as f:
                hdr = f.read(8)
                if hdr == b"IntxLNK\x01":
                    rel = f.read().decode("utf-16-le")
                    cur = (cur.parent / rel).resolve()
                    continue
        break
    return cur


def verify_fresh_cpu_feature_extraction(nc_path: Path, cache_root: Path) -> dict:
    import shutil
    import tempfile

    ds = xr.open_dataset(nc_path)
    rows = ds["experiment"].values == "243sentences"
    sentences = [str(s) for s in ds["sentence"].values[rows]]
    out = {}

    arr_wc = features.extract("word-count", sentences, device="cpu")
    arr_wc_cached = np.load(cache_root / "243sentences" / "features" / "word-count.npy")
    diff_wc = np.abs(arr_wc - arr_wc_cached)
    out["word-count"] = {
        "shape_match": (arr_wc.shape == arr_wc_cached.shape),
        "max_abs_diff": float(np.max(diff_wc)),
        "mean_abs_diff": float(np.mean(diff_wc)),
    }

    hf_home = os.environ.get("HF_HOME")
    gpt2_intxlnk_workaround = False
    tmp_dir_obj = None
    prev_hf_home = hf_home
    prev_hf_hub_cache = os.environ.get("HF_HUB_CACHE")
    try:
        if hf_home:
            m_dir = Path(hf_home) / "hub" / "models--gpt2"
            ref_p = m_dir / "refs" / "main"
            if ref_p.exists():
                rev = ref_p.read_text(encoding="utf-8").strip()
                snap = m_dir / "snapshots" / rev
                cfg = snap / "config.json"
                if cfg.exists() and cfg.read_bytes()[:8] == b"IntxLNK\x01":
                    gpt2_intxlnk_workaround = True
                    tmp_dir_obj = tempfile.TemporaryDirectory(prefix="hf_win_gpt2_")
                    tmp_m = Path(tmp_dir_obj.name) / "hub" / "models--gpt2"
                    (tmp_m / "refs").mkdir(parents=True, exist_ok=True)
                    (tmp_m / "refs" / "main").write_text(rev, encoding="utf-8")
                    dst_snap = tmp_m / "snapshots" / rev
                    dst_snap.mkdir(parents=True, exist_ok=True)
                    for item in snap.iterdir():
                        if item.is_file():
                            shutil.copy2(_resolve_intxlnk(item), dst_snap / item.name)
                    os.environ["HF_HOME"] = tmp_dir_obj.name
                    os.environ["HF_HUB_CACHE"] = str(Path(tmp_dir_obj.name) / "hub")

        arr_fresh = features.extract("gpt2", sentences, device="cpu")
        arr_cached = np.load(cache_root / "243sentences" / "features" / "gpt2.npy")
        diff = np.abs(arr_fresh - arr_cached)
        out["gpt2"] = {
            "shape_match": (arr_fresh.shape == arr_cached.shape),
            "max_abs_diff": float(np.max(diff)),
            "mean_abs_diff": float(np.mean(diff)),
            "intxlnk_windows_mirror_used": gpt2_intxlnk_workaround,
        }
    finally:
        if prev_hf_home is None:
            os.environ.pop("HF_HOME", None)
        else:
            os.environ["HF_HOME"] = prev_hf_home
        if prev_hf_hub_cache is None:
            os.environ.pop("HF_HUB_CACHE", None)
        else:
            os.environ["HF_HUB_CACHE"] = prev_hf_hub_cache
        if tmp_dir_obj is not None:
            tmp_dir_obj.cleanup()
    return out


def main():
    parser = argparse.ArgumentParser()
    paths.add_path_args(parser)
    args = parser.parse_args()
    data_dir, cache_root, audit_out_dir, _ = paths.apply_path_env(args)
    nc_path = data_dir / "assy_Pereira2018_language.nc"
    repro_root = audit_out_dir / "repro_dec11"
    out_json = Path(__file__).resolve().parent / "results" / "phase1_audit.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)

    print("1/4 Inspecting dataset and cached features...", flush=True)
    ds_info = inspect_dataset(nc_path, cache_root)
    print("2/4 Verifying fresh CPU feature extraction (word-count, gpt2)...", flush=True)
    feat_check = verify_fresh_cpu_feature_extraction(nc_path, cache_root)
    print("3/4 Verifying ridge math vs independent sklearn and double-standardization...", flush=True)
    ridge_check = verify_ridge_and_double_std(nc_path, cache_root)
    print("4/4 Comparing reproduced Dec 11 outputs vs committed results...", flush=True)
    repro_check = check_ranking_ties_and_repro(repro_root)

    report = {
        "dataset_audit": ds_info,
        "fresh_cpu_feature_check_243": feat_check,
        "ridge_and_preprocessing_audit": ridge_check,
        "dec11_reproduction_comparison": repro_check,
    }
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Wrote", out_json, flush=True)


if __name__ == "__main__":
    main()
