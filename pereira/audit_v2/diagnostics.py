"""Phase 2 diagnostics, null sweeps, bias gate, uncertainty, and sensitivity analysis."""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.stats import kendalltau, rankdata, t as student_t

REPO_ROOT = Path(__file__).resolve().parents[2]
PEREIRA_DIR = REPO_ROOT / "pereira"
AUDIT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PEREIRA_DIR))
sys.path.insert(0, str(AUDIT_DIR))

import encode  # noqa: E402
import fast_encode  # noqa: E402
import features  # noqa: E402
import paths  # noqa: E402
import ranking  # noqa: E402

NC_PATH = paths.resolve_data_dir() / "assy_Pereira2018_language.nc"
FEAT_BASE = paths.resolve_feat_dir()
COMMITTED_RESULTS_DIR = PEREIRA_DIR / "results"
OUT_PHASE2 = paths.resolve_audit_out_dir() / "phase2"
RESULTS_DIR = AUDIT_DIR / "results"

# Brain-Score committed GPT layers: (block_index, hidden_states_index)
# hidden_states[0] is embedding layer; transformer block k corresponds to hidden_states[k + 1].
BRAINSCORE_GPT_LAYERS = {
    "distilgpt2": {"block_index": 5, "hidden_states_index": 6},
    "gpt2": {"block_index": 11, "hidden_states_index": 12},
    "gpt2-medium": {"block_index": 22, "hidden_states_index": 23},
    "gpt2-large": {"block_index": 33, "hidden_states_index": 34},
}
GPT4_MODELS = ["gpt2", "gpt2-medium", "gpt2-large", "distilgpt2"]

BOOT_N = 2000
BOOT_SEED = 20261216
TAU_NULL_PERM = 10000
TAU_NULL_SEED = 0


def _worker_init():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def load_experiment_full(experiment: str):
    """Load sentences, story, passage_label, brain dict, and verified feature arrays."""
    ds = xr.open_dataset(str(NC_PATH))
    rows = ds["experiment"].values == experiment
    sentences = [str(s) for s in ds["sentence"].values[rows]]
    story = np.array([str(s) for s in ds["story"].values[rows]])
    passage_label = np.array([str(s) for s in ds["passage_label"].values[rows]])
    data = ds["data"].values[rows]
    subj_coord = ds["subject"].values
    brain = {}
    for s in sorted(set(str(x) for x in subj_coord)):
        x = data[:, subj_coord == s]
        ok = np.isfinite(x).all(axis=0)
        if ok.sum() >= 50:
            brain[s] = x[:, ok].astype(np.float64)

    feat_dir = FEAT_BASE / experiment / "features"
    feats = {}
    sig = "\n".join(sentences)
    for m in features.MODELS:
        txt = (feat_dir / f"{m}.sentences.txt").read_text(encoding="utf-8")
        if txt != sig:
            raise RuntimeError(f"Feature sentence mismatch for {experiment}/{m}")
        arr = np.load(feat_dir / f"{m}.npy")
        if not np.isfinite(arr).all():
            raise RuntimeError(f"Non-finite feature values for {experiment}/{m}")
        feats[m] = arr
    return sentences, story, passage_label, brain, feats


def build_block_metadata(story: np.ndarray, passage_label: np.ndarray, experiment: str):
    uniq_stories = sorted(set(story.tolist()))
    story_idx = [np.where(story == st)[0] for st in uniq_stories]
    uniq_passages = sorted(set(passage_label.tolist()))
    passage_idx = [np.where(passage_label == pl)[0] for pl in uniq_passages]
    size_groups = {}
    for i, idx in enumerate(story_idx):
        size_groups.setdefault(len(idx), []).append(i)
    return {
        "experiment": experiment,
        "N": len(story),
        "uniq_stories": uniq_stories,
        "story_idx": story_idx,
        "size_groups": size_groups,
        "uniq_passages": uniq_passages,
        "passage_idx": passage_idx,
    }


def permute_subject_Y(Y: np.ndarray, condition: str, rng: np.random.Generator, meta: dict) -> np.ndarray:
    """Apply exact permutation condition for one subject matrix Y [N, V]."""
    N, V = Y.shape
    story_idx = meta["story_idx"]
    if condition == "uniform_row_perm":
        return Y[rng.permutation(N)]
    if condition == "block_perm":
        p = np.arange(N, dtype=np.int64)
        if meta["experiment"] == "243sentences":
            for sz, group_ids in sorted(meta["size_groups"].items()):
                if len(group_ids) <= 1:
                    continue
                perm = rng.permutation(len(group_ids))
                for pos, tgt_pos in enumerate(perm):
                    p[story_idx[group_ids[pos]]] = story_idx[group_ids[tgt_pos]]
        else:
            n_st = len(story_idx)
            perm = rng.permutation(n_st)
            for pos in range(n_st):
                p[story_idx[pos]] = story_idx[perm[pos]]
        return Y[p]
    if condition == "passage_block_perm":
        p_idx = meta["passage_idx"]
        n_p = len(p_idx)
        perm = rng.permutation(n_p)
        p = np.empty(N, dtype=np.int64)
        for pos in range(n_p):
            p[p_idx[pos]] = p_idx[perm[pos]]
        return Y[p]
    if condition == "within_story_perm":
        p = np.arange(N, dtype=np.int64)
        for idx in story_idx:
            p[idx] = rng.permutation(idx)
        return Y[p]
    if condition == "indep_voxel_perm":
        out = np.empty_like(Y)
        if meta["experiment"] == "243sentences":
            for v in range(V):
                out[:, v] = Y[rng.permutation(N), v]
        else:
            n_st = len(story_idx)
            p = np.empty(N, dtype=np.int64)
            for v in range(V):
                perm = rng.permutation(n_st)
                for pos in range(n_st):
                    p[story_idx[pos]] = story_idx[perm[pos]]
                out[:, v] = Y[p, v]
        return out
    raise ValueError(f"Unknown condition: {condition}")


def pack_cell_group(cells, feats, story):
    """Build FoldCache once per (model, layer) in this group and pack inner/outer operators."""
    caches = []
    for m, li in cells:
        X = feats[m][li].astype(np.float64)
        caches.append(fast_encode.build_cv_cache(X, story))

    n_cells = len(cells)
    n_outer = len(caches[0])
    n_inner = len(caches[0][0].inner_splits)
    n_alphas = len(fast_encode.ALPHAS)

    inner_pack = []
    outer_Mc = []
    tri_idx = []
    splits_meta = []
    for fi in range(n_outer):
        f0 = caches[0][fi]
        n_te, n_tr = f0.M_outer.shape[1:]
        Mc = np.empty((n_cells, n_alphas, n_te, n_tr), dtype=np.float64)
        for ci in range(n_cells):
            Mo = caches[ci][fi].M_outer
            Mc[ci] = Mo - Mo.mean(axis=1, keepdims=True)
        outer_Mc.append(Mc)

        fi_in = []
        fi_tri = []
        fi_splits = []
        for ii in range(n_inner):
            itr, ite, M0 = f0.inner_splits[ii]
            _, n_ite, n_itr = M0.shape
            iu = np.triu_indices(n_itr)
            diag_mask = iu[0] == iu[1]
            n_sym = len(iu[0])
            W = np.empty((n_cells * n_alphas, n_ite * n_itr + n_sym), dtype=np.float64)
            for ci in range(n_cells):
                M_in = caches[ci][fi].inner_splits[ii][2]
                for k in range(n_alphas):
                    row = ci * n_alphas + k
                    W[row, : n_ite * n_itr] = (-2.0 * M_in[k]).ravel()
                    MtM = M_in[k].T @ M_in[k]
                    vals = MtM[iu]
                    W[row, n_ite * n_itr :] = np.where(diag_mask, vals, 2.0 * vals)
            fi_in.append(W)
            fi_tri.append(iu)
            fi_splits.append((itr, ite))
        inner_pack.append(fi_in)
        tri_idx.append(fi_tri)
        splits_meta.append((f0.tr, f0.te, fi_splits))

    return {
        "n_cells": n_cells,
        "n_outer": n_outer,
        "n_inner": n_inner,
        "n_alphas": n_alphas,
        "inner_pack": inner_pack,
        "outer_Mc": outer_Mc,
        "tri_idx": tri_idx,
        "splits_meta": splits_meta,
    }


def eval_packed_batch(packed, Y_list):
    """Evaluate packed (model, layer) group on a batch of Y matrices [N, V]. Returns [B, n_cells]."""
    B = len(Y_list)
    V = Y_list[0].shape[1]
    n_cells = packed["n_cells"]
    n_outer = packed["n_outer"]
    n_alphas = packed["n_alphas"]
    scores = np.zeros((B, n_cells), dtype=np.float64)

    for fi in range(n_outer):
        tr, te, fi_splits = packed["splits_meta"][fi]
        r2_all = np.zeros((n_cells, n_alphas, B), dtype=np.float64)
        for ii, (itr, ite) in enumerate(fi_splits):
            iu = packed["tri_idx"][fi][ii]
            W = packed["inner_pack"][fi][ii]
            U = np.empty((W.shape[1], B), dtype=np.float64)
            bases = np.empty(B, dtype=np.float64)
            n_ite_itr = len(ite) * len(itr)
            for b in range(B):
                Yp = Y_list[b]
                Y_tr = Yp[tr]
                Y_itr, Y_ite = Y_tr[itr], Y_tr[ite]
                ym = Y_itr.mean(0)
                Yc = Y_itr - ym
                sst = np.maximum(((Y_ite - Y_ite.mean(0)) ** 2).sum(0), 1e-12)
                inv_s = 1.0 / np.sqrt(sst)
                Yw_itr = Yc * inv_s
                Yw_ite = (Y_ite - ym) * inv_s
                bases[b] = float(np.sum(Yw_ite * Yw_ite))
                U[:n_ite_itr, b] = (Yw_ite @ Yw_itr.T).ravel()
                U[n_ite_itr:, b] = (Yw_itr @ Yw_itr.T)[iu]
            sse_norm = bases[None, :] + W @ U
            r2_all += 1.0 - sse_norm.reshape(n_cells, n_alphas, B) / V

        best = np.argmax(r2_all, axis=1)
        Mc_fi = packed["outer_Mc"][fi]
        n_te = len(te)
        n_tr = len(tr)
        for b in range(B):
            Yp = Y_list[b]
            Y_tr, Y_te = Yp[tr], Yp[te]
            Yc_o = Y_tr - Y_tr.mean(0)
            Yt = Y_te - Y_te.mean(0)
            den_y = np.sqrt((Yt * Yt).sum(0))
            inv_dy = np.where(den_y < 1e-12, 0.0, 1.0 / np.where(den_y < 1e-12, 1.0, den_y))
            Yt_u = Yt * inv_dy
            Mc_sel = Mc_fi[np.arange(n_cells), best[:, b]]
            P_all = (Mc_sel.reshape(n_cells * n_te, n_tr) @ Yc_o).reshape(n_cells, n_te, V)
            num = np.einsum("ctv,tv->cv", P_all, Yt_u)
            p_norm = np.sqrt(np.einsum("ctv,ctv->cv", P_all, P_all))
            r_all = np.where(
                (p_norm < 1e-12) | (den_y[None, :] < 1e-12),
                0.0,
                num / np.where(p_norm < 1e-12, 1.0, p_norm),
            )
            scores[b] += np.nanmedian(r_all, axis=1)
    scores /= n_outer
    return scores


def _worker_null_group(args):
    group_id, cells, experiment, cond_specs, chk_dir = args
    t0 = time.perf_counter()
    _, story, passage_label, brain, feats = load_experiment_full(experiment)
    subjects = sorted(brain)
    meta = build_block_metadata(story, passage_label, experiment)
    packed = pack_cell_group(cells, feats, story)
    n_cells = len(cells)
    n_subj = len(subjects)

    results = {}
    for cond_name, n_seeds in cond_specs:
        arr = np.empty((n_seeds, n_subj, n_cells), dtype=np.float64)
        chunk = 20
        for s_start in range(0, n_seeds, chunk):
            s_end = min(n_seeds, s_start + chunk)
            # Generate permuted Y per subject for seeds in [s_start, s_end)
            perms_by_subj = [[] for _ in range(n_subj)]
            for seed in range(s_start, s_end):
                rng = np.random.default_rng(seed)
                for si, s in enumerate(subjects):
                    perms_by_subj[si].append(permute_subject_Y(brain[s], cond_name, rng, meta))
            for si in range(n_subj):
                arr[s_start:s_end, si, :] = eval_packed_batch(packed, perms_by_subj[si])
        results[cond_name] = arr

    chk_path = Path(chk_dir) / f"{experiment}_group{group_id:02d}.npz"
    np.savez(chk_path, **{k: v for k, v in results.items()})
    dt = time.perf_counter() - t0
    return group_id, str(chk_path), dt


def _worker_real_details(args):
    """Run fast_encode.score_from_cache(..., return_details=True) for a subset of cells."""
    cells, experiment = args
    _, story, passage_label, brain, feats = load_experiment_full(experiment)
    subjects = sorted(brain)
    meta = build_block_metadata(story, passage_label, experiment)
    story_idx = meta["story_idx"]
    out = []
    for m, li in cells:
        X = feats[m][li].astype(np.float64)
        folds = fast_encode.build_cv_cache(X, story)
        cell_res = {}
        for s in subjects:
            Y = brain[s]
            det = fast_encode.score_from_cache(folds, Y, return_details=True)
            oof = det["oof_preds"]
            st_med = np.array(
                [float(np.nanmedian(fast_encode._pearson_cols(oof[idx], Y[idx]))) for idx in story_idx],
                dtype=np.float64,
            )
            oof_vox_r = fast_encode._pearson_cols(oof, Y)
            cell_res[s] = {
                "score": float(det["score"]),
                "fold_medians": np.array(det["fold_medians"], dtype=np.float64),
                "chosen_alphas": np.array(det["chosen_alphas"], dtype=np.float64),
                "story_medians": st_med,
                "per_fold_r_voxels": [np.array(rv, dtype=np.float64) for rv in det["per_fold_r_voxels"]],
                "oof_vox_r": np.array(oof_vox_r, dtype=np.float64),
            }
        out.append((m, li, cell_res))
    return out


def _worker_calib_subject_seed(args):
    """Evaluate 10 models at selected layers on 20 uniform + 20 block seeds for calibration check."""
    experiment, layer_map, cond_name, seeds = args
    _, story, passage_label, brain, feats = load_experiment_full(experiment)
    subjects = sorted(brain)
    meta = build_block_metadata(story, passage_label, experiment)
    story_idx = meta["story_idx"]
    caches = {}
    for m, li in layer_map.items():
        caches[m] = fast_encode.build_cv_cache(feats[m][li].astype(np.float64), story)

    n_seeds = len(seeds)
    n_subj = len(subjects)
    n_models = len(features.MODELS)
    fold_scores = np.empty((n_seeds, n_subj, n_models), dtype=np.float64)
    fold_medians = np.empty((n_seeds, n_subj, n_models, fast_encode.OUTER), dtype=np.float64)
    story_medians = np.empty((n_seeds, n_subj, n_models, len(story_idx)), dtype=np.float64)

    for bi, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        for si, s in enumerate(subjects):
            Yp = permute_subject_Y(brain[s], cond_name, rng, meta)
            for mi, m in enumerate(features.MODELS):
                det = fast_encode.score_from_cache(caches[m], Yp, return_details=True)
                fold_scores[bi, si, mi] = det["score"]
                fold_medians[bi, si, mi] = det["fold_medians"]
                oof = det["oof_preds"]
                story_medians[bi, si, mi] = [
                    float(np.nanmedian(fast_encode._pearson_cols(oof[idx], Yp[idx]))) for idx in story_idx
                ]
    return cond_name, fold_scores, fold_medians, story_medians


def run_equivalence_checks(experiment: str):
    """Verify fast_encode == encode to <1e-12 and packed eval == fast_encode to <1e-12."""
    _, story, passage_label, brain, feats = load_experiment_full(experiment)
    subjects = sorted(brain)
    probe_cells = [("gpt2", 0), ("gpt2-large", 17), ("static-wte", 0), ("word-count", 0)]
    max_fast_diff = 0.0
    max_pack_diff = 0.0

    # Synthetic constant-column check
    rng = np.random.default_rng(99)
    X_syn = rng.standard_normal((120, 30))
    X_syn[:, 0] = 2.5
    Y_syn = X_syn @ (rng.standard_normal((30, 20)) * 0.4) + 0.5 * rng.standard_normal((120, 20))
    g_syn = np.repeat(np.arange(10), 12).astype(str)
    s_ref = encode.subject_score(X_syn, Y_syn, g_syn)
    s_fast = fast_encode.score_from_cache(fast_encode.build_cv_cache(X_syn, g_syn), Y_syn)
    max_fast_diff = max(max_fast_diff, abs(s_ref - s_fast))
    assert max_fast_diff < 1e-12

    # Real + permuted slice checks
    packed = pack_cell_group(probe_cells, feats, story)
    rng_p = np.random.default_rng(0)
    Y_real = brain[subjects[0]]
    Y_perm = Y_real[rng_p.permutation(len(story))]
    packed_real = eval_packed_batch(packed, [Y_real])[0]
    packed_perm = eval_packed_batch(packed, [Y_perm])[0]
    for ci, (m, li) in enumerate(probe_cells):
        X = feats[m][li].astype(np.float64)
        cache = fast_encode.build_cv_cache(X, story)
        ref_real = encode.subject_score(X, Y_real, story)
        fast_real = fast_encode.score_from_cache(cache, Y_real)
        fast_perm = fast_encode.score_from_cache(cache, Y_perm)
        max_fast_diff = max(max_fast_diff, abs(ref_real - fast_real))
        max_pack_diff = max(max_pack_diff, abs(fast_real - packed_real[ci]), abs(fast_perm - packed_perm[ci]))

    assert max_fast_diff < 1e-12, f"fast_encode diff {max_fast_diff}"
    assert max_pack_diff < 1e-12, f"packed diff {max_pack_diff}"
    return {
        "fast_encode_vs_encode_max_abs_diff": float(max_fast_diff),
        "packed_eval_vs_fast_encode_max_abs_diff": float(max_pack_diff),
    }


def summarize_null_condition(arr: np.ndarray, subjects, models):
    """Compute all Phase 2 diagnostic statistics and bias-gate checks on [B, S, M, L] array."""
    B, S, M, L = arr.shape
    valid_mask = np.isfinite(arr[0, 0])  # [M, L]
    valid_coords = list(zip(*np.where(valid_mask)))
    assert len(valid_coords) == 148, f"Expected 148 valid cells, got {len(valid_coords)}"

    seed_means = np.array([float(np.nanmean(arr[b])) for b in range(B)], dtype=np.float64)
    global_mean = float(np.mean(seed_means))
    mc_se = float(np.std(seed_means, ddof=1) / np.sqrt(B))
    t_crit = float(student_t.ppf(0.975, df=B - 1))
    ci_95_normal = [float(global_mean - 1.96 * mc_se), float(global_mean + 1.96 * mc_se)]
    ci_95_t = [float(global_mean - t_crit * mc_se), float(global_mean + t_crit * mc_se)]

    global_gate = max(3.0 * mc_se, 0.005)
    global_pos_pass = bool(global_mean <= global_gate)
    global_abs_pass = bool(abs(global_mean) <= global_gate)

    # Per-(model, layer) across B seeds (averaging over S subjects per seed)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ml_seed_means = np.nanmean(arr, axis=1)  # [B, M, L]
    max_pos_ml = None
    max_abs_ml = None
    exceeding_pos = []
    exceeding_abs = []
    for mi, li in valid_coords:
        vals = ml_seed_means[:, mi, li]
        m_val = float(np.mean(vals))
        se_val = float(np.std(vals, ddof=1) / np.sqrt(B))
        gate = max(3.0 * se_val, 0.005)
        entry = {
            "model": models[mi],
            "layer": int(li),
            "mean": m_val,
            "mc_se": se_val,
            "gate_threshold": gate,
            "pass_positive": bool(m_val <= gate),
            "pass_abs": bool(abs(m_val) <= gate),
        }
        if max_pos_ml is None or m_val > max_pos_ml["mean"]:
            max_pos_ml = entry
        if max_abs_ml is None or abs(m_val) > abs(max_abs_ml["mean"]):
            max_abs_ml = entry
        if not entry["pass_positive"]:
            exceeding_pos.append(entry)
        if not entry["pass_abs"]:
            exceeding_abs.append(entry)

    # Per-(subject, model, layer) diagnostic max
    sml_means = np.mean(arr, axis=0)  # [S, M, L]
    sml_ses = np.std(arr, axis=0, ddof=1) / np.sqrt(B)
    sml_valid = sml_means[:, valid_mask]
    sml_se_valid = sml_ses[:, valid_mask]

    all_valid = arr[:, :, valid_mask]  # [B, S, 148]
    abs_valid = np.abs(all_valid)
    fw_max_abs = np.max(abs_valid, axis=(1, 2))
    fw_max_pos = np.max(all_valid, axis=(1, 2))
    frac_gt_005_per_seed = np.mean(abs_valid > 0.05, axis=(1, 2))
    within_seed_sd = np.std(all_valid, axis=(1, 2))

    return {
        "B": int(B),
        "shape": [int(x) for x in arr.shape],
        "global_mean": global_mean,
        "mc_se": mc_se,
        "ci_95_normal": ci_95_normal,
        "ci_95_t": ci_95_t,
        "global_bias_gate_threshold": float(global_gate),
        "global_bias_gate_pass_positive": global_pos_pass,
        "global_bias_gate_pass_abs": global_abs_pass,
        "per_model_layer": {
            "max_pos_mean": float(max_pos_ml["mean"]),
            "max_pos_cell": max_pos_ml,
            "max_abs_mean": float(abs(max_abs_ml["mean"])),
            "max_abs_cell": max_abs_ml,
            "n_exceeding_pos_gate": len(exceeding_pos),
            "n_exceeding_abs_gate": len(exceeding_abs),
            "exceeding_pos_cells": exceeding_pos,
            "bias_gate_pass": bool(global_pos_pass and len(exceeding_pos) == 0),
        },
        "per_subject_model_layer_diagnostic": {
            "max_pos_mean": float(np.max(sml_valid)),
            "max_abs_mean": float(np.max(np.abs(sml_valid))),
            "max_mc_se": float(np.max(sml_se_valid)),
        },
        "empirical_sd_all_cells": float(np.std(all_valid)),
        "mean_within_seed_sd": float(np.mean(within_seed_sd)),
        "abs_r_p95": float(np.percentile(abs_valid, 95)),
        "abs_r_p99": float(np.percentile(abs_valid, 99)),
        "family_wise_max_abs": {
            "median": float(np.median(fw_max_abs)),
            "p95": float(np.percentile(fw_max_abs, 95)),
            "p99": float(np.percentile(fw_max_abs, 99)),
            "mean": float(np.mean(fw_max_abs)),
            "min": float(np.min(fw_max_abs)),
            "max": float(np.max(fw_max_abs)),
        },
        "family_wise_max_pos": {
            "median": float(np.median(fw_max_pos)),
            "p95": float(np.percentile(fw_max_pos, 95)),
            "p99": float(np.percentile(fw_max_pos, 99)),
            "mean": float(np.mean(fw_max_pos)),
        },
        "frac_abs_gt_005_mean": float(np.mean(frac_gt_005_per_seed)),
        "frac_abs_gt_005_mc_se": float(np.std(frac_gt_005_per_seed, ddof=1) / np.sqrt(B)),
        "seed_means": [float(x) for x in seed_means],
    }


def check_c2_reproduction(experiment: str, uniform_arr: np.ndarray):
    exp_dir = COMMITTED_RESULTS_DIR / experiment
    files = [("seed_0", exp_dir / "shuffle_null.npy", 0)]
    for k in (1, 2, 3):
        p = exp_dir / f"shuffle_null_seed{k}.npy"
        if p.exists():
            files.append((f"seed_{k}", p, k))
    out = {}
    for tag, path, seed in files:
        ref = np.load(path)
        ours = uniform_arr[seed]
        diff = float(np.nanmax(np.abs(ref - ours)))
        assert diff < 1e-11, f"C2 mismatch on {experiment} {tag}: {diff}"
        out[tag] = {
            "file": str(path),
            "max_abs_diff": diff,
            "mean": float(np.nanmean(ours)),
            "sd": float(np.nanstd(ours)),
            "max_abs_r": float(np.nanmax(np.abs(ours))),
            "frac_abs_gt_005": float(np.mean(np.abs(ours[np.isfinite(ours)]) > 0.05)),
        }
    return out


def fast_tau_null(person_score: np.ndarray, group_score: np.ndarray, n_perm: int = 10000, seed: int = 0) -> np.ndarray:
    """Exact vectorized equivalent of ranking.tau_null matching its RNG draws and ties fallback."""
    person_score = np.asarray(person_score, dtype=np.float64)
    group_score = np.asarray(group_score, dtype=np.float64)
    n, m = person_score.shape
    has_ties = any(len(np.unique(person_score[s])) != m or len(np.unique(group_score[s])) != m for s in range(n))
    if has_ties:
        return ranking.tau_null(person_score, group_score, n_perm=n_perm, seed=seed)
    rng = np.random.default_rng(seed)
    perms = np.empty((n, n_perm, m), dtype=np.float64)
    for i in range(n_perm):
        for s in range(n):
            perms[s, i] = rng.permutation(person_score[s])
    iu0, iu1 = np.triu_indices(m, k=1)
    denom = m * (m - 1) / 2.0
    taus = np.empty((n, n_perm), dtype=np.float64)
    for s in range(n):
        order_g = np.argsort(group_score[s])
        xs = perms[s][:, order_g]
        conc = (xs[:, iu1] > xs[:, iu0]).sum(axis=1)
        taus[s] = (2.0 * conc - denom) / denom
    return np.median(taus, axis=0)


def compute_panel_ranking_with_tau_null(scores_sub: np.ndarray, model_names, n_perm=TAU_NULL_PERM, seed=TAU_NULL_SEED):
    res = ranking.loo_rankings(scores_sub)
    null = fast_tau_null(res["person_score"], res["group_score"], n_perm=n_perm, seed=seed)
    med_tau = float(np.median(res["tau"]))
    pairs = ranking.pair_agreement(res["person_score"], res["group_score"], model_names)
    agree_fracs = [c / n for _, _, c, n in pairs]
    return {
        "models": list(model_names),
        "tau": [float(x) for x in res["tau"]],
        "median_tau": med_tau,
        "mean_tau": float(np.mean(res["tau"])),
        "tau_null_n_perm": int(n_perm),
        "tau_null_seed": int(seed),
        "null_median_tau_mean": float(np.mean(null)),
        "null_median_tau_p95": float(np.percentile(null, 95)),
        "null_median_tau_p99": float(np.percentile(null, 99)),
        "null_p_value": float(np.mean(null >= med_tau)),
        "person_score": res["person_score"].tolist(),
        "group_score": res["group_score"].tolist(),
        "person_rank": res["person_rank"].tolist(),
        "group_rank": res["group_rank"].tolist(),
        "layer": res["layer"].tolist(),
        "pair_agreement": pairs,
        "pair_agreement_mean_frac": float(np.mean(agree_fracs)),
        "pair_agreement_unanimous_count": int(sum(1 for _, _, c, n in pairs if c == n)),
        "pair_agreement_total_pairs": len(pairs),
    }


def _rank_matrix(x: np.ndarray) -> np.ndarray:
    return np.array([rankdata(-row, method="average") for row in x])


def compute_custom_sensitivity_variant(
    scores_sub: np.ndarray,
    pooled_loo_sub: np.ndarray,
    model_names,
    agg_mode: str,
    layer_mode: str,
    fixed_layers_by_name: dict = None,
):
    """Evaluate one cell of the sensitivity grid with 10,000-perm tau_null."""
    n_subj, n_models, _ = scores_sub.shape
    ps = np.empty((n_subj, n_models), dtype=np.float64)
    gs = np.empty((n_subj, n_models), dtype=np.float64)
    chosen_layers = np.empty((n_subj, n_models), dtype=int)

    for s in range(n_subj):
        others = [j for j in range(n_subj) if j != s]
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            if agg_mode == "equal_person_mean":
                g = np.nanmean(scores_sub[others], axis=0)
            elif agg_mode == "equal_person_median":
                g = np.nanmedian(scores_sub[others], axis=0)
            elif agg_mode == "pooled_voxel_median":
                g = pooled_loo_sub[s]
            else:
                raise ValueError(agg_mode)

        loo_best = ranking.best_layer(g)
        for mi, m in enumerate(model_names):
            if layer_mode == "loo_group_best":
                li = int(loo_best[mi])
            elif layer_mode == "brainscore_committed_gpt":
                if fixed_layers_by_name and m in fixed_layers_by_name:
                    li = int(fixed_layers_by_name[m])
                else:
                    li = int(loo_best[mi])
            elif layer_mode == "own_best":
                s_row = np.where(np.isfinite(scores_sub[s, mi]), scores_sub[s, mi], -np.inf)
                li = int(np.argmax(s_row))
            else:
                raise ValueError(layer_mode)
            chosen_layers[s, mi] = li
            ps[s, mi] = scores_sub[s, mi, li]
            gs[s, mi] = g[mi, li] if layer_mode != "own_best" else g[mi, int(loo_best[mi])]

    tau = np.array([kendalltau(ps[s], gs[s]).statistic for s in range(n_subj)], dtype=np.float64)
    med_tau = float(np.median(tau))
    null = fast_tau_null(ps, gs, n_perm=TAU_NULL_PERM, seed=TAU_NULL_SEED)
    pairs = ranking.pair_agreement(ps, gs, model_names)
    agree_fracs = [c / n for _, _, c, n in pairs]
    return {
        "aggregation": agg_mode,
        "layer_selection": layer_mode,
        "diagnostic_upper_bound_leaky": bool(layer_mode == "own_best"),
        "models": list(model_names),
        "tau": [float(x) for x in tau],
        "median_tau": med_tau,
        "mean_tau": float(np.mean(tau)),
        "null_median_tau_mean": float(np.mean(null)),
        "null_median_tau_p95": float(np.percentile(null, 95)),
        "null_median_tau_p99": float(np.percentile(null, 99)),
        "null_p_value": float(np.mean(null >= med_tau)),
        "person_score": ps.tolist(),
        "group_score": gs.tolist(),
        "person_rank": _rank_matrix(ps).tolist(),
        "group_rank": _rank_matrix(gs).tolist(),
        "layer": chosen_layers.tolist(),
        "pair_agreement_mean_frac": float(np.mean(agree_fracs)),
        "pair_agreement_unanimous_count": int(sum(1 for _, _, c, n in pairs if c == n)),
        "pair_agreement_total_pairs": len(pairs),
    }


def run_uncertainty_and_sensitivity(experiment: str, n_workers: int = 3):
    t0 = time.perf_counter()
    _, story, passage_label, brain, feats = load_experiment_full(experiment)
    subjects = sorted(brain)
    models = features.MODELS
    trained_models = features.TRAINED
    trained_idx = [models.index(m) for m in trained_models]
    gpt4_idx = [models.index(m) for m in GPT4_MODELS]
    L_max = max(feats[m].shape[0] for m in models)
    n_subj = len(subjects)
    n_models = len(models)
    meta = build_block_metadata(story, passage_label, experiment)
    n_stories = len(meta["uniq_stories"])

    all_cells = [(m, li) for m in models for li in range(feats[m].shape[0])]
    groups = [all_cells[i::n_workers] for i in range(n_workers)]

    # 1. Real data details via fast_encode.score_from_cache(..., return_details=True)
    scores = np.full((n_subj, n_models, L_max), np.nan, dtype=np.float64)
    fold_medians = np.full((n_subj, n_models, L_max, fast_encode.OUTER), np.nan, dtype=np.float64)
    chosen_alphas = np.full((n_subj, n_models, L_max, fast_encode.OUTER), np.nan, dtype=np.float64)
    story_medians = np.full((n_subj, n_models, L_max, n_stories), np.nan, dtype=np.float64)
    pooled_all_scores = np.full((n_models, L_max), np.nan, dtype=np.float64)
    pooled_all_oof_scores = np.full((n_models, L_max), np.nan, dtype=np.float64)
    pooled_loo_scores = np.full((n_subj, n_models, L_max), np.nan, dtype=np.float64)

    cell_details = {}
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init) as ex:
        futs = [ex.submit(_worker_real_details, (grp, experiment)) for grp in groups]
        for fut in as_completed(futs):
            for m, li, cres in fut.result():
                cell_details[(m, li)] = cres

    for mi, m in enumerate(models):
        for li in range(feats[m].shape[0]):
            cres = cell_details[(m, li)]
            for si, s in enumerate(subjects):
                d = cres[s]
                scores[si, mi, li] = d["score"]
                fold_medians[si, mi, li] = d["fold_medians"]
                chosen_alphas[si, mi, li] = d["chosen_alphas"]
                story_medians[si, mi, li] = d["story_medians"]

            # Pooled-voxel median across all S subjects (5-fold mean of pooled voxel median)
            fold_meds_all = [
                float(np.nanmedian(np.concatenate([cres[s]["per_fold_r_voxels"][fi] for s in subjects])))
                for fi in range(fast_encode.OUTER)
            ]
            pooled_all_scores[mi, li] = float(np.mean(fold_meds_all))
            pooled_all_oof_scores[mi, li] = float(
                np.nanmedian(np.concatenate([cres[s]["oof_vox_r"] for s in subjects]))
            )
            # LOO pooled-voxel median across others = [j != s]
            for si in range(n_subj):
                others = [subjects[j] for j in range(n_subj) if j != si]
                fold_meds_loo = [
                    float(np.nanmedian(np.concatenate([cres[os_id]["per_fold_r_voxels"][fi] for os_id in others])))
                    for fi in range(fast_encode.OUTER)
                ]
                pooled_loo_scores[si, mi, li] = float(np.mean(fold_meds_loo))

    # Verify against committed scores.npy
    ref_scores = np.load(COMMITTED_RESULTS_DIR / experiment / "scores.npy")
    real_diff = float(np.nanmax(np.abs(ref_scores - scores)))
    assert real_diff < 1e-12, f"Real score diff {real_diff}"

    # Save raw arrays to out_audit/phase2/
    np.save(OUT_PHASE2 / f"{experiment}_real_fold_medians.npy", fold_medians)
    np.save(OUT_PHASE2 / f"{experiment}_real_chosen_alphas.npy", chosen_alphas)
    np.save(OUT_PHASE2 / f"{experiment}_real_story_medians.npy", story_medians)
    np.save(OUT_PHASE2 / f"{experiment}_real_pooled_loo_scores.npy", pooled_loo_scores)

    # 2. Primary PREREG LOO rankings for all 10 and trained-only 7
    loo_all = ranking.loo_rankings(scores)
    loo_trained_res = ranking.loo_rankings(scores[:, trained_idx, :])
    panel_all10 = compute_panel_ranking_with_tau_null(scores, models)
    panel_trained7 = compute_panel_ranking_with_tau_null(scores[:, trained_idx, :], trained_models)

    # 3. Bootstrap calibration check on 20 uniform and 20 block null seeds (10 models at modal LOO layers)
    # Use each model's modal LOO layer across subjects from real data
    modal_layers = {}
    for mi, m in enumerate(models):
        vals, counts = np.unique(loo_all["layer"][:, mi], return_counts=True)
        modal_layers[m] = int(vals[np.argmax(counts)])

    calib_seeds = list(range(20))
    calib_results = {}
    rng_boot = np.random.default_rng(BOOT_SEED)
    boot_idx = rng_boot.integers(0, n_stories, size=(BOOT_N, n_stories))
    t23 = float(student_t.ppf(0.975, df=n_stories - 1))
    t4 = float(student_t.ppf(0.975, df=fast_encode.OUTER - 1))

    with ProcessPoolExecutor(max_workers=2, initializer=_worker_init) as ex:
        futs = [
            ex.submit(_worker_calib_subject_seed, (experiment, modal_layers, cond, calib_seeds))
            for cond in ("uniform_row_perm", "block_perm")
        ]
        for fut in as_completed(futs):
            cond, f_sc, f_med, s_med = fut.result()
            # f_sc: [20, S, 10], f_med: [20, S, 10, 5], s_med: [20, S, 10, 24]
            cov_boot = cov_t23 = cov_fnorm = cov_ft4 = 0
            n_tot = 0
            for bi in range(len(calib_seeds)):
                for si in range(n_subj):
                    for mi in range(n_models):
                        sm = s_med[bi, si, mi]
                        bm = sm[boot_idx].mean(axis=1)
                        lo, hi = np.percentile(bm, [2.5, 97.5])
                        cov_boot += int(lo <= 0.0 <= hi)
                        se24 = float(np.std(sm, ddof=1) / np.sqrt(n_stories))
                        cov_t23 += int(abs(float(np.mean(sm))) <= t23 * se24)
                        sef = float(np.std(f_med[bi, si, mi], ddof=1) / np.sqrt(fast_encode.OUTER))
                        sc = float(f_sc[bi, si, mi])
                        cov_fnorm += int(abs(sc) <= 1.96 * sef)
                        cov_ft4 += int(abs(sc) <= t4 * sef)
                        n_tot += 1

            # Paired differences among trained 7 models
            cov_pair_boot = 0
            n_pair_tot = 0
            for bi in range(len(calib_seeds)):
                for si in range(n_subj):
                    for a_pos in range(len(trained_idx)):
                        for b_pos in range(a_pos + 1, len(trained_idx)):
                            ma, mb = trained_idx[a_pos], trained_idx[b_pos]
                            d_st = s_med[bi, si, ma] - s_med[bi, si, mb]
                            bd = d_st[boot_idx].mean(axis=1)
                            lo, hi = np.percentile(bd, [2.5, 97.5])
                            cov_pair_boot += int(lo <= 0.0 <= hi)
                            n_pair_tot += 1

            calib_results[cond] = {
                "n_seeds": len(calib_seeds),
                "n_cells_evaluated": n_tot,
                "layers_used": modal_layers,
                "mean_fold_score": float(np.mean(f_sc)),
                "mean_story_oof_score": float(np.mean(s_med)),
                "mean_diff_story_minus_fold": float(np.mean(s_med) - np.mean(f_sc)),
                "story_bootstrap_95ci_coverage_of_0": float(cov_boot / n_tot),
                "story_t23_95ci_coverage_of_0": float(cov_t23 / n_tot),
                "fold_normal_95ci_coverage_of_0": float(cov_fnorm / n_tot),
                "fold_t4_95ci_coverage_of_0": float(cov_ft4 / n_tot),
                "paired_trained_n_evaluated": n_pair_tot,
                "paired_trained_story_bootstrap_95ci_coverage_of_0": float(cov_pair_boot / n_pair_tot),
            }

    # 4. Real-data uncertainty via story-cluster bootstrap (B_boot = 2000, seed = 20261216)
    # S_boot: [B_boot, S, M, L_max]
    S_boot = story_medians[:, :, :, boot_idx].mean(axis=4)  # [S, M, L, B_boot] -> transpose
    S_boot = np.transpose(S_boot, (3, 0, 1, 2))  # [B_boot, S, M, L]

    # Fixed LOO layers from real data
    loo_layers = loo_all["layer"]  # [S, M]
    ps_boot = np.empty((BOOT_N, n_subj, n_models), dtype=np.float64)
    gs_boot = np.empty((BOOT_N, n_subj, n_models), dtype=np.float64)
    for si in range(n_subj):
        others = [j for j in range(n_subj) if j != si]
        for mi in range(n_models):
            li = loo_layers[si, mi]
            ps_boot[:, si, mi] = S_boot[:, si, mi, li]
            gs_boot[:, si, mi] = S_boot[:, others, mi, li].mean(axis=1)

    per_subject_model = {}
    for si, s in enumerate(subjects):
        per_subject_model[s] = {}
        for mi, m in enumerate(models):
            li = int(loo_layers[si, mi])
            fm = fold_medians[si, mi, li]
            sm = story_medians[si, mi, li]
            bv = ps_boot[:, si, mi]
            lo, hi = np.percentile(bv, [2.5, 97.5])
            per_subject_model[s][m] = {
                "loo_layer": li,
                "score": float(scores[si, mi, li]),
                "fold_medians": [float(x) for x in fm],
                "chosen_alphas": [float(x) for x in chosen_alphas[si, mi, li]],
                "fold_se": float(np.std(fm, ddof=1) / np.sqrt(fast_encode.OUTER)),
                "story_oof_mean": float(np.mean(sm)),
                "story_se": float(np.std(sm, ddof=1) / np.sqrt(n_stories)),
                "story_boot_mean": float(np.mean(bv)),
                "story_boot_sd": float(np.std(bv, ddof=1)),
                "story_boot_ci95": [float(lo), float(hi)],
            }

    def _pairwise_diffs(idx_list):
        rows = []
        per_subj_summary = {}
        total_excl = 0
        total_pairs = 0
        for si, s in enumerate(subjects):
            s_excl = 0
            s_tot = 0
            for a_i in range(len(idx_list)):
                for b_i in range(a_i + 1, len(idx_list)):
                    ma, mb = idx_list[a_i], idx_list[b_i]
                    real_d = float(loo_all["person_score"][si, ma] - loo_all["person_score"][si, mb])
                    bd = ps_boot[:, si, ma] - ps_boot[:, si, mb]
                    lo, hi = np.percentile(bd, [2.5, 97.5])
                    excl = bool((lo > 0.0) or (hi < 0.0))
                    s_excl += int(excl)
                    s_tot += 1
                    rows.append(
                        {
                            "subject": s,
                            "m1": models[ma],
                            "m2": models[mb],
                            "diff": real_d,
                            "story_boot_mean": float(np.mean(bd)),
                            "story_boot_ci95": [float(lo), float(hi)],
                            "excludes_zero": excl,
                        }
                    )
            per_subj_summary[s] = {"n_excl": s_excl, "n_total": s_tot, "frac": float(s_excl / s_tot)}
            total_excl += s_excl
            total_pairs += s_tot
        return {
            "overall_n_excl": total_excl,
            "overall_n_total": total_pairs,
            "overall_frac_excluding_zero": float(total_excl / total_pairs),
            "per_subject": per_subj_summary,
            "pairs": rows,
        }

    pairwise_trained = _pairwise_diffs(trained_idx)
    pairwise_all10 = _pairwise_diffs(list(range(n_models)))

    def _tau_boot_summary(idx_list, loo_ref):
        # Fixed LOO layers
        taus_fixed = np.empty((BOOT_N, n_subj), dtype=np.float64)
        taus_reselect = np.empty((BOOT_N, n_subj), dtype=np.float64)
        S_sub = S_boot[:, :, idx_list, :]
        for b in range(BOOT_N):
            for si in range(n_subj):
                taus_fixed[b, si] = kendalltau(ps_boot[b, si, idx_list], gs_boot[b, si, idx_list]).statistic
            res_b = ranking.loo_rankings(S_sub[b])
            taus_reselect[b] = res_b["tau"]

        def _fmt(mat):
            per_s = {}
            for si, s in enumerate(subjects):
                lo, hi = np.percentile(mat[:, si], [2.5, 97.5])
                per_s[s] = {
                    "point_tau": float(loo_ref["tau"][si]),
                    "boot_mean": float(np.mean(mat[:, si])),
                    "boot_ci95": [float(lo), float(hi)],
                }
            meds = np.median(mat, axis=1)
            mlo, mhi = np.percentile(meds, [2.5, 97.5])
            return {
                "per_subject": per_s,
                "median_tau_point": float(np.median(loo_ref["tau"])),
                "median_tau_boot_mean": float(np.mean(meds)),
                "median_tau_boot_ci95": [float(mlo), float(mhi)],
            }

        return {"fixed_loo_layers": _fmt(taus_fixed), "reselected_loo_layers": _fmt(taus_reselect)}

    tau_ci_all10 = _tau_boot_summary(list(range(n_models)), loo_all)
    tau_ci_trained7 = _tau_boot_summary(trained_idx, loo_trained_res)

    def _win_probs(idx_list):
        names_sub = [models[i] for i in idx_list]
        out = {}
        for si, s in enumerate(subjects):
            vals = ps_boot[:, si, idx_list]  # [B_boot, M_sub]
            max_vals = vals.max(axis=1, keepdims=True)
            is_max = vals == max_vals
            weights = is_max / is_max.sum(axis=1, keepdims=True)
            probs = weights.mean(axis=0)
            out[s] = {names_sub[k]: float(probs[k]) for k in range(len(names_sub))}
        return out

    win_probs_all10 = _win_probs(list(range(n_models)))
    win_probs_trained7 = _win_probs(trained_idx)

    # 5. Sensitivity Grid
    gpt_fixed_map = {m: BRAINSCORE_GPT_LAYERS[m]["hidden_states_index"] for m in GPT4_MODELS}
    aggs = ("equal_person_mean", "equal_person_median", "pooled_voxel_median")
    layer_modes = ("loo_group_best", "brainscore_committed_gpt", "own_best")

    sensitivity_grid = {"all_10_models": {}, "trained_only_7": {}, "gpt4_committed_subset": {}}
    for agg in aggs:
        for lmode in layer_modes:
            key = f"{agg}__{lmode}"
            sensitivity_grid["all_10_models"][key] = compute_custom_sensitivity_variant(
                scores, pooled_loo_scores, models, agg, lmode, fixed_layers_by_name=gpt_fixed_map
            )
            sensitivity_grid["trained_only_7"][key] = compute_custom_sensitivity_variant(
                scores[:, trained_idx, :],
                pooled_loo_scores[:, trained_idx, :],
                trained_models,
                agg,
                lmode,
                fixed_layers_by_name=gpt_fixed_map,
            )
            sensitivity_grid["gpt4_committed_subset"][key] = compute_custom_sensitivity_variant(
                scores[:, gpt4_idx, :],
                pooled_loo_scores[:, gpt4_idx, :],
                GPT4_MODELS,
                agg,
                lmode,
                fixed_layers_by_name=gpt_fixed_map,
            )

    # Overall full-panel model summaries under the 3 aggregation methods (using full-group best layer)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        full_eq_mean = np.nanmean(scores, axis=0)
        full_eq_median = np.nanmedian(scores, axis=0)
    full_pooled_median = pooled_all_scores
    overall_model_summaries = {}
    for label, mat in (
        ("equal_person_mean", full_eq_mean),
        ("equal_person_median", full_eq_median),
        ("pooled_voxel_median_5fold", full_pooled_median),
        ("pooled_voxel_median_oof", pooled_all_oof_scores),
    ):
        best_ls = ranking.best_layer(mat)
        overall_model_summaries[label] = {
            models[mi]: {"best_layer": int(best_ls[mi]), "score": float(mat[mi, best_ls[mi]])}
            for mi in range(n_models)
        }

    report = {
        "experiment": experiment,
        "subjects": subjects,
        "models": models,
        "trained_models": trained_models,
        "n_stories": n_stories,
        "bootstrap_config": {"B_boot": BOOT_N, "seed": BOOT_SEED},
        "real_scores_max_abs_diff_vs_committed": real_diff,
        "brainscore_committed_gpt_layer_mapping": BRAINSCORE_GPT_LAYERS,
        "bootstrap_calibration_check": calib_results,
        "calibration_caveat": (
            "Observed 24-story OOF bootstrap 95% CI empirical coverage of 0 on null permutations is "
            "below nominal 95% (around ~85%) because out-of-fold predictions across stories share "
            "overlapping CV training folds (Nadeau-Bengio CV dependence). Fold-SE normal CIs are "
            "similarly anti-conservative (~70-75%). Report empirical coverage alongside CIs."
        ),
        "panel_comparison": {
            "all_10_models": panel_all10,
            "trained_only_7": panel_trained7,
        },
        "real_uncertainty": {
            "per_subject_model": per_subject_model,
            "pairwise_diffs_trained7": pairwise_trained,
            "pairwise_diffs_all10": pairwise_all10,
            "per_person_tau_ci95": {
                "all_10_models": tau_ci_all10,
                "trained_only_7": tau_ci_trained7,
            },
            "top_model_win_probabilities": {
                "all_10_models": win_probs_all10,
                "trained_only_7": win_probs_trained7,
            },
        },
        "sensitivity_grid": sensitivity_grid,
        "overall_full_panel_model_summaries": overall_model_summaries,
        "runtime_seconds": float(time.perf_counter() - t0),
    }

    short = "243" if experiment == "243sentences" else "384"
    out_path = RESULTS_DIR / f"uncertainty_sensitivity_{short}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report, out_path


def run_null_diagnostics(experiment: str, n_workers: int = 3, resume: bool = True):
    t0 = time.perf_counter()
    _, story, passage_label, brain, feats = load_experiment_full(experiment)
    subjects = sorted(brain)
    models = features.MODELS
    L_max = max(feats[m].shape[0] for m in models)
    n_subj = len(subjects)
    n_models = len(models)

    print(f"[{experiment}] Running equivalence checks...", flush=True)
    eq_checks = run_equivalence_checks(experiment)
    print(f"[{experiment}] Equivalence OK: {eq_checks}", flush=True)

    if experiment == "243sentences":
        cond_specs = [
            ("uniform_row_perm", 100),
            ("block_perm", 100),
            ("indep_voxel_perm", 20),
            ("within_story_perm", 20),
        ]
    else:
        cond_specs = [
            ("uniform_row_perm", 100),
            ("block_perm", 100),
            ("passage_block_perm", 20),
            ("indep_voxel_perm", 20),
            ("within_story_perm", 20),
        ]

    all_cells = [(m, li) for m in models for li in range(feats[m].shape[0])]
    n_groups = 10  # ~15 cells per group -> safe RAM under 3 workers
    groups = [all_cells[i::n_groups] for i in range(n_groups)]
    chk_dir = OUT_PHASE2 / "checkpoints"
    chk_dir.mkdir(parents=True, exist_ok=True)

    pending = []
    done_files = {}
    for gid, grp in enumerate(groups):
        chk_path = chk_dir / f"{experiment}_group{gid:02d}.npz"
        if resume and chk_path.exists():
            done_files[gid] = chk_path
        else:
            pending.append((gid, grp, experiment, cond_specs, str(chk_dir)))

    if pending:
        print(f"[{experiment}] Launching {len(pending)} cell-group tasks on {n_workers} workers...", flush=True)
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init) as ex:
            futs = [ex.submit(_worker_null_group, task) for task in pending]
            for fut in as_completed(futs):
                gid, cpath, dt = fut.result()
                done_files[gid] = Path(cpath)
                print(
                    f"[{experiment}] Finished group {gid:02d}/{n_groups-1} in {dt:.1f}s "
                    f"(elapsed {time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    # Assemble [B, S, M, L_max] arrays
    full_arrays = {
        cname: np.full((n_seeds, n_subj, n_models, L_max), np.nan, dtype=np.float64)
        for cname, n_seeds in cond_specs
    }
    model_to_idx = {m: i for i, m in enumerate(models)}
    for gid, grp in enumerate(groups):
        z = np.load(done_files[gid])
        for cname, _ in cond_specs:
            g_arr = z[cname]  # [B, S, n_cells]
            for ci, (m, li) in enumerate(grp):
                full_arrays[cname][:, :, model_to_idx[m], li] = g_arr[:, :, ci]

    # Save assembled arrays and summarize
    cond_summaries = {}
    for cname, n_seeds in cond_specs:
        npy_path = OUT_PHASE2 / f"{experiment}_{cname}.npy"
        np.save(npy_path, full_arrays[cname])
        summary = summarize_null_condition(full_arrays[cname], subjects, models)
        summary["npy_path"] = str(npy_path)
        cond_summaries[cname] = summary
        print(
            f"[{experiment}] {cname:18s}: mean={summary['global_mean']:+.5f} +/- {summary['mc_se']:.5f}, "
            f"SD={summary['empirical_sd_all_cells']:.4f}, fw_max_med={summary['family_wise_max_abs']['median']:.4f}, "
            f"|r|>0.05={summary['frac_abs_gt_005_mean']:.3f}, ml_gate_pass={summary['per_model_layer']['bias_gate_pass']}",
            flush=True,
        )

    c2_repro = check_c2_reproduction(experiment, full_arrays["uniform_row_perm"])

    # Hypothesis H1 & between- vs within-story comparisons
    u_sum = cond_summaries["uniform_row_perm"]
    b_sum = cond_summaries["block_perm"]
    i_sum = cond_summaries["indep_voxel_perm"]
    w_sum = cond_summaries["within_story_perm"]

    h1_test = {
        "reference_condition": "uniform_row_perm" if experiment == "243sentences" else "block_perm",
        "indep_voxel_condition": "indep_voxel_perm",
        "sd_ratio_correlated_over_indep": float(
            (u_sum if experiment == "243sentences" else b_sum)["empirical_sd_all_cells"]
            / i_sum["empirical_sd_all_cells"]
        ),
        "fw_max_abs_median_ratio": float(
            (u_sum if experiment == "243sentences" else b_sum)["family_wise_max_abs"]["median"]
            / i_sum["family_wise_max_abs"]["median"]
        ),
        "frac_gt_005_correlated": (u_sum if experiment == "243sentences" else b_sum)["frac_abs_gt_005_mean"],
        "frac_gt_005_indep_voxel": i_sum["frac_abs_gt_005_mean"],
    }
    story_decomp = {
        "block_perm_mean": b_sum["global_mean"],
        "block_perm_sd": b_sum["empirical_sd_all_cells"],
        "within_story_perm_mean": w_sum["global_mean"],
        "within_story_perm_sd": w_sum["empirical_sd_all_cells"],
        "within_story_perm_fw_max_median": w_sum["family_wise_max_abs"]["median"],
        "within_story_perm_frac_gt_005": w_sum["frac_abs_gt_005_mean"],
    }

    block_gate_pass = b_sum["per_model_layer"]["bias_gate_pass"]
    followup_243 = None
    if experiment == "243sentences":
        meta = build_block_metadata(story, passage_label, experiment)
        s10 = meta["size_groups"][10]
        s11 = meta["size_groups"][11]
        story_idx = meta["story_idx"]

        def _derange(n, rng_obj):
            while True:
                p_arr = rng_obj.permutation(n)
                if not np.any(p_arr == np.arange(n)):
                    return p_arr

        followup_cells = [("word-count", 0), ("gpt2-medium", 2)]
        packed_f = pack_cell_group(followup_cells, feats, story)
        der_arr = np.empty((100, n_subj, len(followup_cells)), dtype=np.float64)
        for si, s in enumerate(subjects):
            Ys = []
            for seed in range(100):
                rng_d = np.random.default_rng(seed)
                # advance rng_d for subjects before si so each subject gets independent draw
                for s_idx in range(si + 1):
                    p_d = np.arange(len(story), dtype=np.int64)
                    for grp in (s10, s11):
                        perm_d = _derange(len(grp), rng_d)
                        for pos_d, tgt_d in enumerate(perm_d):
                            p_d[story_idx[grp[pos_d]]] = story_idx[grp[tgt_d]]
                    if s_idx == si:
                        Ys.append(brain[s][p_d])
            der_arr[:, si, :] = eval_packed_batch(packed_f, Ys)
        followup_243 = {}
        for ci, (m_f, l_f) in enumerate(followup_cells):
            sm_f = der_arr[:, :, ci].mean(axis=1)
            followup_243[f"{m_f}_L{l_f}"] = {
                "B": 100,
                "derange_mean": float(np.mean(sm_f)),
                "derange_mc_se": float(np.std(sm_f, ddof=1) / np.sqrt(100)),
                "original_block_perm_mean": float(np.mean(full_arrays["block_perm"][:, :, model_to_idx[m_f], l_f])),
            }

    report = {
        "experiment": experiment,
        "n_sentences": len(story),
        "n_stories": len(set(story.tolist())),
        "n_subjects": n_subj,
        "subjects": subjects,
        "models": models,
        "n_valid_cells_per_subject": len(all_cells),
        "layer_counts": {m: int(feats[m].shape[0]) for m in models},
        "equivalence_checks": eq_checks,
        "c2_reproduction": c2_repro,
        "conditions": cond_summaries,
        "hypothesis_h1_test": h1_test,
        "within_vs_between_story_test": story_decomp,
        "bias_gate_verdict": "PASS" if block_gate_pass else "FAIL_STOP",
        "bias_gate_detail": {
            "primary_exchangeable_condition": "block_perm",
            "global_mean": b_sum["global_mean"],
            "global_mc_se": b_sum["mc_se"],
            "global_threshold": b_sum["global_bias_gate_threshold"],
            "global_pass": b_sum["global_bias_gate_pass_positive"],
            "max_pos_ml_mean": b_sum["per_model_layer"]["max_pos_mean"],
            "max_pos_ml_cell": b_sum["per_model_layer"]["max_pos_cell"],
            "n_ml_exceeding_pos_gate": b_sum["per_model_layer"]["n_exceeding_pos_gate"],
            "followup_243_derange_10_11": followup_243,
        },
        "runtime_seconds": float(time.perf_counter() - t0),
    }

    short = "243" if experiment == "243sentences" else "384"
    out_path = RESULTS_DIR / f"phase2_diagnostics_{short}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report, out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=["243sentences", "384sentences", "all"], default="all")
    parser.add_argument("--mode", choices=["all", "nulls", "uncertainty"], default="all")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--no-resume", action="store_true")
    paths.add_path_args(parser)
    args = parser.parse_args()
    data_dir, feat_dir, out_dir, _ = paths.apply_path_env(args)
    global NC_PATH, FEAT_BASE, OUT_PHASE2
    NC_PATH = data_dir / "assy_Pereira2018_language.nc"
    FEAT_BASE = feat_dir
    OUT_PHASE2 = out_dir / "phase2"

    OUT_PHASE2.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    exps = ["243sentences", "384sentences"] if args.experiment == "all" else [args.experiment]
    for exp in exps:
        if args.mode in ("all", "uncertainty"):
            print(f"\n=== [{exp}] Running real-data uncertainty & sensitivity ===", flush=True)
            _, upath = run_uncertainty_and_sensitivity(exp, n_workers=args.workers)
            print(f"[{exp}] Wrote {upath}", flush=True)
        if args.mode in ("all", "nulls"):
            print(f"\n=== [{exp}] Running Phase 2 null diagnostics ===", flush=True)
            rep, npath = run_null_diagnostics(exp, n_workers=args.workers, resume=not args.no_resume)
            print(f"[{exp}] Wrote {npath} (bias_gate={rep['bias_gate_verdict']}, runtime={rep['runtime_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
