"""Within-subject split-half reliability and unbiased nested OOS model-selection regret."""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau
import xarray as xr

AUDIT_DIR = Path(__file__).resolve().parent
PEREIRA_DIR = AUDIT_DIR.parent
sys.path.insert(0, str(PEREIRA_DIR))
sys.path.insert(0, str(AUDIT_DIR))

import encode  # noqa: E402
import fast_encode  # noqa: E402
import features  # noqa: E402
import paths  # noqa: E402
import ranking  # noqa: E402

TRAINED_MODELS = [
    "gpt2",
    "gpt2-medium",
    "gpt2-large",
    "distilgpt2",
    "roberta-base",
    "roberta-large",
    "bert-base-uncased",
]
RESULTS_DIR = AUDIT_DIR / "results"


def compute_nested_oos_regret(
    fold_scores: np.ndarray,
    model_names: list[str] | None = None,
    trained_indices: list[int] | None = None,
) -> dict:
    """Estimate unbiased 5-fold nested out-of-sample model-selection regret R_OOS(s).

    Args:
        fold_scores: array [S, M, L, K] of outer-fold median voxel correlations, NaN-padded across L.
    Returns:
        Dict with model-only regret (layer matched at LOO group-best on -k), joint (model, layer) regret,
        naive in-sample optimistic regret, and per-subject / group summaries.
    """
    S, M, L, K = fold_scores.shape
    subsets = {"all_models": list(range(M))}
    if trained_indices is not None:
        subsets["trained_only"] = list(trained_indices)

    out = {}
    for sub_name, m_idx in subsets.items():
        sub_fs = fold_scores[:, m_idx, :, :]  # [S, M_sub, L, K]
        M_sub = len(m_idx)

        r_model_only = np.empty((S, K), dtype=np.float64)
        r_joint = np.empty((S, K), dtype=np.float64)
        own_model_scores = np.empty((S, K), dtype=np.float64)
        grp_model_scores = np.empty((S, K), dtype=np.float64)
        own_joint_scores = np.empty((S, K), dtype=np.float64)

        for k in range(K):
            tr_folds = [f for f in range(K) if f != k]
            tr_mean = np.mean(sub_fs[:, :, :, tr_folds], axis=3)  # [S, M_sub, L]
            for s in range(S):
                others = [j for j in range(S) if j != s]
                g_mean = np.nanmean(tr_mean[others], axis=0)  # [M_sub, L]
                l_g = ranking.best_layer(g_mean)  # [M_sub]
                g_at_lg = g_mean[np.arange(M_sub), l_g]
                m_g = int(np.argmax(g_at_lg))
                l_g_win = int(l_g[m_g])

                # 1. Model-only regret (fixed to group LOO layer l_g per model on -k)
                s_at_lg = tr_mean[s, np.arange(M_sub), l_g]
                m_own_m = int(np.argmax(s_at_lg))
                l_own_m = int(l_g[m_own_m])

                sc_own_m = float(sub_fs[s, m_own_m, l_own_m, k])
                sc_grp = float(sub_fs[s, m_g, l_g_win, k])
                own_model_scores[s, k] = sc_own_m
                grp_model_scores[s, k] = sc_grp
                r_model_only[s, k] = sc_own_m - sc_grp

                # 2. Joint (model, layer) regret: best (m, l) for subject s on -k
                s_flat = np.where(np.isfinite(tr_mean[s]), tr_mean[s], -np.inf)
                best_flat = int(np.argmax(s_flat))
                m_own_j, l_own_j = divmod(best_flat, L)
                sc_own_j = float(sub_fs[s, m_own_j, l_own_j, k])
                own_joint_scores[s, k] = sc_own_j
                r_joint[s, k] = sc_own_j - sc_grp

        # Naive optimistic in-sample regret across all K folds
        full_mean = np.mean(sub_fs, axis=3)  # [S, M_sub, L]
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
    return out


def split_half_tau_summary(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    trained_indices: list[int] | None = None,
    fixed_layers: np.ndarray | None = None,
) -> dict:
    """Compute within-person and between-person split-half Kendall tau-b from disjoint halves [R, S, M, L].

    Uses half-specific LOO group-best layer selection (zero shared stories or layers) and optionally
    evaluates fixed full-dataset LOO layers [S, M] for comparison.
    """
    R, S, M, _ = scores_a.shape
    subsets = {"all_models": list(range(M))}
    if trained_indices is not None:
        subsets["trained_only"] = list(trained_indices)

    def _eval_mode(idx_list: list[int], use_fixed: bool) -> dict:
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
                between[r, s] = 0.5 * ((0.0 if np.isnan(t1) else float(t1)) + (0.0 if np.isnan(t2) else float(t2)))
        per_s_w = np.mean(within, axis=0)
        per_s_b = np.mean(between, axis=0)
        diffs = per_s_w - per_s_b
        return {
            "R": R,
            "per_subject_within_tau_mean": [float(x) for x in per_s_w],
            "per_subject_between_tau_mean": [float(x) for x in per_s_b],
            "overall_median_of_subject_within_tau": float(np.median(per_s_w)),
            "overall_mean_within_tau": float(np.mean(per_s_w)),
            "overall_mean_within_split_sd": float(np.std(within.mean(axis=1), ddof=1)),
            "overall_median_of_subject_between_tau": float(np.median(per_s_b)),
            "overall_mean_between_tau": float(np.mean(per_s_b)),
            "mean_within_minus_between": float(np.mean(diffs)),
            "median_within_minus_between": float(np.median(diffs)),
        }

    out = {}
    for sub_name, m_idx in subsets.items():
        entry = {"independent_half_loo_layers": _eval_mode(m_idx, use_fixed=False)}
        if fixed_layers is not None:
            entry["fixed_full_loo_layers"] = _eval_mode(m_idx, use_fixed=True)
        out[sub_name] = entry
    return out


_STATE: dict = {}


def _init_worker(state: dict) -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _STATE.clear()
    _STATE.update(state)


def _eval_full_fold_cell(task: tuple[int, str, int, str]) -> dict:
    mi, m, li, feat_path = task
    st = _STATE
    arr = np.load(feat_path, mmap_mode="r")
    X = np.asarray(arr[li], dtype=np.float64)
    cache = fast_encode.build_cv_cache(X, st["story"])
    subjects = st["subjects"]
    brain = st["brain"]
    story_idx = st["story_idx"]
    n_subj = len(subjects)
    fold_meds = np.empty((n_subj, len(cache)), dtype=np.float64)
    story_meds = np.empty((n_subj, len(story_idx)), dtype=np.float64)
    for si, s in enumerate(subjects):
        det = fast_encode.score_from_cache(cache, brain[s], return_details=True)
        fold_meds[si] = det["fold_medians"]
        oof = det["oof_preds"]
        Y = brain[s]
        for sti, idx in enumerate(story_idx):
            story_meds[si, sti] = float(np.nanmedian(fast_encode._pearson_cols(oof[idx], Y[idx])))
    return {"mi": mi, "li": li, "fold_meds": fold_meds, "story_meds": story_meds}


def _eval_half_pair_worker(task: tuple[int, np.ndarray, np.ndarray]) -> dict:
    r, mask_a, mask_b = task
    st = _STATE
    subjects = st["subjects"]
    brain = st["brain"]
    story = st["story"]
    models = st["models"]
    feat_paths = st["feat_paths"]
    n_subj = len(subjects)
    n_models = len(models)
    L_max = st["L_max"]

    def _run_half(mask: np.ndarray) -> np.ndarray:
        out = np.full((n_subj, n_models, L_max), np.nan, dtype=np.float64)
        st_sub = story[mask]
        brain_sub = {s: brain[s][mask] for s in subjects}
        for mi, m in enumerate(models):
            arr = np.load(feat_paths[m], mmap_mode="r")
            n_l = arr.shape[0]
            for li in range(n_l):
                X_sub = np.asarray(arr[li][mask], dtype=np.float64)
                cache = fast_encode.build_cv_cache(X_sub, st_sub, n_outer=4, n_inner=3)
                for si, s in enumerate(subjects):
                    out[si, mi, li] = fast_encode.score_from_cache(cache, brain_sub[s])
        return out

    return {"r": r, "scores_a": _run_half(mask_a), "scores_b": _run_half(mask_b)}


def make_balanced_halves(story: np.ndarray, n_splits: int = 20, seed: int = 20261216) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create size-stratified disjoint 12-vs-12 story splits."""
    rng = np.random.default_rng(seed)
    uniq = sorted(set(story.tolist()))
    by_size: dict[int, list[str]] = {}
    for st in uniq:
        cnt = int(np.sum(story == st))
        by_size.setdefault(cnt, []).append(st)

    pairs = []
    for _ in range(n_splits):
        half_a_stories = []
        rem_small = []
        for sz in sorted(by_size):
            bucket = list(by_size[sz])
            rng.shuffle(bucket)
            if sz == 11 and len(bucket) == 4:
                half_a_stories.extend(bucket[:2])
            elif sz in (9, 10):
                rem_small.extend(bucket)
            else:
                half_a_stories.extend(bucket[: len(bucket) // 2])
        if rem_small:
            rng.shuffle(rem_small)
            need = 12 - len(half_a_stories)
            half_a_stories.extend(rem_small[:need])
        set_a = set(half_a_stories)
        if len(set_a) != 12:
            raise AssertionError(f"Expected 12 stories in half A, got {len(set_a)}")
        mask_a = np.array([st in set_a for st in story], dtype=bool)
        mask_b = ~mask_a
        pairs.append((mask_a, mask_b))
    return pairs


def run_experiment(experiment: str, n_splits: int = 20, workers: int = 4, data_dir: Path | None = None, feat_dir: Path | None = None) -> dict:
    t0 = time.perf_counter()
    data_dir = data_dir or paths.resolve_data_dir()
    feat_dir = feat_dir or paths.resolve_feat_dir()
    nc_path = data_dir / "assy_Pereira2018_language.nc"

    sentences, enc_story, brain = encode.load_experiment(str(nc_path), experiment)
    story = np.asarray([str(s) for s in enc_story])
    subjects = sorted(brain)
    models = features.MODELS
    trained_idx = [models.index(m) for m in TRAINED_MODELS]

    exp_feat_dir = feat_dir / experiment / "features"
    feat_paths = {m: str(exp_feat_dir / f"{m}.npy") for m in models}
    sig = "\n".join(sentences)
    layer_counts = {}
    for m in models:
        txt = (exp_feat_dir / f"{m}.sentences.txt").read_text(encoding="utf-8")
        if txt != sig:
            raise RuntimeError(f"Sentence order mismatch for {experiment}/{m}")
        layer_counts[m] = int(np.load(feat_paths[m], mmap_mode="r").shape[0])
    L_max = max(layer_counts.values())

    uniq_stories = sorted(set(story.tolist()))
    story_idx = [np.where(story == st)[0] for st in uniq_stories]
    n_subj = len(subjects)
    n_models = len(models)

    worker_state = {
        "story": story,
        "subjects": subjects,
        "brain": brain,
        "models": models,
        "feat_paths": feat_paths,
        "story_idx": story_idx,
        "L_max": L_max,
    }

    fold_scores = np.full((n_subj, n_models, L_max, fast_encode.OUTER), np.nan, dtype=np.float64)
    story_oof_scores = np.full((n_subj, n_models, L_max, len(uniq_stories)), np.nan, dtype=np.float64)
    cell_tasks = [(mi, m, li, feat_paths[m]) for mi, m in enumerate(models) for li in range(layer_counts[m])]

    print(f"[{experiment}] Stage 1: evaluating {len(cell_tasks)} cells across {workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(worker_state,)) as ex:
        futs = [ex.submit(_eval_full_fold_cell, t) for t in cell_tasks]
        for fut in as_completed(futs):
            res = fut.result()
            mi, li = res["mi"], res["li"]
            fold_scores[:, mi, li, :] = res["fold_meds"]
            story_oof_scores[:, mi, li, :] = res["story_meds"]

    # Parity check against committed scores.npy
    committed_scores = np.load(PEREIRA_DIR / "results" / experiment / "scores.npy")
    recomputed_mean = np.mean(fold_scores, axis=3)
    diff = np.nanmax(np.abs(recomputed_mean - committed_scores))
    if diff >= 1e-12:
        raise AssertionError(f"Parity mismatch vs committed scores.npy on {experiment}: {diff}")
    print(f"[{experiment}] scores.npy parity verified: max |diff| = {diff:.3e}", flush=True)

    loo_full = ranking.loo_rankings(recomputed_mean)
    fixed_layers = loo_full["layer"]  # [S, M]

    # OOF 200-split half-vs-half tau at fixed full LOO layers
    rng_oof = np.random.default_rng(20261216)
    n_oof = 200
    oof_within_all, oof_within_tr = np.empty((n_oof, n_subj)), np.empty((n_oof, n_subj))
    for r in range(n_oof):
        perm = rng_oof.permutation(len(uniq_stories))
        ha, hb = perm[:12], perm[12:]
        for si in range(n_subj):
            sa_all = np.mean(story_oof_scores[si, np.arange(n_models), fixed_layers[si]][:, ha], axis=1)
            sb_all = np.mean(story_oof_scores[si, np.arange(n_models), fixed_layers[si]][:, hb], axis=1)
            t10 = kendalltau(sa_all, sb_all).statistic
            t7 = kendalltau(sa_all[trained_idx], sb_all[trained_idx]).statistic
            oof_within_all[r, si] = 0.0 if np.isnan(t10) else float(t10)
            oof_within_tr[r, si] = 0.0 if np.isnan(t7) else float(t7)

    # Nested 5-fold OOS regret
    regret = compute_nested_oos_regret(fold_scores, model_names=models, trained_indices=trained_idx)

    # Stage 2: R=20 true independent-fit 12-vs-12 story split halves
    halves = make_balanced_halves(story, n_splits=n_splits, seed=20261216)
    scores_a = np.full((n_splits, n_subj, n_models, L_max), np.nan, dtype=np.float64)
    scores_b = np.full((n_splits, n_subj, n_models, L_max), np.nan, dtype=np.float64)
    half_tasks = [(r, ma, mb) for r, (ma, mb) in enumerate(halves)]
    print(f"[{experiment}] Stage 2: running R={n_splits} independent 12-vs-12 split halves on {workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(worker_state,)) as ex:
        futs = [ex.submit(_eval_half_pair_worker, t) for t in half_tasks]
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            r = res["r"]
            scores_a[r] = res["scores_a"]
            scores_b[r] = res["scores_b"]
            done += 1
            if done % 5 == 0 or done == n_splits:
                print(f"[{experiment}] split-half pairs {done}/{n_splits} done ({time.perf_counter() - t0:.1f}s)", flush=True)

    indep_split = split_half_tau_summary(scores_a, scores_b, trained_indices=trained_idx, fixed_layers=fixed_layers)

    return {
        "experiment": experiment,
        "subjects": subjects,
        "models": models,
        "trained_models": TRAINED_MODELS,
        "scores_npy_max_abs_diff": float(diff),
        "independent_split_half_12vs12": indep_split,
        "oof_story_split_half_200": {
            "R": n_oof,
            "all_models_per_subject_mean": [float(x) for x in oof_within_all.mean(axis=0)],
            "all_models_median_across_subjects": float(np.median(oof_within_all.mean(axis=0))),
            "trained_only_per_subject_mean": [float(x) for x in oof_within_tr.mean(axis=0)],
            "trained_only_median_across_subjects": float(np.median(oof_within_tr.mean(axis=0))),
        },
        "nested_5fold_oos_regret": regret,
        "runtime_seconds": float(time.perf_counter() - t0),
    }


def main():
    parser = argparse.ArgumentParser(description="Pereira2018 split-half reliability and nested OOS regret")
    parser.add_argument("--experiments", nargs="+", default=["243sentences", "384sentences"])
    parser.add_argument("--n-splits", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    paths.add_path_args(parser)
    args = parser.parse_args()
    data_dir, feat_dir, _, _ = paths.apply_path_env(args)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for exp in args.experiments:
        res = run_experiment(exp, n_splits=args.n_splits, workers=args.workers, data_dir=data_dir, feat_dir=feat_dir)
        out[exp] = res
        sh_tr = res["independent_split_half_12vs12"]["trained_only"]["independent_half_loo_layers"]
        sh_all = res["independent_split_half_12vs12"]["all_models"]["independent_half_loo_layers"]
        reg_tr = res["nested_5fold_oos_regret"]["trained_only"]
        reg_all = res["nested_5fold_oos_regret"]["all_models"]
        print(f"\n=== [{exp}] Reliability & Regret Summary ({res['runtime_seconds']:.1f}s) ===", flush=True)
        print(f"  Indep 12v12 split-half trained7: within_med={sh_tr['overall_median_of_subject_within_tau']:+.3f} vs between_med={sh_tr['overall_median_of_subject_between_tau']:+.3f}")
        print(f"  Indep 12v12 split-half all10   : within_med={sh_all['overall_median_of_subject_within_tau']:+.3f} vs between_med={sh_all['overall_median_of_subject_between_tau']:+.3f}")
        print(f"  OOS Regret trained7 (model-only): mean={reg_tr['group_mean_regret_model_only']:+.5f} (+/- {reg_tr['group_se_across_subj_model_only']:.5f}), naive={reg_tr['group_mean_naive_model']:+.5f}")
        print(f"  OOS Regret trained7 (joint m,l) : mean={reg_tr['group_mean_regret_joint']:+.5f}, naive={reg_tr['group_mean_naive_joint']:+.5f}")
        print(f"  OOS Regret all10    (model-only): mean={reg_all['group_mean_regret_model_only']:+.5f} (+/- {reg_all['group_se_across_subj_model_only']:.5f}), naive={reg_all['group_mean_naive_model']:+.5f}")

    out_path = RESULTS_DIR / "reliability_regret.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
