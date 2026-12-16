"""Diagnostic for within-story and within-passage sentence-position confounds in Pereira2018.

Quantifies why story-block permutation (`block_perm`) preserving within-story order produces
positive mean scores (~+0.005 global on 243, ~+0.032 on 384), whereas shuffling row/within-story
order (`uniform_row_perm` and `block_perm_shuffled_within`) collapses mean score to zero.
"""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import xarray as xr

AUDIT_DIR = Path(__file__).resolve().parent
PEREIRA_DIR = AUDIT_DIR.parent
sys.path.insert(0, str(PEREIRA_DIR))
sys.path.insert(0, str(AUDIT_DIR))

import diagnostics  # noqa: E402
import fast_encode  # noqa: E402
import paths  # noqa: E402

RESULTS_DIR = AUDIT_DIR / "results"
DIAG_CELLS = [
    ("word-count", 0),
    ("static-wte", 0),
    ("gpt2", 1),
    ("gpt2", 11),
    ("gpt2-medium", 3),
    ("gpt2-large", 16),
    ("roberta-base", 4),
    ("roberta-large", 15),
    ("bert-base-uncased", 8),
    ("gpt2-untrained", 3),
]


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    am = a - np.mean(a)
    bm = b - np.mean(b)
    den = float(np.sqrt(np.sum(am * am) * np.sum(bm * bm)))
    if den < 1e-12:
        return 0.0
    return float(np.sum(am * bm) / den)


def build_position_arrays(story: np.ndarray, passage_label: np.ndarray, passage_idx_coord: np.ndarray):
    n = len(story)
    story_pos = np.zeros(n, dtype=np.float64)
    story_rel_pos = np.zeros(n, dtype=np.float64)
    for st in sorted(set(story.tolist())):
        idx = np.where(story == st)[0]
        k = np.arange(len(idx), dtype=np.float64)
        story_pos[idx] = k
        story_rel_pos[idx] = k / max(1, len(idx) - 1)

    pass_pos = np.zeros(n, dtype=np.float64)
    for pl in sorted(set(passage_label.tolist())):
        idx = np.where(passage_label == pl)[0]
        pass_pos[idx] = np.arange(len(idx), dtype=np.float64)

    return story_pos, story_rel_pos, pass_pos


def perm_with_within_rule(
    Y: np.ndarray,
    rule: str,
    rng: np.random.Generator,
    meta: dict,
) -> np.ndarray:
    N = Y.shape[0]
    story_idx = meta["story_idx"]
    if rule == "uniform_row_perm":
        return Y[rng.permutation(N)]
    if rule in ("block_perm", "block_perm_reversed_within", "block_perm_shuffled_within"):
        # Size-matched story permutation on 243; whole-story on 384
        p_story = np.empty(N, dtype=np.int64)
        if meta["experiment"] == "243sentences":
            for _, group_ids in sorted(meta["size_groups"].items()):
                if len(group_ids) <= 1:
                    for gi in group_ids:
                        p_story[story_idx[gi]] = story_idx[gi]
                    continue
                perm = rng.permutation(len(group_ids))
                for pos, tgt_pos in enumerate(perm):
                    src_idx = story_idx[group_ids[tgt_pos]]
                    if rule == "block_perm_reversed_within":
                        src_idx = src_idx[::-1]
                    elif rule == "block_perm_shuffled_within":
                        src_idx = rng.permutation(src_idx)
                    p_story[story_idx[group_ids[pos]]] = src_idx
        else:
            n_st = len(story_idx)
            perm = rng.permutation(n_st)
            for pos in range(n_st):
                src_idx = story_idx[perm[pos]]
                if rule == "block_perm_reversed_within":
                    src_idx = src_idx[::-1]
                elif rule == "block_perm_shuffled_within":
                    src_idx = rng.permutation(src_idx)
                p_story[story_idx[pos]] = src_idx
        return Y[p_story]
    raise ValueError(rule)


def run_for_experiment(experiment: str, n_seeds: int = 100) -> dict:
    t0 = time.perf_counter()
    ds = xr.open_dataset(str(diagnostics.NC_PATH))
    rows = ds["experiment"].values == experiment
    pidx_coord = ds["passage_index"].values[rows].astype(np.float64)
    _, story, passage_label, brain, feats = diagnostics.load_experiment_full(experiment)
    subjects = sorted(brain)
    meta = diagnostics.build_block_metadata(story, passage_label, experiment)
    story_pos, story_rel_pos, pass_pos = build_position_arrays(story, passage_label, pidx_coord)

    wc = feats["word-count"][0, :, 0].astype(np.float64)
    # Within-story position correlations with word-count and brain PC1 / voxel mean
    wc_corr_story_pos = _pearson(wc, story_pos)
    wc_corr_pass_pos = _pearson(wc, pass_pos)

    subj_corr = {}
    for s in subjects:
        Y = brain[s]
        Yc = Y - Y.mean(axis=0, keepdims=True)
        u, sv, _ = np.linalg.svd(Yc, full_matrices=False)
        pc1 = u[:, 0] * sv[0]
        vox_mean = Y.mean(axis=1)
        subj_corr[s] = {
            "abs_r_pc1_story_pos": abs(_pearson(pc1, story_pos)),
            "abs_r_pc1_pass_pos": abs(_pearson(pc1, pass_pos)),
            "abs_r_pc1_word_count": abs(_pearson(pc1, wc)),
            "r_voxmean_story_pos": _pearson(vox_mean, story_pos),
            "r_voxmean_pass_pos": _pearson(vox_mean, pass_pos),
            "r_voxmean_word_count": _pearson(vox_mean, wc),
        }

    # Explicit position-feature encoding scores via exact fast_encode
    pos_features = {
        "within_story_pos": story_pos[:, None],
        "within_story_rel_pos": story_rel_pos[:, None],
        "within_story_pos_quad": np.column_stack([story_pos, story_pos ** 2]),
    }
    if experiment == "384sentences":
        pos_features["within_passage_pos"] = pass_pos[:, None]
        pos_features["story_plus_passage_pos"] = np.column_stack([story_pos, story_pos ** 2, pass_pos])

    explicit_position_scores = {}
    for fname, Xpos in pos_features.items():
        cache = fast_encode.build_cv_cache(Xpos, story)
        per_s = {s: float(fast_encode.score_from_cache(cache, brain[s])) for s in subjects}
        vals = list(per_s.values())
        explicit_position_scores[fname] = {
            "per_subject": per_s,
            "mean": float(np.mean(vals)),
            "median": float(np.median(vals)),
        }

    # Permutation diagnostic across 4 rules on representative cells (B=100)
    packed = diagnostics.pack_cell_group(DIAG_CELLS, feats, story)
    rules = [
        "uniform_row_perm",
        "block_perm",
        "block_perm_reversed_within",
        "block_perm_shuffled_within",
    ]
    perm_summary = {}
    for rule in rules:
        arr = np.empty((n_seeds, len(subjects), len(DIAG_CELLS)), dtype=np.float64)
        for si, s in enumerate(subjects):
            Ys = []
            for seed in range(n_seeds):
                rng = np.random.default_rng(seed)
                for k in range(si + 1):
                    perm_Y = perm_with_within_rule(brain[s], rule, rng, meta)
                    if k == si:
                        Ys.append(perm_Y)
            arr[:, si, :] = diagnostics.eval_packed_batch(packed, Ys)

        # Global mean and MC_SE over seed-means (matching Phase 2 bias gate definition)
        seed_means = arr.mean(axis=(1, 2))
        global_mean = float(np.mean(seed_means))
        mc_se = float(np.std(seed_means, ddof=1) / np.sqrt(n_seeds))
        per_cell = {}
        for ci, (m, li) in enumerate(DIAG_CELLS):
            c_seeds = arr[:, :, ci].mean(axis=1)
            c_mean = float(np.mean(c_seeds))
            c_se = float(np.std(c_seeds, ddof=1) / np.sqrt(n_seeds))
            per_cell[f"{m}_L{li}"] = {
                "mean": c_mean,
                "mc_se": c_se,
                "z": float(c_mean / c_se) if c_se > 0 else 0.0,
            }
        perm_summary[rule] = {
            "B": n_seeds,
            "global_mean": global_mean,
            "mc_se": mc_se,
            "z": float(global_mean / mc_se) if mc_se > 0 else 0.0,
            "empirical_sd_all_cells": float(np.std(arr, ddof=1)),
            "per_cell": per_cell,
        }

    return {
        "experiment": experiment,
        "n_sentences": len(story),
        "n_stories": len(set(story.tolist())),
        "n_subjects": len(subjects),
        "stimulus_correlations": {
            "word_count_vs_within_story_pos": wc_corr_story_pos,
            "word_count_vs_within_passage_pos": wc_corr_pass_pos,
        },
        "subject_correlations": subj_corr,
        "explicit_position_scores": explicit_position_scores,
        "permutation_comparison": perm_summary,
        "runtime_seconds": float(time.perf_counter() - t0),
    }


def main():
    parser = argparse.ArgumentParser()
    paths.add_path_args(parser)
    args = parser.parse_args()
    data_dir, feat_dir, out_dir, _ = paths.apply_path_env(args)
    diagnostics.NC_PATH = data_dir / "assy_Pereira2018_language.nc"
    diagnostics.FEAT_BASE = feat_dir
    diagnostics.OUT_PHASE2 = out_dir / "phase2"

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for exp in ["243sentences", "384sentences"]:
        res = run_for_experiment(exp, n_seeds=100)
        out[exp] = res
        print(f"\n=== [{exp}] Position confound diagnostic ({res['runtime_seconds']:.1f}s) ===", flush=True)
        print("Stimulus r(wc, story_pos):", round(res["stimulus_correlations"]["word_count_vs_within_story_pos"], 4))
        print("Stimulus r(wc, pass_pos): ", round(res["stimulus_correlations"]["word_count_vs_within_passage_pos"], 4))
        for k, v in res["explicit_position_scores"].items():
            print(f"  explicit feature {k:24s}: mean={v['mean']:+.5f}, median={v['median']:+.5f}")
        for rule, rv in res["permutation_comparison"].items():
            wc_stat = rv["per_cell"]["word-count_L0"]
            g_stat = rv["per_cell"]["gpt2_L11"]
            print(
                f"  {rule:28s}: global={rv['global_mean']:+.5f} +/- {rv['mc_se']:.5f} (z={rv['z']:+.2f}) | "
                f"wc={wc_stat['mean']:+.5f} (z={wc_stat['z']:+.1f}) | gpt2L11={g_stat['mean']:+.5f} (z={g_stat['z']:+.1f})"
            )

    out_path = RESULTS_DIR / "position_diagnostic.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
