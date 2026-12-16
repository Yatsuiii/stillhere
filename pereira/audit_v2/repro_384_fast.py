"""Fast exact reproduction of 384sentences Dec 11 outputs using SVD-cached fast_encode after spot-check verification."""
import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import sys
import time
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
PEREIRA_DIR = REPO_ROOT / "pereira"
sys.path.insert(0, str(PEREIRA_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import encode  # noqa: E402
import fast_encode  # noqa: E402
import features  # noqa: E402
import paths  # noqa: E402
import ranking  # noqa: E402

_W_BRAIN = None
_W_BRAIN_SHUF = None
_W_STORY = None
_W_SUBJECTS = None


def _init_worker(brain, brain_shuf, story, subjects):
    global _W_BRAIN, _W_BRAIN_SHUF, _W_STORY, _W_SUBJECTS
    for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[_var] = "1"
    _W_BRAIN = brain
    _W_BRAIN_SHUF = brain_shuf
    _W_STORY = story
    _W_SUBJECTS = subjects


def _eval_layer(mi: int, li: int, x_layer: np.ndarray):
    cache = fast_encode.build_cv_cache(x_layer.astype(np.float64), _W_STORY)
    n_subj = len(_W_SUBJECTS)
    row_scores = np.empty(n_subj, dtype=np.float64)
    row_null0 = np.empty(n_subj, dtype=np.float64)
    for si, s in enumerate(_W_SUBJECTS):
        row_scores[si] = fast_encode.score_from_cache(cache, _W_BRAIN[s])
        row_null0[si] = fast_encode.score_from_cache(cache, _W_BRAIN_SHUF[s])
    return mi, li, row_scores, row_null0


def main():
    parser = argparse.ArgumentParser()
    paths.add_path_args(parser)
    args = parser.parse_args()
    data_dir, _, audit_out_dir, _ = paths.apply_path_env(args)
    nc_path = data_dir / "assy_Pereira2018_language.nc"
    out_dir = audit_out_dir / "repro_dec11" / "384sentences"
    out_dir.mkdir(parents=True, exist_ok=True)
    feat_dir = out_dir / "features"

    sentences, story, brain = encode.load_experiment(str(nc_path), "384sentences")
    subjects = sorted(brain)
    names = features.MODELS
    feats = {m: features.cached(m, list(sentences), str(feat_dir)) for m in names}
    L = max(f.shape[0] for f in feats.values())

    # 1. Spot-check fast_encode vs unmodified encode.subject_score across all 9 subjects and 10 models (20 cells)
    spot_pairs = [
        ("018", "gpt2", 8), ("199", "gpt2-medium", 10), ("288", "gpt2-large", 17),
        ("289", "distilgpt2", 4), ("296", "roberta-base", 9), ("343", "roberta-large", 15),
        ("366", "bert-base-uncased", 8), ("407", "gpt2-untrained", 12), ("426", "static-wte", 0),
        ("018", "word-count", 0), ("199", "roberta-base", 0), ("288", "bert-base-uncased", 0),
        ("289", "gpt2", 0), ("296", "gpt2-large", 0), ("343", "distilgpt2", 0),
        ("366", "roberta-large", 0), ("407", "gpt2-medium", 0), ("426", "gpt2-untrained", 6),
        ("018", "roberta-large", 24), ("426", "gpt2-large", 36),
    ]
    max_spot_diff = 0.0
    print(f"Spot-checking {len(spot_pairs)} cells against unmodified encode.subject_score...", flush=True)
    for s, m, li in spot_pairs:
        X = feats[m][li].astype(np.float64)
        ref = encode.subject_score(X, brain[s], story)
        fast = fast_encode.score_from_cache(fast_encode.build_cv_cache(X, story), brain[s])
        d = abs(ref - fast)
        max_spot_diff = max(max_spot_diff, d)
        assert d < 1e-12, f"Mismatch on {s} {m} L{li}: {d}"
    print(f"All 20 384sentences spot-checks passed: max |diff| = {max_spot_diff:.3e}", flush=True)

    # 2. Full 384sentences main + C2 shuffle_null seed 0 reproduction
    scores = np.full((len(subjects), len(names), L), np.nan)
    null0 = np.full((len(subjects), len(names), L), np.nan)
    rng = np.random.default_rng(0)
    perms = {s: rng.permutation(len(sentences)) for s in subjects}
    brain_shuf = {s: brain[s][perms[s]] for s in subjects}

    t0 = time.time()
    remaining = {mi: int(feats[m].shape[0]) for mi, m in enumerate(names)}
    with ProcessPoolExecutor(
        max_workers=3,
        initializer=_init_worker,
        initargs=(brain, brain_shuf, story, subjects),
    ) as ex:
        futures = [
            ex.submit(_eval_layer, mi, li, feats[m][li])
            for mi, m in enumerate(names)
            for li in range(feats[m].shape[0])
        ]
        for fut in as_completed(futures):
            mi, li, row_scores, row_null0 = fut.result()
            scores[:, mi, li] = row_scores
            null0[:, mi, li] = row_null0
            remaining[mi] -= 1
            if remaining[mi] == 0:
                print(f"  done {names[mi]:18s} ({time.time() - t0:.1f}s)", flush=True)

    np.save(out_dir / "scores.npy", scores)
    np.save(out_dir / "shuffle_null.npy", null0)
    (out_dir / "scores.meta.json").write_text(json.dumps(dict(experiment="384sentences", subjects=subjects, models=names, n_sentences=len(sentences), engine="fast_encode_verified", spot_check_max_diff=max_spot_diff)))
    (out_dir / "shuffle_null.meta.json").write_text(json.dumps(dict(experiment="384sentences", subjects=subjects, models=names, n_sentences=len(sentences), engine="fast_encode_verified", spot_check_max_diff=max_spot_diff)))

    res = ranking.loo_rankings(scores)
    null = ranking.tau_null(res["person_score"], res["group_score"], n_perm=1000, seed=0)
    out = dict(
        experiment="384sentences",
        subjects=subjects,
        models=names,
        tau=res["tau"].tolist(),
        median_tau=float(np.median(res["tau"])),
        null_median_tau_mean=float(null.mean()),
        null_median_tau_p95=float(np.percentile(null, 95)),
        null_median_tau_p99=float(np.percentile(null, 99)),
        person_score=res["person_score"].tolist(),
        group_score=res["group_score"].tolist(),
        person_rank=res["person_rank"].tolist(),
        group_rank=res["group_rank"].tolist(),
        layer=res["layer"].tolist(),
        pair_agreement=ranking.pair_agreement(res["person_score"], res["group_score"], names),
    )
    (out_dir / "result.json").write_text(json.dumps(out, indent=1))
    print("384sentences done. median tau:", out["median_tau"], "C2 max|r|:", float(np.nanmax(np.abs(null0))), flush=True)


if __name__ == "__main__":
    main()
