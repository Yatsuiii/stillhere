"""Run the pre-registered analysis (PREREG.md). Usage: python run.py NC_PATH OUT_DIR EXPERIMENT [--shuffle-null]"""
import json, os, sys, time
import numpy as np
import encode, features, ranking


def main(nc_path, out_dir, experiment, shuffle_null=False):
    os.makedirs(out_dir, exist_ok=True)
    sentences, story, brain = encode.load_experiment(nc_path, experiment)
    subjects = sorted(brain)
    print(experiment, "subjects:", subjects, "sentences:", len(sentences), "stories:", len(set(story)), flush=True)
    names = features.MODELS
    feats = {m: features.cached(m, list(sentences), os.path.join(out_dir, "features")) for m in names}
    L = max(f.shape[0] for f in feats.values())
    scores = np.full((len(subjects), len(names), L), np.nan)
    rng = np.random.default_rng(0)
    perms = {s: rng.permutation(len(sentences)) for s in subjects} if shuffle_null else None
    t0 = time.time()
    for si, s in enumerate(subjects):
        Y = brain[s][perms[s]] if shuffle_null else brain[s]
        for mi, m in enumerate(names):
            for li in range(feats[m].shape[0]):
                scores[si, mi, li] = encode.subject_score(feats[m][li].astype(np.float64), Y, story)
            print(f"  {s} {m:16s} best layer r={np.nanmax(scores[si, mi]):.3f}  ({time.time()-t0:.0f}s)", flush=True)
    tag = "shuffle_null" if shuffle_null else "scores"
    np.save(os.path.join(out_dir, f"{tag}.npy"), scores)
    json.dump(dict(experiment=experiment, subjects=subjects, models=names, n_sentences=len(sentences)), open(os.path.join(out_dir, f"{tag}.meta.json"), "w"))
    if shuffle_null:
        print("C2 max |median r| over all model layers:", float(np.nanmax(np.abs(scores)))); return
    res = ranking.loo_rankings(scores)
    null = ranking.tau_null(res["person_score"], res["group_score"], n_perm=1000, seed=0)
    out = dict(experiment=experiment, subjects=subjects, models=names,
               tau=res["tau"].tolist(), median_tau=float(np.median(res["tau"])), null_median_tau_mean=float(null.mean()),
               null_median_tau_p95=float(np.percentile(null, 95)), null_median_tau_p99=float(np.percentile(null, 99)),
               person_score=res["person_score"].tolist(), group_score=res["group_score"].tolist(),
               person_rank=res["person_rank"].tolist(), group_rank=res["group_rank"].tolist(), layer=res["layer"].tolist(),
               pair_agreement=ranking.pair_agreement(res["person_score"], res["group_score"], names))
    json.dump(out, open(os.path.join(out_dir, "result.json"), "w"), indent=1)
    print("median tau", out["median_tau"], "null p95", out["null_median_tau_p95"], "per person", np.round(res["tau"], 2).tolist())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], shuffle_null="--shuffle-null" in sys.argv)
