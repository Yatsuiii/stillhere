"""Exploratory (not preregistered): repeat the C2 row-shuffle null with more seeds to see its spread.
Usage: python null_seeds.py NC_PATH OUT_DIR EXPERIMENT SEED [SEED ...]"""
import os, sys
import numpy as np
import encode, features


def main(nc_path, out_dir, experiment, seeds):
    sentences, story, brain = encode.load_experiment(nc_path, experiment)
    subjects = sorted(brain)
    feats = {m: features.cached(m, list(sentences), os.path.join(out_dir, "features")) for m in features.MODELS}
    L = max(f.shape[0] for f in feats.values())
    for seed in seeds:
        rng = np.random.default_rng(seed)
        perms = {s: rng.permutation(len(sentences)) for s in subjects}
        out = np.full((len(subjects), len(features.MODELS), L), np.nan)
        for si, s in enumerate(subjects):
            for mi, m in enumerate(features.MODELS):
                for li in range(feats[m].shape[0]):
                    out[si, mi, li] = encode.subject_score(feats[m][li].astype(np.float64), brain[s][perms[s]], story)
        np.save(os.path.join(out_dir, f"shuffle_null_seed{seed}.npy"), out)
        print(experiment, "seed", seed, "mean", np.nanmean(out), "sd", np.nanstd(out), "max|r|", np.nanmax(np.abs(out)), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4:]])
