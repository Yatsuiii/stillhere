"""veq PREREG section 6: a GloVe ridge trained on Narratives merlin, sherlock and 21styear, forecasting bronx, scored with veq against
word rate and the envelope, next to a shuffled-vector control. Exploratory, one run. Healthy volunteers, public CC0 data.

  python veq/examples/narratives_bronx.py train DATA    group-mean training BOLD per story (parcels), GloVe, ridge fit
  python veq/examples/narratives_bronx.py test DATA     per-listener bronx parcel BOLD (only after section 6 is pushed)
  python veq/examples/narratives_bronx.py score DATA OUT  forecasts, veq scores, results JSON into OUT

DATA is a scratch folder outside the repository; downloaded scans are reduced to parcels and deleted."""
import csv
import gzip
import io
import json
import os
import re
import sys
import tempfile
import time
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import veq  # noqa: E402
from veq.regressors import envelope_per_second, hrf_regressor, word_rate_per_second  # noqa: E402

B = "https://fcp-indi.s3.amazonaws.com/data/Projects/narratives"
LIST = "https://fcp-indi.s3.amazonaws.com/?prefix=data/Projects/narratives/derivatives/fmriprep/{sub}/func/{sub}_task-{story}_&list-type=2"
PART = "https://s3.amazonaws.com/openneuro.org/ds002345/participants.tsv"
GLOVE = "https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz"
ANNOT = ("https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/"
         "Parcellations/FreeSurfer5.3/fsaverage5/label/{h}.Schaefer2018_400Parcels_7Networks_order.annot")
TRAIN, TEST = ["merlin", "sherlock", "21styear"], "bronx"
TR, HP, MAX_LISTENERS, NV = 1.5, 0.01, 20, 10242
DELAYS = [2, 3, 4, 5, 6, 7, 8]
ALPHAS = np.logspace(1, 6, 11)
N_AREAS, SEED = 40, 20261129
WINDOW = (8, 365)  # bronx story volumes: event_meta onset 8, duration 357
SCORE_KW = dict(tr=TR, high_pass=HP, min_shift=15, ks=(1, 2, 4, 8, 16, 32, 46), reps=20, seed=SEED, nboot=10_000)


def get(url, dst=None):
    last = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=300) as r:
                data = r.read()
            if dst:
                open(dst, "wb").write(data)
            return data
        except Exception as e:  # network retry
            last = e
            time.sleep(2 ** attempt)
    raise SystemExit(f"fetch failed: {url}: {last}")


# ---- stimulus side ---------------------------------------------------------------------------------------------------------------
def words(story):
    out = []
    for row in csv.reader(io.StringIO(get(f"{B}/stimuli/gentle/{story}/align.csv").decode())):
        if len(row) >= 4 and row[2] not in ("", None):
            out.append((row[1].lower(), float(row[2])))
    return out


def audio(story, td):
    import soundfile as sf
    get(f"{B}/stimuli/{story}_audio.wav", f"{td}/a.wav")
    x, sr = sf.read(f"{td}/a.wav")
    return x, sr


def glove(data, vocab):
    path = f"{data}/glove100.gz"
    if not os.path.exists(path):
        get(GLOVE, path)
    vec = {}
    with gzip.open(path, "rt", encoding="utf8") as f:
        for line in f:
            w, rest = line.split(" ", 1)
            if w in vocab:
                vec[w] = np.array(rest.split(), dtype=float)
    return vec


def features(ws, n_sec, vec):
    V = np.zeros((n_sec, 100)); C = np.zeros(n_sec)
    for w, t in ws:
        k = int(t)
        if 0 <= k < n_sec:
            if w in vec:
                V[k] += vec[w]
            C[k] += 1
    nz = C > 0
    V[nz] /= C[nz, None]
    return np.column_stack([V, C])


def delay(X):
    out = []
    for d in DELAYS:
        Y = np.zeros_like(X); Y[d:] = X[:len(X) - d]; out.append(Y)
    return np.hstack(out)


# ---- brain side ------------------------------------------------------------------------------------------------------------------
def listeners(story):
    part = list(csv.DictReader(io.StringIO(get(PART).decode()), delimiter="\t"))
    excl = json.loads(get(f"{B}/code/scan_exclude.json").decode()).get(story, {})
    return [p["participant_id"] for p in part if story in p["task"].split(",") and p["participant_id"] not in excl]


def audio_start(story):
    """Seconds into the scan at which the story's audio file starts: the onset of the first row of the first listener's BIDS
    events.tsv (PREREG section 7)."""
    sub = listeners(story)[0]
    xml = get(f"https://s3.amazonaws.com/openneuro.org?prefix=ds002345/{sub}/func/{sub}_task-{story}&list-type=2").decode()
    key = sorted(re.findall(r"<Key>([^<]*_events\.tsv)</Key>", xml))[0]
    rows = list(csv.DictReader(io.StringIO(get(f"https://s3.amazonaws.com/openneuro.org/{key}").decode()), delimiter="\t"))
    return float(rows[0]["onset"])


def bold_keys(sub, story):
    keys = sorted(set(re.findall(r"<Key>([^<]*space-fsaverage5_hemi-[LR]\.func\.gii)</Key>", get(LIST.format(sub=sub, story=story)).decode())))
    runs = sorted({k.split("_space-")[0] for k in keys})
    return [f"{runs[0]}_space-fsaverage5_hemi-{h}.func.gii" for h in "LR"] if runs else None


def parcels(data):
    import nibabel as nib
    labs = []
    for h in ("lh", "rh"):
        p = f"{data}/{h}.annot"
        if not os.path.exists(p):
            get(ANNOT.format(h=h), p)
        lab, _, names = nib.freesurfer.read_annot(p)
        labs.append((lab, [n.decode() for n in names]))
    return labs


def listener_parcels(sub, story, labs):
    """(400, volumes) parcel means of one listener's raw fsaverage5 BOLD, or None if the files are missing or the wrong size."""
    import nibabel as nib
    keys = bold_keys(sub, story)
    if not keys:
        return None
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for k, (lab, _) in zip(keys, labs):
            get(f"https://fcp-indi.s3.amazonaws.com/{k}", f"{td}/h.gii")
            X = np.column_stack([d.data for d in nib.load(f"{td}/h.gii").darrays]).astype(np.float64)
            if X.shape[0] != NV:
                return None
            X[~np.isfinite(X)] = np.nan
            rows += [np.nanmean(X[lab == i], 0) if np.isfinite(X[lab == i]).any() else np.full(X.shape[1], np.nan) for i in range(1, 201)]
    out = np.array(rows)
    return out if np.isfinite(out).all() else None  # a parcel with no finite vertex at some volume drops the listener


def clean(A):
    return veq.clean(A, TR, HP)


def parcel_names(labs):
    return [n for _, names in labs for n in names[1:]]


# ---- stages ----------------------------------------------------------------------------------------------------------------------
def train(data):
    os.makedirs(f"{data}/train", exist_ok=True)
    labs = parcels(data)
    log = {}
    for story in TRAIN:
        dst = f"{data}/train/{story}.npz"
        if os.path.exists(dst):
            log[story] = json.load(open(f"{data}/train/{story}.json"))
            continue
        acc, n, used = None, None, []
        for sub in listeners(story):
            if len(used) == MAX_LISTENERS:
                break
            X = listener_parcels(sub, story, labs)
            if X is None:
                continue
            X = clean(X)
            if acc is None:
                acc, n = X.copy(), X.shape[1]
            else:
                m = min(n, X.shape[1]); acc = acc[:, :m] + X[:, :m]; n = m
            used.append(sub)
            print(story, sub, X.shape, flush=True)
        np.savez_compressed(dst, bold=acc / len(used))
        log[story] = {"listeners": used, "volumes": int(n)}
        json.dump(log[story], open(f"{data}/train/{story}.json", "w"), indent=1)

    ws = {s: words(s) for s in TRAIN + [TEST]}
    vec = glove(data, {w for v in ws.values() for w, _ in v})
    sets, starts = {}, {}
    for story in TRAIN:
        Y = np.load(f"{data}/train/{story}.npz")["bold"]
        t0 = starts[story] = audio_start(story)
        n_sec = int(Y.shape[1] * TR - t0)
        t = np.arange(n_sec) + 0.5 + t0  # scan time of each audio second
        keep = t <= (Y.shape[1] - 1) * TR
        Y1 = np.stack([np.interp(t[keep], np.arange(Y.shape[1]) * TR, r) for r in Y], 1)
        sets[story] = {"X": features(ws[story], n_sec, vec)[keep][10:], "Y": Y1[10:]}
    mu = np.vstack([v["X"] for v in sets.values()]).mean(0)
    sd = np.vstack([v["X"] for v in sets.values()]).std(0); sd[sd == 0] = 1
    z = lambda A: (A - A.mean(0)) / (A.std(0) + 1e-9)
    Xs = {s: delay((v["X"] - mu) / sd) for s, v in sets.items()}
    Ys = {s: z(v["Y"]) for s, v in sets.items()}
    cv = np.zeros((len(ALPHAS), 400))
    for held in TRAIN:
        Xtr = np.vstack([Xs[s] for s in TRAIN if s != held]); Ytr = np.vstack([Ys[s] for s in TRAIN if s != held])
        U, sv, Vt = np.linalg.svd(Xtr, full_matrices=False); UtY = U.T @ Ytr
        for i, a in enumerate(ALPHAS):
            P = Xs[held] @ (Vt.T @ ((sv / (sv ** 2 + a))[:, None] * UtY))
            cv[i] += (z(P) * Ys[held]).mean(0) / len(TRAIN)
    best = int(np.argmax(cv.mean(1)))
    U, sv, Vt = np.linalg.svd(np.vstack(list(Xs.values())), full_matrices=False)
    W = Vt.T @ ((sv / (sv ** 2 + ALPHAS[best]))[:, None] * (U.T @ np.vstack(list(Ys.values()))))
    areas = np.argsort(-cv[best])[:N_AREAS]
    names = parcel_names(labs)
    np.savez(f"{data}/ridge.npz", W=W, mu=mu, sd=sd, areas=areas)
    fitlog = {"train": log, "audio_start_s": starts, "glove_words_found": len(vec), "alpha": float(ALPHAS[best]),
              "loso_r_mean_all_parcels": [float(v) for v in cv.mean(1)], "loso_r_scored_areas": [float(cv[best, a]) for a in areas],
              "scored_areas": [names[a] for a in areas]}
    json.dump(fitlog, open(f"{data}/fit.json", "w"), indent=1)
    print(json.dumps({k: fitlog[k] for k in ("alpha", "glove_words_found")}), "top area r", round(float(cv[best, areas[0]]), 3))


def test(data):
    os.makedirs(f"{data}/test", exist_ok=True)
    labs = parcels(data)
    subs = listeners(TEST)
    got = {}
    for sub in subs:
        dst = f"{data}/test/{sub}.npy"
        if os.path.exists(dst):
            got[sub] = "ok"; continue
        X = listener_parcels(sub, TEST, labs)
        if X is None:
            got[sub] = "missing or wrong size"; continue
        np.save(dst, X.astype(np.float32)); got[sub] = "ok"
        print(sub, X.shape, flush=True)
    json.dump(got, open(f"{data}/test/listeners.json", "w"), indent=1)


def score(data, out):
    m = np.load(f"{data}/ridge.npz")
    areas = m["areas"]
    got = json.load(open(f"{data}/test/listeners.json"))
    subs = [s for s, v in got.items() if v == "ok"]
    raw = {s: np.load(f"{data}/test/{s}.npy") for s in subs}
    T = min(v.shape[1] for v in raw.values())
    a, b = WINDOW
    if T < b:
        raise SystemExit(f"bronx scans have {T} volumes, the window needs {b}")
    bold = {s: v[areas, a:b] for s, v in raw.items()}

    ws = words(TEST)
    with tempfile.TemporaryDirectory() as td:
        x, sr = audio(TEST, td)
    t0 = audio_start(TEST)
    n_sec = int(np.ceil(T * TR)) + 10
    vocab = sorted({w for w, _ in ws})
    vec = glove(data, set(vocab) | {w for s in TRAIN for w, _ in words(s)})
    have = [w for w in vocab if w in vec]
    perm = np.random.default_rng(SEED).permutation(len(have))
    shuf = {w: vec[have[perm[i]]] for i, w in enumerate(have)}

    def forecast(v):
        P1 = delay((features(ws, n_sec, v) - m["mu"]) / m["sd"]) @ m["W"]  # (n_sec, 400), second k covers [k, k+1)
        t = np.arange(T) * TR - t0  # audio time at each volume
        P = np.stack([np.interp(t, np.arange(n_sec) + 0.5, P1[:, i]) for i in areas])
        return P[:, a:b]

    onsets = [t for _, t in ws]
    base = {"word_rate": hrf_regressor(word_rate_per_second(onsets, n_sec), T, TR, start=-t0)[a:b],
            "envelope": hrf_regressor(envelope_per_second(x, sr)[:n_sec], T, TR, start=-t0)[a:b]}
    res = {"prereg": "veq/PREREG.md sections 6 and 7", "audio_start_s": t0, "listeners_scored": len(subs), "listeners": got, "window": [a, b],
           "fit": json.load(open(f"{data}/fit.json"))}
    for name, v in (("glove", vec), ("shuffled", shuf)):
        r = veq.score(bold, forecast(v), baselines=base, **SCORE_KW)
        res[name] = r
        print(name, json.dumps({"z_mean": r["model"]["z_mean"], "beats": r["verdict"]["beats"],
                                "worth_at_least": r["verdict"]["worth_at_least"],
                                "beyond": {k: r["beyond_baselines"][k] for k in ("z_mean", "group_shift_z", "p_greater_than_zero")},
                                "baselines": {k: round(v["z_mean"], 3) for k, v in r["baselines"].items()}}), flush=True)
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(f"{out}/narratives_bronx.json", "w"), indent=1, sort_keys=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"train": lambda: train(sys.argv[2]), "test": lambda: test(sys.argv[2]), "score": lambda: score(sys.argv[2], sys.argv[3])}[cmd]()
