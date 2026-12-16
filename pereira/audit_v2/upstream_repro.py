"""Phase 3 upstream Brain-Score Pereira2018.{243,384}sentences-ridge reproduction.

Implements:
1. Offline cumulative passage-context feature extraction matching brainscore_language
   (_Pereira2018Experiment + prepare_context + HuggingfaceSubject):
   - Causal GPT models hook transformer.h.k outputs BEFORE ln_f and take last token [:, -1, :].
   - Bidirectional masked LMs (BERT, RoBERTa) take mean over non-special tokens [1:-1] of the
     full cumulative passage context (explicitly documented; upstream HuggingfaceSubject only
     implements causal LM hooks).
   - static-wte takes mean wte over the current sentence; word-count takes len(sentence.split()).
2. Exact upstream 10-fold GroupKFold(shuffle=True, random_state=1234) on story with
   unstandardized RidgeCV(alphas=np.logspace(-3, 3, 7), fit_intercept=True, scoring=None)
   and batched Pearson r with +1e-8 norm epsilon:
   - Mode (a) pooled_alpha: one RidgeCV across all subjects' concatenated neuroids per split,
     with official pooled raw score, official S3 ceiling-normalized score, per-subject medians,
     and equal-person mean/median.
   - Mode (b) per_subject_alpha: independent RidgeCV per subject, LOO rankings (all 10 models
     and trained-only 7 models), plus committed GPT layer evaluations.
   - B=20 exchangeable block-permutation null check on per_subject_alpha using an exact
     SVD-cached RidgeGCV engine verified against sklearn RidgeCV to < 1e-10.
3. Per-neuroid (.csv.gz) and per-subject (.csv, .json) exports.
"""
import argparse
import csv
import gzip
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import xarray as xr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "pereira"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import encode  # noqa: E402
import paths  # noqa: E402
import ranking  # noqa: E402

os.environ.setdefault("HF_HOME", str(paths.resolve_hf_home()))

DATA_DIR = paths.resolve_data_dir()
ASSY_PATH = DATA_DIR / "assy_Pereira2018_language.nc"
CEILING_PATHS = {
    "243sentences": DATA_DIR / "ceiling_Pereira2018_243sentences-ridge.nc",
    "384sentences": DATA_DIR / "ceiling_Pereira2018_384sentences-ridge.nc",
}
HF_HUB_DIR = paths.resolve_hf_home() / "hub"
FEAT_ROOT = paths.resolve_audit_out_dir() / "passage_features"
EXPORT_ROOT = paths.resolve_audit_out_dir() / "exports"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

TRAINED_MODELS = [
    "gpt2",
    "gpt2-medium",
    "gpt2-large",
    "distilgpt2",
    "roberta-base",
    "roberta-large",
    "bert-base-uncased",
]
CONTROL_MODELS = ["gpt2-untrained", "static-wte", "word-count"]
ALL_MODELS = TRAINED_MODELS + CONTROL_MODELS

CAUSAL_GPT_MODELS = {"distilgpt2", "gpt2", "gpt2-medium", "gpt2-large", "gpt2-untrained"}
COMMITTED_GPT_LAYERS = {
    "distilgpt2": {"layer_name": "transformer.h.5", "layer_idx": 5},
    "gpt2": {"layer_name": "transformer.h.11", "layer_idx": 11},
    "gpt2-medium": {"layer_name": "transformer.h.22", "layer_idx": 22},
    "gpt2-large": {"layer_name": "transformer.h.33", "layer_idx": 33},
}

UPSTREAM_ALPHAS = np.logspace(-3, 3, 7)
UPSTREAM_N_SPLITS = 10
UPSTREAM_RANDOM_STATE = 1234
PEARSON_EPS = 1e-8


def resolve_intxlnk(path: Path) -> Path:
    """Follow Cygwin/WSL IntxLNK stubs on Windows NTFS to the underlying blob file."""
    cur = path.resolve()
    for _ in range(10):
        if cur.stat().st_size < 4096:
            raw = cur.read_bytes()
            if raw.startswith(b"IntxLNK\x01"):
                rel = raw[8:].decode("utf-16-le").rstrip("\x00")
                cur = (cur.parent / rel).resolve()
                continue
        break
    return cur


def resolve_hf_local_dir(model_name: str, resolved_root: Path) -> Path:
    """Create hardlink-resolved snapshot directory for offline local loading (0 extra disk bytes)."""
    mdir = HF_HUB_DIR / ("models--" + model_name.replace("/", "--"))
    snaps = sorted((mdir / "snapshots").iterdir())
    if len(snaps) != 1:
        raise RuntimeError(f"Expected 1 snapshot for {model_name}, found {snaps}")
    snap = snaps[0]
    out_dir = resolved_root / model_name.replace("/", "--")
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in snap.iterdir():
        if p.is_file():
            dst = out_dir / p.name
            if not dst.exists():
                src = resolve_intxlnk(p)
                if not src.exists():
                    raise FileNotFoundError(f"Resolved blob missing: {src}")
                os.link(src, dst)
    return out_dir


def build_upstream_contexts(ds_exp: xr.Dataset) -> tuple[list[str], list[str], dict]:
    """Build cumulative passage contexts matching brainscore_language._Pereira2018Experiment + prepare_context."""
    sentences = [str(s) for s in ds_exp["sentence"].values]
    passage_labels = [str(p) for p in ds_exp["passage_label"].values]
    passage_indices = [int(x) for x in ds_exp["passage_index"].values]
    stories = [str(s) for s in ds_exp["story"].values]

    contexts = [""] * len(sentences)
    passage_audit = {}
    for label in sorted(set(passage_labels)):
        orig_indices = [i for i, p in enumerate(passage_labels) if p == label]
        p_idx_seq = [passage_indices[i] for i in orig_indices]
        if any(p_idx_seq[k] > p_idx_seq[k + 1] for k in range(len(p_idx_seq) - 1)):
            raise ValueError(f"Non-monotonic passage_index for passage_label={label}: {p_idx_seq}")
        texts = [sentences[i] for i in orig_indices]
        for j, orig_i in enumerate(orig_indices):
            joined = " ".join(p for p in texts[: j + 1] if p.strip() != "")
            contexts[orig_i] = re.sub(r"\s+([.,!?;:])", r"\1", joined)
        passage_audit[label] = {
            "n_sentences": len(orig_indices),
            "passage_indices": p_idx_seq,
            "stories": sorted(set(stories[i] for i in orig_indices)),
        }

    meta = {
        "n_sentences": len(sentences),
        "n_passages": len(passage_audit),
        "sorted_passage_labels": sorted(passage_audit),
        "passage_index_monotonic_verified": True,
    }
    return sentences, contexts, meta


def extract_model_features(
    model_name: str,
    sentences: list[str],
    contexts: list[str],
    resolved_root: Path,
) -> tuple[np.ndarray, dict]:
    """Extract [n_layers, N, dim] float32 features strictly offline on CPU."""
    if model_name == "word-count":
        arr = np.array([[len(s.split())] for s in sentences], dtype=np.float32)[None]
        meta = {
            "model": model_name,
            "input_unit": "current_sentence",
            "layer_names": ["word_count"],
            "shape": list(arr.shape),
        }
        return arr, meta

    import torch
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

    base_hf = "gpt2" if model_name in ("gpt2-untrained", "static-wte") else model_name
    local_dir = resolve_hf_local_dir(base_hf, resolved_root)
    tok = AutoTokenizer.from_pretrained(str(local_dir), local_files_only=True)

    if model_name == "static-wte":
        model = AutoModelForCausalLM.from_pretrained(str(local_dir), local_files_only=True)
        model.eval()
        wte = model.transformer.wte
        vecs = []
        with torch.no_grad():
            for s in sentences:
                enc = tok(s, return_tensors="pt")
                emb = wte(enc["input_ids"]).mean(dim=1).squeeze(0).float().cpu().numpy()
                vecs.append(emb)
        del model
        arr = np.stack(vecs, axis=0)[None].astype(np.float32)
        meta = {
            "model": model_name,
            "input_unit": "current_sentence_mean_wte",
            "layer_names": ["transformer.wte_mean"],
            "shape": list(arr.shape),
        }
        return arr, meta

    if model_name in CAUSAL_GPT_MODELS:
        if model_name == "gpt2-untrained":
            torch.manual_seed(0)
            cfg = AutoConfig.from_pretrained(str(local_dir), local_files_only=True)
            model = AutoModelForCausalLM.from_config(cfg)
        else:
            model = AutoModelForCausalLM.from_pretrained(str(local_dir), local_files_only=True)
        model.eval()
        n_blocks = len(model.transformer.h)
        hooked = {}

        def _make_hook(k: int):
            def _fn(mod, inp, out):
                tensor = out[0] if isinstance(out, tuple) else out
                hooked[k] = tensor[:, -1, :].squeeze(0).detach().float().cpu().numpy()

            return _fn

        handles = [model.transformer.h[k].register_forward_hook(_make_hook(k)) for k in range(n_blocks)]
        per_sample = []
        max_tokens = 0
        with torch.no_grad():
            for ctx in contexts:
                enc = tok(ctx, return_tensors="pt")
                max_tokens = max(max_tokens, int(enc["input_ids"].shape[1]))
                hooked.clear()
                model(**enc)
                per_sample.append(np.stack([hooked[k] for k in range(n_blocks)], axis=0))
        for h in handles:
            h.remove()
        del model
        arr = np.stack(per_sample, axis=1).astype(np.float32)
        meta = {
            "model": model_name,
            "input_unit": "cumulative_passage_context_last_token_pre_ln_f",
            "hook_targets": [f"transformer.h.{k}" for k in range(n_blocks)],
            "layer_names": [f"transformer.h.{k}" for k in range(n_blocks)],
            "committed_layer": COMMITTED_GPT_LAYERS.get(model_name),
            "max_token_length": max_tokens,
            "shape": list(arr.shape),
        }
        return arr, meta

    # Bidirectional masked LMs: roberta-base, roberta-large, bert-base-uncased
    model = AutoModel.from_pretrained(str(local_dir), local_files_only=True)
    model.eval()
    per_sample = []
    max_tokens = 0
    with torch.no_grad():
        for ctx in contexts:
            enc = tok(ctx, return_tensors="pt")
            seq_len = int(enc["input_ids"].shape[1])
            max_tokens = max(max_tokens, seq_len)
            if seq_len <= 2:
                raise ValueError(f"Expected >=3 tokens (including specials) for {model_name}, got {seq_len}")
            hs = model(**enc, output_hidden_states=True).hidden_states
            # Mean over all non-special tokens [1:-1] across the full cumulative passage context
            stacked = torch.stack([h[0, 1:-1].mean(dim=0) for h in hs], dim=0).float().cpu().numpy()
            per_sample.append(stacked)
    n_hs = len(hs)
    del model
    arr = np.stack(per_sample, axis=1).astype(np.float32)
    layer_names = ["embeddings"] + [f"encoder.layer.{k}" for k in range(n_hs - 1)]
    meta = {
        "model": model_name,
        "input_unit": "cumulative_passage_context_mean_non_special_tokens_1_to_-1",
        "upstream_note": (
            "Upstream brainscore_language.HuggingfaceSubject only supports causal LM hooks; "
            "extracted full cumulative passage context mean over non-special tokens [1:-1] "
            "analogous to pereira/features.py."
        ),
        "layer_names": layer_names,
        "max_token_length": max_tokens,
        "shape": list(arr.shape),
    }
    return arr, meta


def ensure_all_passage_features(ds_full: xr.Dataset, experiments: list[str], force: bool = False) -> tuple[dict, dict]:
    """Load or extract cumulative passage-context features, loading each HF model once across experiments."""
    resolved_root = FEAT_ROOT / "_hf_resolved"
    resolved_root.mkdir(parents=True, exist_ok=True)

    exp_contexts = {}
    exp_feats = {exp: {} for exp in experiments}
    exp_metas = {}

    for exp in experiments:
        exp_dir = FEAT_ROOT / exp
        exp_dir.mkdir(parents=True, exist_ok=True)
        ds_exp = ds_full.sel(presentation=(ds_full["experiment"] == exp))
        sentences, contexts, ctx_meta = build_upstream_contexts(ds_exp)
        (exp_dir / "contexts.txt").write_text("\n".join(contexts), encoding="utf-8")
        meta_path = exp_dir / "metadata.json"
        existing = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        exp_contexts[exp] = (sentences, contexts, ctx_meta, exp_dir, meta_path)
        exp_metas[exp] = {
            "experiment": exp,
            "contexts": ctx_meta,
            "models": existing.get("models", {}),
        }

    for m in ALL_MODELS:
        pending_exps = []
        for exp in experiments:
            _, contexts, _, exp_dir, _ = exp_contexts[exp]
            npy_path = exp_dir / f"{m}.npy"
            if not force and npy_path.exists() and m in exp_metas[exp]["models"]:
                arr = np.load(npy_path)
                if arr.shape[1] == len(contexts) and np.isfinite(arr).all():
                    exp_feats[exp][m] = arr
                    continue
            pending_exps.append(exp)

        if not pending_exps:
            continue

        for exp in pending_exps:
            sentences, contexts, _, exp_dir, meta_path = exp_contexts[exp]
            t0 = time.time()
            print(f"[features:{exp}] extracting {m} on CPU...", flush=True)
            arr, m_meta = extract_model_features(m, sentences, contexts, resolved_root)
            if not np.isfinite(arr).all():
                raise ValueError(f"Non-finite features extracted for {exp}/{m}")
            np.save(exp_dir / f"{m}.npy", arr)
            m_meta["extract_seconds"] = round(time.time() - t0, 2)
            exp_metas[exp]["models"][m] = m_meta
            exp_feats[exp][m] = arr
            meta_path.write_text(json.dumps(exp_metas[exp], indent=2), encoding="utf-8")
            print(f"[features:{exp}] saved {m} shape={arr.shape} ({m_meta['extract_seconds']}s)", flush=True)

    return exp_feats, exp_metas


def ensure_passage_features(ds_full: xr.Dataset, exp_name: str, force: bool = False) -> tuple[dict[str, np.ndarray], dict]:
    """Load or extract and cache cumulative passage-context features for one experiment."""
    all_feats, all_metas = ensure_all_passage_features(ds_full, [exp_name], force=force)
    return all_feats[exp_name], all_metas[exp_name]


def pearsonr_1e8(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Upstream batched Pearson r across columns with +1e-8 denominator epsilon."""
    pm = pred - pred.mean(axis=0, keepdims=True)
    ym = y - y.mean(axis=0, keepdims=True)
    num = np.sum(pm * ym, axis=0)
    den = np.sqrt(np.sum(pm ** 2, axis=0) * np.sum(ym ** 2, axis=0)) + PEARSON_EPS
    return num / den


def ridge_gcv_svd_fit_predict(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te: np.ndarray,
    alphas: np.ndarray = UPSTREAM_ALPHAS,
) -> tuple[np.ndarray, float]:
    """Exact SVD implementation of sklearn RidgeCV(alphas=alphas, fit_intercept=True, scoring=None)."""
    n = X_tr.shape[0]
    xm = X_tr.mean(axis=0)
    ym = Y_tr.mean(axis=0)
    Xc = X_tr - xm
    Yc = Y_tr - ym
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    S2 = S ** 2
    UtY = U.T @ Yc
    U2 = U ** 2
    sum_U2 = U2.sum(axis=1)
    ones = np.ones(n, dtype=np.float64)
    U_1 = U.T @ ones
    U_U_1 = U @ U_1
    U_UtY = U @ UtY

    best_mse = None
    best_alpha = float(alphas[0])
    for a in alphas:
        a = float(a)
        D = 1.0 / (S2 + a)
        c = U @ (D[:, None] * UtY) + (Yc - U_UtY) / a
        diag_Ginv = U2 @ D + (1.0 - sum_U2) / a
        Ginv_1 = U @ (D * U_1) + (ones - U_U_1) / a
        d = diag_Ginv - Ginv_1 / n
        looe = c / d[:, None]
        mse = float(np.mean(looe ** 2))
        if best_mse is None or mse < best_mse:
            best_mse = mse
            best_alpha = a

    pred = (X_te - xm) @ (Vt.T @ ((S / (S2 + best_alpha))[:, None] * UtY)) + ym
    return pred, best_alpha


def build_ridge_gcv_cv_cache(
    X: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    alphas: np.ndarray = UPSTREAM_ALPHAS,
) -> list[dict]:
    """Precompute SVD GCV hat/LOOCV operators across the 10 CV splits for fast exact permutations."""
    X = np.asarray(X, dtype=np.float64)
    cache = []
    for tr, te in splits:
        n = len(tr)
        xm = X[tr].mean(axis=0)
        Xc = X[tr] - xm
        Xc_te = X[te] - xm
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        S2 = S ** 2
        U2 = U ** 2
        sum_U2 = U2.sum(axis=1)
        ones = np.ones(n, dtype=np.float64)
        U_1 = U.T @ ones
        U_U_1 = U @ U_1
        XcVt = Xc_te @ Vt.T  # [n_te, k]

        alpha_ops = []
        for a in alphas:
            a = float(a)
            D = 1.0 / (S2 + a)
            diag_Ginv = U2 @ D + (1.0 - sum_U2) / a
            Ginv_1 = U @ (D * U_1) + (ones - U_U_1) / a
            d = (diag_Ginv - Ginv_1 / n)[:, None]  # [n, 1]
            # pred_centered = M_out @ Yc, where M_out = XcVt @ diag(S / (S2 + a)) @ U.T
            M_out = (XcVt * (S * D)[None, :]) @ U.T  # [n_te, n]
            alpha_ops.append((a, D[:, None], d, M_out))

        cache.append({
            "tr": tr,
            "te": te,
            "U": U,
            "alpha_ops": alpha_ops,
        })
    return cache


def score_ridge_gcv_from_cache(
    cache: list[dict],
    Y: np.ndarray,
    subj_slices: dict[str, slice] | None = None,
    subjects: list[str] | None = None,
    return_details: bool = False,
):
    """Score Y [N, V] using precomputed SVD RidgeGCV CV cache."""
    fold_medians = []
    chosen_alphas = []
    split_r = []
    subj_fold_meds = {s: [] for s in (subjects or [])} if subj_slices is not None else None
    for f in cache:
        Y_tr = Y[f["tr"]]
        Y_te = Y[f["te"]]
        ym = Y_tr.mean(axis=0)
        Yc = Y_tr - ym
        U = f["U"]
        UtY = U.T @ Yc
        rem_Y = Yc - U @ UtY

        best_mse = None
        best_a = None
        best_M = None
        for a, D_col, d_col, M_out in f["alpha_ops"]:
            c = U @ (D_col * UtY) + rem_Y / a
            looe = c / d_col
            mse = float(np.mean(looe ** 2))
            if best_mse is None or mse < best_mse:
                best_mse = mse
                best_a = a
                best_M = M_out
        pred = best_M @ Yc + ym
        r_vec = pearsonr_1e8(pred, Y_te)
        fold_medians.append(float(np.nanmedian(r_vec)))
        if return_details:
            chosen_alphas.append(float(best_a))
            split_r.append(r_vec)
            if subj_slices is not None and subjects is not None:
                for s in subjects:
                    subj_fold_meds[s].append(float(np.nanmedian(r_vec[subj_slices[s]])))
    score = float(np.mean(fold_medians))
    if not return_details:
        return score
    out = {
        "score": score,
        "chosen_alphas": np.array(chosen_alphas, dtype=np.float64),
        "mean_neuroid_r": np.mean(np.stack(split_r, axis=0), axis=0),
    }
    if subj_slices is not None and subjects is not None:
        out["per_subj_medians"] = np.array(
            [float(np.mean(subj_fold_meds[s])) for s in subjects], dtype=np.float64
        )
    return out


def build_fold_qm_pack(
    X_list: list[np.ndarray],
    tr: np.ndarray,
    te: np.ndarray,
    alphas: np.ndarray = UPSTREAM_ALPHAS,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact GCV quadratic forms Q_flat [C*A, n^2] and prediction matrices M_all [C, A, n_te, n] for 1 fold."""
    n_cells = len(X_list)
    n_alphas = len(alphas)
    n_tr = len(tr)
    n_te = len(te)
    ones = np.ones(n_tr, dtype=np.float64)
    I_n = np.eye(n_tr, dtype=np.float64)

    Q_flat = np.empty((n_cells * n_alphas, n_tr * n_tr), dtype=np.float64)
    M_all = np.empty((n_cells, n_alphas, n_te, n_tr), dtype=np.float64)

    for ci, X in enumerate(X_list):
        xm = X[tr].mean(axis=0)
        Xc = X[tr] - xm
        Xc_te = X[te] - xm
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        S2 = S ** 2
        U2 = U ** 2
        sum_U2 = U2.sum(axis=1)
        U_1 = U.T @ ones
        U_U_1 = U @ U_1
        XcVt = Xc_te @ Vt.T

        for k, a in enumerate(alphas):
            a = float(a)
            D = 1.0 / (S2 + a)
            diag_Ginv = U2 @ D + (1.0 - sum_U2) / a
            Ginv_1 = U @ (D * U_1) + (ones - U_U_1) / a
            d = diag_Ginv - Ginv_1 / n_tr
            R_a = (U * (D - 1.0 / a)[None, :]) @ U.T + (1.0 / a) * I_n
            A_a = R_a / d[:, None]
            Q_a = A_a.T @ A_a
            Q_flat[ci * n_alphas + k] = Q_a.ravel()
            M_all[ci, k] = (XcVt * (S * D)[None, :]) @ U.T

    return Q_flat, M_all


_WORKER_STATE: dict = {}


def _init_cell_worker(state: dict) -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _WORKER_STATE.clear()
    _WORKER_STATE.update(state)


def _eval_real_cell_worker(task: tuple[int, str, int, str]) -> dict:
    mi, m, li, feat_path = task
    st = _WORKER_STATE
    Y_all = st["Y_all"]
    subjects = st["subjects"]
    subj_slices = st["subj_slices"]
    splits = st["splits"]

    arr = np.load(feat_path, mmap_mode="r")
    X = np.asarray(arr[li], dtype=np.float64)
    cache = build_ridge_gcv_cv_cache(X, splits)

    pooled_det = score_ridge_gcv_from_cache(
        cache, Y_all, subj_slices=subj_slices, subjects=subjects, return_details=True
    )

    n_subj = len(subjects)
    per_subj_score = np.empty(n_subj, dtype=np.float64)
    per_subj_alpha = np.empty((n_subj, len(splits)), dtype=np.float64)
    per_subj_neuroid_r = {}
    for si, s in enumerate(subjects):
        Ys = Y_all[:, subj_slices[s]]
        det = score_ridge_gcv_from_cache(cache, Ys, return_details=True)
        per_subj_score[si] = det["score"]
        per_subj_alpha[si] = det["chosen_alphas"]
        per_subj_neuroid_r[si] = det["mean_neuroid_r"]

    return {
        "mi": mi,
        "li": li,
        "pooled_raw": pooled_det["score"],
        "pooled_alphas": pooled_det["chosen_alphas"],
        "pooled_subj_medians": pooled_det["per_subj_medians"],
        "pooled_neuroid_r": pooled_det["mean_neuroid_r"],
        "per_subj_score": per_subj_score,
        "per_subj_alpha": per_subj_alpha,
        "per_subj_neuroid_r": per_subj_neuroid_r,
    }


def _eval_null_group_worker(group_tasks: list[tuple[int, str, int, str]]) -> dict:
    """Evaluate all block + uniform permutations for a group of cells using exact Gram GCV selection."""
    st = _WORKER_STATE
    Y_all = st["Y_all"]
    subjects = st["subjects"]
    subj_slices = st["subj_slices"]
    splits = st["splits"]
    all_perms = st["block_perms"] + st["uniform_perms"]
    n_block = len(st["block_perms"])
    n_total_perms = len(all_perms)
    n_cells = len(group_tasks)
    n_subj = len(subjects)
    n_alphas = len(UPSTREAM_ALPHAS)
    n_splits = len(splits)

    X_list = []
    for _, _, li, feat_path in group_tasks:
        arr = np.load(feat_path, mmap_mode="r")
        X_list.append(np.asarray(arr[li], dtype=np.float64))

    scores = np.zeros((n_total_perms, n_subj, n_cells), dtype=np.float64)
    for tr, te in splits:
        n_tr = len(tr)
        Q_flat, M_all = build_fold_qm_pack(X_list, tr, te, UPSTREAM_ALPHAS)
        for si, s in enumerate(subjects):
            Ys = Y_all[:, subj_slices[s]]
            Vs = Ys.shape[1]
            Yc_list = []
            ym_list = []
            Yte_list = []
            K_flat = np.empty((n_tr * n_tr, n_total_perms), dtype=np.float64)
            for b, p in enumerate(all_perms):
                Yp = Ys[p]
                Y_tr = Yp[tr]
                ym = Y_tr.mean(axis=0)
                Yc = Y_tr - ym
                Yc_list.append(Yc)
                ym_list.append(ym)
                Yte_list.append(Yp[te])
                K_flat[:, b] = (Yc @ Yc.T).ravel()

            # Exact LOOE MSE sum across all (cell, alpha, perm) in one DGEMM (1/(n_tr*Vs) cancels across alphas)
            sse_mat = (Q_flat @ K_flat).reshape(n_cells, n_alphas, n_total_perms)
            best_a = np.argmin(sse_mat, axis=1)  # [n_cells, n_total_perms]

            for ci in range(n_cells):
                for b in range(n_total_perms):
                    pred = M_all[ci, best_a[ci, b]] @ Yc_list[b] + ym_list[b]
                    scores[b, si, ci] += float(np.nanmedian(pearsonr_1e8(pred, Yte_list[b])))

    scores /= n_splits
    return {
        "cells": [(mi, li) for mi, _, li, _ in group_tasks],
        "block_null": scores[:n_block],
        "unif_null": scores[n_block:],
    }


def verify_ridge_cv_equivalence(
    feats: dict[str, np.ndarray],
    Y_all: np.ndarray,
    subj_slices: dict[str, slice],
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict:
    """Verify sklearn RidgeCV == SVD RidgeGCV formula and cached RidgeGCV to < 1e-10 on real slices."""
    checks = []
    test_cases = [
        ("gpt2", 11, "pooled", slice(None)),
        ("gpt2", 11, sorted(subj_slices)[0], subj_slices[sorted(subj_slices)[0]]),
        ("word-count", 0, sorted(subj_slices)[0], subj_slices[sorted(subj_slices)[0]]),
        ("distilgpt2", 5, sorted(subj_slices)[-1], subj_slices[sorted(subj_slices)[-1]]),
    ]
    max_pred_diff = 0.0
    max_score_diff = 0.0
    alpha_mismatches = 0
    for m, li, label, sl in test_cases:
        X = feats[m][li].astype(np.float64)
        Y = Y_all[:, sl]
        cache = build_ridge_gcv_cv_cache(X, splits)
        cached_score = score_ridge_gcv_from_cache(cache, Y)

        sk_fold_meds = []
        svd_fold_meds = []
        for tr, te in splits:
            reg = RidgeCV(alphas=UPSTREAM_ALPHAS, fit_intercept=True, scoring=None)
            reg.fit(X[tr], Y[tr])
            pred_sk = reg.predict(X[te])
            pred_svd, a_svd = ridge_gcv_svd_fit_predict(X[tr], Y[tr], X[te], UPSTREAM_ALPHAS)
            pdiff = float(np.max(np.abs(pred_sk - pred_svd)))
            max_pred_diff = max(max_pred_diff, pdiff)
            if not np.isclose(float(reg.alpha_), a_svd, rtol=1e-12, atol=1e-12):
                alpha_mismatches += 1
            sk_fold_meds.append(float(np.nanmedian(pearsonr_1e8(pred_sk, Y[te]))))
            svd_fold_meds.append(float(np.nanmedian(pearsonr_1e8(pred_svd, Y[te]))))
        s_sk = float(np.mean(sk_fold_meds))
        s_svd = float(np.mean(svd_fold_meds))
        sdiff = max(abs(s_sk - s_svd), abs(s_sk - cached_score))
        max_score_diff = max(max_score_diff, sdiff)
        checks.append({
            "model": m,
            "layer": li,
            "target": label,
            "sk_score": s_sk,
            "svd_score": s_svd,
            "cached_score": cached_score,
            "max_diff": sdiff,
        })
    if max_pred_diff >= 1e-10 or max_score_diff >= 1e-10 or alpha_mismatches > 0:
        raise AssertionError(
            f"RidgeCV equivalence failed: max_pred_diff={max_pred_diff}, "
            f"max_score_diff={max_score_diff}, alpha_mismatches={alpha_mismatches}"
        )
    return {
        "max_pred_diff": max_pred_diff,
        "max_score_diff": max_score_diff,
        "alpha_mismatches": alpha_mismatches,
        "checks": checks,
    }


def make_block_perm(stories: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Exact story-size-preserving block permutation (size-matched on 243, whole-story on 384)."""
    uniq_stories = sorted(set(str(s) for s in stories))
    story_idx = {st: np.where(stories == st)[0] for st in uniq_stories}
    by_size: dict[int, list[str]] = {}
    for st in uniq_stories:
        by_size.setdefault(len(story_idx[st]), []).append(st)
    perm = np.empty(len(stories), dtype=np.int64)
    for sz, bucket in by_size.items():
        if len(bucket) == 1:
            idx = story_idx[bucket[0]]
            perm[idx] = idx
        else:
            order = rng.permutation(len(bucket))
            for dst_pos, src_pos in enumerate(order):
                dst_idx = story_idx[bucket[dst_pos]]
                src_idx = story_idx[bucket[src_pos]]
                perm[dst_idx] = src_idx
    return perm


def load_upstream_brain(ds_full: xr.Dataset, exp_name: str) -> dict:
    """Load data via exact upstream data.sel(experiment=exp).dropna('neuroid') and verify against encode.py."""
    ds_exp = ds_full.sel(presentation=(ds_full["experiment"] == exp_name)).dropna("neuroid")
    Y_all = ds_exp["data"].values.astype(np.float64)
    stories = np.array([str(s) for s in ds_exp["story"].values])
    subj_vec = np.array([str(s) for s in ds_exp["subject"].values])

    # Verify exact identity with encode.load_experiment (>=50 finite voxels filter)
    _, enc_stories, enc_brain = encode.load_experiment(str(ASSY_PATH), exp_name)
    if not np.array_equal(stories, np.array([str(s) for s in enc_stories])):
        raise AssertionError(f"Story vector mismatch for {exp_name}")

    subjects = sorted(set(str(s) for s in subj_vec))
    if subjects != sorted(enc_brain):
        raise AssertionError(f"Subject mismatch: upstream={subjects} vs encode={sorted(enc_brain)}")

    subj_slices = {}
    cursor = 0
    for s in subjects:
        mask = subj_vec == s
        cnt = int(mask.sum())
        # Verify contiguous subject blocks in neuroid dimension
        expected_idx = np.arange(cursor, cursor + cnt)
        if not np.array_equal(np.where(mask)[0], expected_idx):
            raise AssertionError(f"Non-contiguous subject neuroids for {s}")
        if not np.allclose(Y_all[:, expected_idx], enc_brain[s], atol=0.0, rtol=0.0):
            raise AssertionError(f"Voxel data mismatch for subject {s}")
        subj_slices[s] = slice(cursor, cursor + cnt)
        cursor += cnt

    return {
        "ds_exp": ds_exp,
        "Y_all": Y_all,
        "stories": stories,
        "subjects": subjects,
        "subj_vec": subj_vec,
        "subj_slices": subj_slices,
    }


def apply_ceiling(raw_score: float, ceiling_val: float) -> dict:
    """Apply Brain-Score ceiling normalization clipped to [0, 1], preserving out-of-range raw value."""
    unclipped = float(raw_score / ceiling_val)
    clipped = float(np.clip(unclipped, 0.0, 1.0))
    return {
        "raw": float(raw_score),
        "ceiled": clipped,
        "unclipped_ceiled": unclipped,
        "original_out_of_range_score": unclipped if (unclipped < 0.0 or unclipped > 1.0) else None,
    }


def run_experiment(
    ds_full: xr.Dataset,
    exp_name: str,
    n_null_perms: int = 20,
    force_features: bool = False,
    workers: int = 6,
) -> dict:
    """Run full Phase 3 upstream reproduction and exports for one Pereira experiment."""
    print(f"\n==================== {exp_name} ====================", flush=True)
    brain = load_upstream_brain(ds_full, exp_name)
    Y_all = brain["Y_all"]
    stories = brain["stories"]
    subjects = brain["subjects"]
    subj_slices = brain["subj_slices"]
    ds_exp = brain["ds_exp"]

    ceiling_ds = xr.open_dataset(CEILING_PATHS[exp_name])
    ceiling_val = float(ceiling_ds["data"].values)
    print(f"[{exp_name}] N={Y_all.shape[0]}, V_total={Y_all.shape[1]}, subjects={subjects}, ceiling={ceiling_val:.6f}", flush=True)

    feats, feat_meta = ensure_passage_features(ds_full, exp_name, force=force_features)

    gkf = GroupKFold(n_splits=UPSTREAM_N_SPLITS, shuffle=True, random_state=UPSTREAM_RANDOM_STATE)
    splits = list(gkf.split(np.zeros((len(stories), 1)), groups=stories))

    eq_check = verify_ridge_cv_equivalence(feats, Y_all, subj_slices, splits)
    print(
        f"[{exp_name}] RidgeCV vs SVD check passed: max_pred_diff={eq_check['max_pred_diff']:.3e}, "
        f"max_score_diff={eq_check['max_score_diff']:.3e}",
        flush=True,
    )

    max_L = max(feats[m].shape[0] for m in ALL_MODELS)
    n_subj = len(subjects)
    n_models = len(ALL_MODELS)

    # Storage across all models and layers
    pooled_raw_scores = np.full((n_models, max_L), np.nan)
    pooled_ceiled_scores = np.full((n_models, max_L), np.nan)
    pooled_subj_medians = np.full((n_subj, n_models, max_L), np.nan)
    pooled_eq_mean = np.full((n_models, max_L), np.nan)
    pooled_eq_median = np.full((n_models, max_L), np.nan)
    pooled_alphas = np.full((n_models, max_L, UPSTREAM_N_SPLITS), np.nan)
    pooled_neuroid_r = {}  # (model_idx, layer_idx) -> [V_total]

    per_subj_scores = np.full((n_subj, n_models, max_L), np.nan)
    per_subj_alphas = np.full((n_subj, n_models, max_L, UPSTREAM_N_SPLITS), np.nan)
    per_subj_neuroid_r = {}  # (subj_idx, model_idx, layer_idx) -> [V_s]

    t0 = time.time()
    perms = [make_block_perm(stories, np.random.default_rng(b)) for b in range(n_null_perms)]
    unif_perms = [np.random.default_rng(10000 + b).permutation(len(stories)) for b in range(n_null_perms)]
    null_scores = np.full((n_null_perms, n_subj, n_models, max_L), np.nan)
    unif_null_scores = np.full((n_null_perms, n_subj, n_models, max_L), np.nan)

    exp_feat_dir = FEAT_ROOT / exp_name
    tasks = [
        (mi, m, li, str(exp_feat_dir / f"{m}.npy"))
        for mi, m in enumerate(ALL_MODELS)
        for li in range(feats[m].shape[0])
    ]
    worker_state = {
        "Y_all": Y_all,
        "subjects": subjects,
        "subj_slices": subj_slices,
        "splits": splits,
        "block_perms": perms,
        "uniform_perms": unif_perms,
    }
    print(
        f"[{exp_name}] running {len(tasks)} real cells (pooled_alpha + per_subj_alpha) on {workers} workers...",
        flush=True,
    )
    done_cnt = 0
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init_cell_worker, initargs=(worker_state,)
    ) as ex:
        futs = [ex.submit(_eval_real_cell_worker, t) for t in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            mi, li = res["mi"], res["li"]
            c_info = apply_ceiling(res["pooled_raw"], ceiling_val)
            pooled_raw_scores[mi, li] = c_info["raw"]
            pooled_ceiled_scores[mi, li] = c_info["ceiled"]
            pooled_alphas[mi, li] = res["pooled_alphas"]
            pooled_subj_medians[:, mi, li] = res["pooled_subj_medians"]
            pooled_eq_mean[mi, li] = float(np.mean(res["pooled_subj_medians"]))
            pooled_eq_median[mi, li] = float(np.median(res["pooled_subj_medians"]))
            pooled_neuroid_r[(mi, li)] = res["pooled_neuroid_r"]

            per_subj_scores[:, mi, li] = res["per_subj_score"]
            per_subj_alphas[:, mi, li] = res["per_subj_alpha"]
            for si in range(n_subj):
                per_subj_neuroid_r[(si, mi, li)] = res["per_subj_neuroid_r"][si]
            done_cnt += 1
            if done_cnt % 50 == 0 or done_cnt == len(tasks):
                print(
                    f"[{exp_name}] real cells {done_cnt}/{len(tasks)} "
                    f"(elapsed {time.time() - t0:.1f}s)",
                    flush=True,
                )

        # Stage 2: Fast Gram-cached permutation sweeps across cell groups (24 cells/group)
        cell_groups = [tasks[i : i + 24] for i in range(0, len(tasks), 24)]
        print(
            f"[{exp_name}] running B={n_null_perms} block + B={n_null_perms} uniform nulls "
            f"across {len(cell_groups)} groups on {workers} workers...",
            flush=True,
        )
        t_null = time.time()
        gfuts = [ex.submit(_eval_null_group_worker, grp) for grp in cell_groups]
        g_done = 0
        for fut in as_completed(gfuts):
            gres = fut.result()
            for ci, (mi, li) in enumerate(gres["cells"]):
                null_scores[:, :, mi, li] = gres["block_null"][:, :, ci]
                unif_null_scores[:, :, mi, li] = gres["unif_null"][:, :, ci]
            g_done += 1
            print(
                f"[{exp_name}] null group {g_done}/{len(cell_groups)} done "
                f"(null elapsed {time.time() - t_null:.1f}s)",
                flush=True,
            )

    # Exact sklearn spot-check on pooled_alpha + per_subject_alpha for gpt2 L11
    mi_chk = ALL_MODELS.index("gpt2")
    li_chk = 11
    X_chk = feats["gpt2"][li_chk].astype(np.float64)
    sk_pool_meds = []
    for tr, te in splits:
        reg = RidgeCV(alphas=UPSTREAM_ALPHAS, fit_intercept=True, scoring=None)
        reg.fit(X_chk[tr], Y_all[tr])
        sk_pool_meds.append(float(np.nanmedian(pearsonr_1e8(reg.predict(X_chk[te]), Y_all[te]))))
    pooled_spot_diff = abs(float(np.mean(sk_pool_meds)) - float(pooled_raw_scores[mi_chk, li_chk]))
    if pooled_spot_diff >= 1e-10:
        raise AssertionError(f"Pooled RidgeCV cache mismatch: {pooled_spot_diff}")
    print(f"[{exp_name}] pooled & per-subject spot-check diff={pooled_spot_diff:.3e}", flush=True)

    # LOO rankings on per_subject_alpha
    loo_all10 = ranking.loo_rankings(per_subj_scores)
    null_tau_all10 = ranking.tau_null(loo_all10["person_score"], loo_all10["group_score"], n_perm=10000, seed=0)
    pair_all10 = ranking.pair_agreement(loo_all10["person_score"], loo_all10["group_score"], ALL_MODELS)

    trained_idx = [ALL_MODELS.index(m) for m in TRAINED_MODELS]
    loo_trained7 = ranking.loo_rankings(per_subj_scores[:, trained_idx, :])
    null_tau_trained7 = ranking.tau_null(loo_trained7["person_score"], loo_trained7["group_score"], n_perm=10000, seed=0)
    pair_trained7 = ranking.pair_agreement(loo_trained7["person_score"], loo_trained7["group_score"], TRAINED_MODELS)

    # Pooled group-best layers (selected by pooled raw score across all layers of each model)
    pooled_best_layer = {}
    for mi, m in enumerate(ALL_MODELS):
        vals = pooled_raw_scores[mi, : feats[m].shape[0]]
        pooled_best_layer[m] = int(np.argmax(vals))

    # Committed GPT layers summary (4 GPT models)
    committed_models = list(COMMITTED_GPT_LAYERS.keys())
    committed_scores_per_subj = np.zeros((n_subj, len(committed_models), 1))
    committed_summary = {}
    for ci, m in enumerate(committed_models):
        mi = ALL_MODELS.index(m)
        li = COMMITTED_GPT_LAYERS[m]["layer_idx"]
        c_info = apply_ceiling(float(pooled_raw_scores[mi, li]), ceiling_val)
        committed_scores_per_subj[:, ci, 0] = per_subj_scores[:, mi, li]
        committed_summary[m] = {
            "layer_name": COMMITTED_GPT_LAYERS[m]["layer_name"],
            "layer_idx": li,
            "pooled_alpha": {
                **c_info,
                "equal_person_mean": float(pooled_eq_mean[mi, li]),
                "equal_person_median": float(pooled_eq_median[mi, li]),
                "per_subject_median": {s: float(pooled_subj_medians[si, mi, li]) for si, s in enumerate(subjects)},
            },
            "per_subject_alpha": {
                "equal_person_mean": float(np.mean(per_subj_scores[:, mi, li])),
                "equal_person_median": float(np.median(per_subj_scores[:, mi, li])),
                "per_subject": {s: float(per_subj_scores[si, mi, li]) for si, s in enumerate(subjects)},
            },
        }
    loo_committed4 = ranking.loo_rankings(committed_scores_per_subj)

    # Spot-check null seed 0 committed GPT2 layer against literal sklearn RidgeCV
    print(f"[{exp_name}] verifying null seed 0 vs literal sklearn RidgeCV...", flush=True)
    p0 = perms[0]
    mi_g = ALL_MODELS.index("gpt2")
    li_g = 11
    Xg = feats["gpt2"][li_g].astype(np.float64)
    Ys0_perm = Y_all[p0][:, subj_slices[subjects[0]]]
    sk_meds = []
    for tr, te in splits:
        reg = RidgeCV(alphas=UPSTREAM_ALPHAS, fit_intercept=True, scoring=None)
        reg.fit(Xg[tr], Ys0_perm[tr])
        sk_meds.append(float(np.nanmedian(pearsonr_1e8(reg.predict(Xg[te]), Ys0_perm[te]))))
    null_spot_diff = abs(float(np.mean(sk_meds)) - float(null_scores[0, 0, mi_g, li_g]))
    if null_spot_diff >= 1e-10:
        raise AssertionError(f"Null cache mismatch: {null_spot_diff}")

    def _summarize_null(arr: np.ndarray, p_type: str) -> dict:
        valid_vals = arr[np.isfinite(arr)]
        c_means = np.nanmean(arr, axis=(0, 1))
        valid_cm = c_means[np.isfinite(c_means)]
        comm = {}
        for m in committed_models:
            mi_c = ALL_MODELS.index(m)
            li_c = COMMITTED_GPT_LAYERS[m]["layer_idx"]
            vals = arr[:, :, mi_c, li_c].ravel()
            comm[m] = {
                "layer_idx": li_c,
                "mean": float(np.mean(vals)),
                "mc_se": float(np.std(vals, ddof=1) / np.sqrt(len(vals))),
                "sd": float(np.std(vals, ddof=1)),
                "max_abs": float(np.max(np.abs(vals))),
                "frac_abs_gt_0_05": float(np.mean(np.abs(vals) > 0.05)),
            }
        t_all, t_tr, s_all = [], [], []
        for b in range(n_null_perms):
            r_all = ranking.loo_rankings(arr[b])
            t_all.append(float(np.median(r_all["tau"])))
            s_all.append(float(np.mean(r_all["person_score"])))
            r_tr = ranking.loo_rankings(arr[b][:, trained_idx, :])
            t_tr.append(float(np.median(r_tr["tau"])))
        return {
            "n_perms": n_null_perms,
            "perm_type": p_type,
            "global_all_cells": {
                "n_cells_per_seed": int(np.isfinite(arr[0]).sum()),
                "mean": float(np.mean(valid_vals)),
                "mc_se": float(np.std(valid_vals, ddof=1) / np.sqrt(len(valid_vals))),
                "sd": float(np.std(valid_vals, ddof=1)),
                "max_abs": float(np.max(np.abs(valid_vals))),
                "max_cell_mean_over_B": float(np.max(valid_cm)),
                "min_cell_mean_over_B": float(np.min(valid_cm)),
                "frac_abs_gt_0_05": float(np.mean(np.abs(valid_vals) > 0.05)),
            },
            "committed_gpt_layers": comm,
            "loo_all10": {
                "median_tau_mean": float(np.mean(t_all)),
                "median_tau_sd": float(np.std(t_all, ddof=1)),
                "loo_person_score_mean": float(np.mean(s_all)),
            },
            "loo_trained7": {
                "median_tau_mean": float(np.mean(t_tr)),
                "median_tau_sd": float(np.std(t_tr, ddof=1)),
            },
        }

    block_perm_summary = _summarize_null(
        null_scores, "size_matched_story_block" if exp_name == "243sentences" else "whole_story_block"
    )
    block_perm_summary["null_spot_check_diff"] = float(null_spot_diff)
    uniform_perm_summary = _summarize_null(unif_null_scores, "uniform_row_perm")

    # Export per-neuroid CSV.GZ
    EXPORT_ROOT.mkdir(parents=True, exist_ok=True)
    short_exp = "243" if exp_name == "243sentences" else "384"
    neuroid_export_path = EXPORT_ROOT / f"pereira_{short_exp}_per_neuroid.csv.gz"
    _export_per_neuroid_csv(
        neuroid_export_path,
        ds_exp=ds_exp,
        subjects=subjects,
        subj_slices=subj_slices,
        pooled_best_layer=pooled_best_layer,
        pooled_neuroid_r=pooled_neuroid_r,
        loo_all10_layers=loo_all10["layer"],
        per_subj_neuroid_r=per_subj_neuroid_r,
    )

    # Build per-subject CSV rows and full JSON summary
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / f"upstream_per_subject_{short_exp}.csv"
    _export_per_subject_csv(
        csv_path,
        subjects=subjects,
        pooled_best_layer=pooled_best_layer,
        pooled_subj_medians=pooled_subj_medians,
        per_subj_scores=per_subj_scores,
        loo_all10=loo_all10,
        loo_trained7=loo_trained7,
    )

    # Build per-model summary across layers
    model_summaries = {}
    for mi, m in enumerate(ALL_MODELS):
        best_l = pooled_best_layer[m]
        c_best = apply_ceiling(float(pooled_raw_scores[mi, best_l]), ceiling_val)
        n_l = feats[m].shape[0]
        model_summaries[m] = {
            "n_layers": n_l,
            "layer_names": feat_meta["models"][m]["layer_names"],
            "pooled_best_layer_idx": best_l,
            "pooled_best_layer_name": feat_meta["models"][m]["layer_names"][best_l],
            "pooled_alpha_at_pooled_best": {
                **c_best,
                "equal_person_mean": float(pooled_eq_mean[mi, best_l]),
                "equal_person_median": float(pooled_eq_median[mi, best_l]),
                "per_subject_median": {s: float(pooled_subj_medians[si, mi, best_l]) for si, s in enumerate(subjects)},
                "split_alphas": [float(x) for x in pooled_alphas[mi, best_l]],
            },
            "per_subject_alpha_at_pooled_best": {
                "equal_person_mean": float(np.mean(per_subj_scores[:, mi, best_l])),
                "equal_person_median": float(np.median(per_subj_scores[:, mi, best_l])),
                "per_subject": {s: float(per_subj_scores[si, mi, best_l]) for si, s in enumerate(subjects)},
            },
            "all_layers_pooled_raw": [float(x) for x in pooled_raw_scores[mi, :n_l]],
            "all_layers_pooled_ceiled": [float(x) for x in pooled_ceiled_scores[mi, :n_l]],
            "all_layers_pooled_eq_person_mean": [float(x) for x in pooled_eq_mean[mi, :n_l]],
            "all_layers_per_subj_eq_person_mean": [float(np.mean(per_subj_scores[:, mi, l])) for l in range(n_l)],
        }

    def _loo_to_dict(res, null_taus, pairs, model_list):
        return {
            "models": model_list,
            "tau": [float(x) for x in res["tau"]],
            "median_tau": float(np.median(res["tau"])),
            "mean_tau": float(np.mean(res["tau"])),
            "null_median_tau_mean": float(np.mean(null_taus)),
            "null_median_tau_p95": float(np.percentile(null_taus, 95)),
            "null_median_tau_p99": float(np.percentile(null_taus, 99)),
            "person_score": [[float(v) for v in row] for row in res["person_score"]],
            "group_score": [[float(v) for v in row] for row in res["group_score"]],
            "person_rank": [[float(v) for v in row] for row in res["person_rank"]],
            "group_rank": [[float(v) for v in row] for row in res["group_rank"]],
            "layer": [[int(v) for v in row] for row in res["layer"]],
            "equal_person_mean_by_model": {
                model_list[i]: float(np.mean(res["person_score"][:, i])) for i in range(len(model_list))
            },
            "equal_person_median_by_model": {
                model_list[i]: float(np.median(res["person_score"][:, i])) for i in range(len(model_list))
            },
            "pair_agreement": pairs,
        }

    out_json = {
        "experiment": exp_name,
        "upstream_spec": {
            "cv": f"GroupKFold(n_splits={UPSTREAM_N_SPLITS}, shuffle=True, random_state={UPSTREAM_RANDOM_STATE}) on story",
            "regression": "RidgeCV(alphas=np.logspace(-3, 3, 7), fit_intercept=True, scoring=None), unstandardized X",
            "correlation": f"batched Pearson r with +{PEARSON_EPS} norm epsilon",
            "data_filter": "ds.sel(experiment=exp).dropna('neuroid')",
            "ceiling_file": str(CEILING_PATHS[exp_name]),
            "ceiling_value": ceiling_val,
        },
        "n_sentences": int(Y_all.shape[0]),
        "n_total_neuroids": int(Y_all.shape[1]),
        "subjects": subjects,
        "subject_neuroid_counts": {s: int(subj_slices[s].stop - subj_slices[s].start) for s in subjects},
        "ridgecv_svd_equivalence": eq_check,
        "committed_gpt_layers": committed_summary,
        "models": model_summaries,
        "per_subject_alpha_loo_all10": _loo_to_dict(loo_all10, null_tau_all10, pair_all10, ALL_MODELS),
        "per_subject_alpha_loo_trained7": _loo_to_dict(loo_trained7, null_tau_trained7, pair_trained7, TRAINED_MODELS),
        "per_subject_alpha_committed4_tau": {
            "models": committed_models,
            "tau": [float(x) for x in loo_committed4["tau"]],
            "median_tau": float(np.median(loo_committed4["tau"])),
        },
        "block_permutation_null": block_perm_summary,
        "uniform_permutation_null": uniform_perm_summary,
        "exports": {
            "per_neuroid_csv_gz": str(neuroid_export_path),
            "per_subject_csv": str(csv_path),
        },
    }

    json_path = RESULTS_DIR / f"upstream_per_subject_{short_exp}.json"
    json_path.write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"[{exp_name}] wrote {json_path}, {csv_path}, {neuroid_export_path}", flush=True)
    return out_json


def _export_per_neuroid_csv(
    out_path: Path,
    ds_exp: xr.Dataset,
    subjects: list[str],
    subj_slices: dict[str, slice],
    pooled_best_layer: dict[str, int],
    pooled_neuroid_r: dict[tuple[int, int], np.ndarray],
    loo_all10_layers: np.ndarray,
    per_subj_neuroid_r: dict[tuple[int, int, int], np.ndarray],
) -> None:
    """Export per-neuroid 10-fold mean r for pooled_alpha and per_subject_alpha to .csv.gz."""
    n_v = ds_exp.sizes["neuroid"]
    subj_to_si = {s: i for i, s in enumerate(subjects)}

    neuroid_id = [str(x) for x in ds_exp["neuroid_id"].values]
    subj_arr = [str(x) for x in ds_exp["subject"].values]
    roi_arr = [str(x) for x in ds_exp["roi"].values]
    voxel_num = ds_exp["voxel_num"].values.tolist()
    c1 = ds_exp["col_to_coord_1"].values.tolist()
    c2 = ds_exp["col_to_coord_2"].values.tolist()
    c3 = ds_exp["col_to_coord_3"].values.tolist()

    header = [
        "neuroid_id",
        "subject",
        "roi",
        "voxel_num",
        "coord_1",
        "coord_2",
        "coord_3",
    ]
    cols = []
    # For each model: pooled_alpha at pooled-best layer, per_subject_alpha at subject LOO layer (plus LOO layer index)
    for mi, m in enumerate(ALL_MODELS):
        best_l = pooled_best_layer[m]
        header.append(f"{m}__pooled_alpha_best_L{best_l}__r")
        cols.append(pooled_neuroid_r[(mi, best_l)])

        header.append(f"{m}__per_subj_alpha_loo__layer")
        loo_l_per_v = np.empty(n_v, dtype=np.int64)
        per_s_r_vec = np.empty(n_v, dtype=np.float64)
        for s in subjects:
            si = subj_to_si[s]
            sl = subj_slices[s]
            li = int(loo_all10_layers[si, mi])
            loo_l_per_v[sl] = li
            per_s_r_vec[sl] = per_subj_neuroid_r[(si, mi, li)]
        cols.append(loo_l_per_v)
        header.append(f"{m}__per_subj_alpha_loo__r")
        cols.append(per_s_r_vec)

        if m in COMMITTED_GPT_LAYERS:
            cl = COMMITTED_GPT_LAYERS[m]["layer_idx"]
            header.append(f"{m}__pooled_alpha_committed_L{cl}__r")
            cols.append(pooled_neuroid_r[(mi, cl)])
            header.append(f"{m}__per_subj_alpha_committed_L{cl}__r")
            c_r_vec = np.empty(n_v, dtype=np.float64)
            for s in subjects:
                si = subj_to_si[s]
                c_r_vec[subj_slices[s]] = per_subj_neuroid_r[(si, mi, cl)]
            cols.append(c_r_vec)

    with gzip.open(out_path, "wt", newline="", encoding="utf-8") as gz:
        w = csv.writer(gz)
        w.writerow(header)
        for v in range(n_v):
            row = [neuroid_id[v], subj_arr[v], roi_arr[v], voxel_num[v], c1[v], c2[v], c3[v]]
            for col in cols:
                val = col[v]
                row.append(int(val) if isinstance(val, (np.integer, int)) else f"{float(val):.6f}")
            w.writerow(row)


def _export_per_subject_csv(
    out_path: Path,
    subjects: list[str],
    pooled_best_layer: dict[str, int],
    pooled_subj_medians: np.ndarray,
    per_subj_scores: np.ndarray,
    loo_all10: dict,
    loo_trained7: dict,
) -> None:
    """Export tidy per-subject comparison table across modes, layer rules, and models."""
    header = [
        "subject",
        "model",
        "is_trained",
        "committed_layer_idx",
        "pooled_best_layer_idx",
        "loo_all10_layer_idx",
        "loo_trained7_layer_idx",
        "pooled_alpha_at_pooled_best",
        "per_subj_alpha_at_pooled_best",
        "per_subj_alpha_at_loo_all10",
        "per_subj_alpha_at_loo_trained7",
        "pooled_alpha_at_committed",
        "per_subj_alpha_at_committed",
        "loo_all10_person_rank",
        "loo_all10_group_rank",
        "loo_all10_tau",
        "loo_trained7_person_rank",
        "loo_trained7_group_rank",
        "loo_trained7_tau",
    ]
    trained_map = {m: i for i, m in enumerate(TRAINED_MODELS)}
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for si, s in enumerate(subjects):
            for mi, m in enumerate(ALL_MODELS):
                is_tr = m in trained_map
                best_l = pooled_best_layer[m]
                loo10_l = int(loo_all10["layer"][si, mi])
                c_idx = COMMITTED_GPT_LAYERS[m]["layer_idx"] if m in COMMITTED_GPT_LAYERS else ""
                p_comm = f"{pooled_subj_medians[si, mi, c_idx]:.6f}" if c_idx != "" else ""
                s_comm = f"{per_subj_scores[si, mi, c_idx]:.6f}" if c_idx != "" else ""

                if is_tr:
                    ti = trained_map[m]
                    loo7_l = int(loo_trained7["layer"][si, ti])
                    loo7_score = f"{loo_trained7['person_score'][si, ti]:.6f}"
                    loo7_pr = f"{loo_trained7['person_rank'][si, ti]:.2f}"
                    loo7_gr = f"{loo_trained7['group_rank'][si, ti]:.2f}"
                    loo7_tau = f"{loo_trained7['tau'][si]:.6f}"
                else:
                    loo7_l = ""
                    loo7_score = ""
                    loo7_pr = ""
                    loo7_gr = ""
                    loo7_tau = ""

                w.writerow([
                    s,
                    m,
                    int(is_tr),
                    c_idx,
                    best_l,
                    loo10_l,
                    loo7_l,
                    f"{pooled_subj_medians[si, mi, best_l]:.6f}",
                    f"{per_subj_scores[si, mi, best_l]:.6f}",
                    f"{loo_all10['person_score'][si, mi]:.6f}",
                    loo7_score,
                    p_comm,
                    s_comm,
                    f"{loo_all10['person_rank'][si, mi]:.2f}",
                    f"{loo_all10['group_rank'][si, mi]:.2f}",
                    f"{loo_all10['tau'][si]:.6f}",
                    loo7_pr,
                    loo7_gr,
                    loo7_tau,
                ])


def main():
    parser = argparse.ArgumentParser(description="Phase 3 Upstream Brain-Score Pereira2018 Reproduction")
    parser.add_argument("--experiments", nargs="+", default=["243sentences", "384sentences"])
    parser.add_argument("--n-null-perms", type=int, default=20)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--force-features", action="store_true")
    paths.add_path_args(parser)
    args = parser.parse_args()
    data_dir, _, out_dir, hf_home = paths.apply_path_env(args)
    global DATA_DIR, ASSY_PATH, CEILING_PATHS, HF_HUB_DIR, FEAT_ROOT, EXPORT_ROOT
    DATA_DIR = data_dir
    ASSY_PATH = DATA_DIR / "assy_Pereira2018_language.nc"
    CEILING_PATHS = {
        "243sentences": DATA_DIR / "ceiling_Pereira2018_243sentences-ridge.nc",
        "384sentences": DATA_DIR / "ceiling_Pereira2018_384sentences-ridge.nc",
    }
    HF_HUB_DIR = hf_home / "hub"
    FEAT_ROOT = out_dir / "passage_features"
    EXPORT_ROOT = out_dir / "exports"

    ds_full = xr.open_dataset(ASSY_PATH)
    ensure_all_passage_features(ds_full, args.experiments, force=args.force_features)
    for exp_name in args.experiments:
        run_experiment(ds_full, exp_name, n_null_perms=args.n_null_perms, force_features=False, workers=args.workers)


if __name__ == "__main__":
    main()
