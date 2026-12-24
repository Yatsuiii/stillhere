"""Phase 5 extension: Fedorenko2016.language subject-level ranking, Subject-1 dominance, controls, and reliability.

Follows frozen pereira/audit_v2/phase5/PROTOCOL.md strictly offline on CPU.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold

PHASE5_DIR = Path(__file__).resolve().parent
AUDIT_DIR = PHASE5_DIR.parent
PEREIRA_DIR = AUDIT_DIR.parent
sys.path.insert(0, str(PEREIRA_DIR))
sys.path.insert(0, str(AUDIT_DIR))

import fast_encode  # noqa: E402
import paths  # noqa: E402
import ranking  # noqa: E402
import subject_ranking as sr  # noqa: E402
import upstream_repro  # noqa: E402

TRAINED_MODELS = [
    "gpt2",
    "gpt2-medium",
    "gpt2-large",
    "distilgpt2",
    "roberta-base",
    "roberta-large",
    "bert-base-uncased",
]
CONTROL_MODELS = [
    "gpt2-untrained",
    "static-wte",
    "word-position",
    "structural-timing",
    "char-count",
    "token-count",
    "shuffled-context",
]
ALL_MODELS = TRAINED_MODELS + CONTROL_MODELS
CAUSAL_GPT_MODELS = {"distilgpt2", "gpt2", "gpt2-medium", "gpt2-large", "gpt2-untrained"}
COMMITTED_GPT_LAYERS = {
    "distilgpt2": 5,
    "gpt2": 11,
    "gpt2-medium": 22,
    "gpt2-large": 33,
}
UPSTREAM_N_SPLITS = 10
UPSTREAM_RANDOM_STATE = 1234
EXPECTED_SHA1 = "2966b6d78e972a72068aa6907377483f427e8d9a"
RESULTS_DIR = PHASE5_DIR / "results"


def _sha1_sha256(path: Path) -> tuple[str, str]:
    h1, h2 = hashlib.sha1(), hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h1.update(chunk)
            h2.update(chunk)
    return h1.hexdigest(), h2.hexdigest()


def ensure_features(data: dict, feat_dir: Path, force: bool = False) -> tuple[dict[str, np.ndarray], dict]:
    """Extract or load cached Fedorenko2016 features [L, 416, D] strictly offline on CPU (zero truncation)."""
    feat_dir.mkdir(parents=True, exist_ok=True)
    meta_path = feat_dir / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if (meta_path.exists() and not force) else {"models": {}}

    words = [str(w) for w in data["stimulus"]]
    groups = data["groups"]  # sentence_id strings
    word_nums = np.asarray(data["word_num"], dtype=np.int64)
    uniq_sents = sorted(set(groups.tolist()), key=lambda x: int(x))
    sent_idx = {s: np.where(groups == s)[0] for s in uniq_sents}
    n_total = len(words)

    resolved_root = feat_dir.parent / "_hf_resolved"
    resolved_root.mkdir(parents=True, exist_ok=True)
    upstream_repro.HF_HUB_DIR = paths.resolve_hf_home() / "hub"

    feats: dict[str, np.ndarray] = {}
    pending = []
    for m in ALL_MODELS:
        npy_p = feat_dir / f"{m}.npy"
        if not force and npy_p.exists() and m in meta.get("models", {}):
            arr = np.load(npy_p)
            if arr.shape[1] == n_total and np.isfinite(arr).all():
                feats[m] = arr
                continue
        pending.append(m)

    if not pending:
        return feats, meta

    import torch
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(4)

    for m in pending:
        t0 = time.perf_counter()
        print(f"[Fedorenko2016:features] extracting {m} on CPU...", flush=True)
        if m == "word-position":
            arr = np.stack([word_nums.astype(np.float32), (word_nums / 7.0).astype(np.float32)], axis=1)[None]
            m_meta = {"model": m, "layer_names": ["word_num_and_norm"], "shape": list(arr.shape)}
        elif m == "structural-timing":
            arr = np.stack(
                [
                    word_nums.astype(np.float32),
                    (word_nums / 7.0).astype(np.float32),
                    (word_nums == 0).astype(np.float32),
                    (word_nums == 7).astype(np.float32),
                ],
                axis=1,
            )[None]
            m_meta = {"model": m, "layer_names": ["pos_norm_first_last"], "shape": list(arr.shape)}
        elif m == "char-count":
            arr = np.array([[len(w.strip())] for w in words], dtype=np.float32)[None]
            m_meta = {"model": m, "layer_names": ["char_count"], "shape": list(arr.shape)}
        elif m == "token-count":
            ldir = upstream_repro.resolve_hf_local_dir("gpt2", resolved_root)
            tok = AutoTokenizer.from_pretrained(str(ldir), local_files_only=True)
            arr = np.array([[len(tok(w.strip(), add_special_tokens=False)["input_ids"])] for w in words], dtype=np.float32)[None]
            m_meta = {"model": m, "layer_names": ["gpt2_token_count"], "shape": list(arr.shape)}
        elif m == "static-wte":
            ldir = upstream_repro.resolve_hf_local_dir("gpt2", resolved_root)
            tok = AutoTokenizer.from_pretrained(str(ldir), local_files_only=True)
            mdl = AutoModelForCausalLM.from_pretrained(str(ldir), local_files_only=True)
            mdl.eval()
            wte = mdl.transformer.wte
            vecs = []
            with torch.no_grad():
                for w in words:
                    ids = tok(w.strip(), return_tensors="pt", add_special_tokens=False)["input_ids"]
                    vecs.append(wte(ids).mean(dim=1).squeeze(0).float().cpu().numpy())
            del mdl
            arr = np.stack(vecs, axis=0)[None].astype(np.float32)
            m_meta = {"model": m, "layer_names": ["transformer.wte_mean"], "shape": list(arr.shape)}
        elif m in CAUSAL_GPT_MODELS or m == "shuffled-context":
            hf_name = "gpt2" if m in ("gpt2-untrained", "shuffled-context") else m
            ldir = upstream_repro.resolve_hf_local_dir(hf_name, resolved_root)
            tok = AutoTokenizer.from_pretrained(str(ldir), local_files_only=True)
            if m == "gpt2-untrained":
                torch.manual_seed(0)
                cfg = AutoConfig.from_pretrained(str(ldir), local_files_only=True)
                mdl = AutoModelForCausalLM.from_config(cfg)
            else:
                mdl = AutoModelForCausalLM.from_pretrained(str(ldir), local_files_only=True)
            mdl.eval()
            n_blocks = len(mdl.transformer.h)
            dim = mdl.config.n_embd
            arr = np.empty((n_blocks, n_total, dim), dtype=np.float32)
            hooked = {}

            def _make_hook(k: int):
                def _fn(_m, _inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    hooked[k] = t[0, -1, :].detach().float().cpu().numpy()

                return _fn

            handles = [mdl.transformer.h[k].register_forward_hook(_make_hook(k)) for k in range(n_blocks)]
            max_tok = 0
            rng_shuf = np.random.default_rng(0) if m == "shuffled-context" else None
            try:
                with torch.no_grad():
                    for sid in uniq_sents:
                        idx = sent_idx[sid]
                        s_words = [words[i] for i in idx]
                        if rng_shuf is not None:
                            perm = rng_shuf.permutation(len(s_words))
                            s_words = [s_words[p] for p in perm]
                        for wi, gi in enumerate(idx):
                            ctx = " ".join(s_words[: wi + 1])
                            ids = tok(ctx, return_tensors="pt", add_special_tokens=False)["input_ids"]
                            max_tok = max(max_tok, int(ids.shape[1]))
                            hooked.clear()
                            mdl(input_ids=ids)
                            arr[:, gi, :] = np.stack([hooked[k] for k in range(n_blocks)], axis=0)
            finally:
                for h in handles:
                    h.remove()
            del mdl
            m_meta = {
                "model": m,
                "input_unit": "shuffled_within_sentence_cumulative" if m == "shuffled-context" else "cumulative_within_sentence_pre_ln_f_last_token",
                "max_tokens": max_tok,
                "truncated_presentations": 0,
                "layer_names": [f"transformer.h.{k}" for k in range(n_blocks)],
                "committed_layer_idx": COMMITTED_GPT_LAYERS.get(m),
                "shape": list(arr.shape),
            }
        else:
            ldir = upstream_repro.resolve_hf_local_dir(m, resolved_root)
            tok = AutoTokenizer.from_pretrained(str(ldir), local_files_only=True)
            mdl = AutoModel.from_pretrained(str(ldir), local_files_only=True)
            mdl.eval()
            cls_id = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
            sep_id = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
            n_hs = mdl.config.num_hidden_layers + 1
            dim = mdl.config.hidden_size
            arr = np.empty((n_hs, n_total, dim), dtype=np.float32)
            max_tok = 0
            with torch.no_grad():
                for sid in uniq_sents:
                    idx = sent_idx[sid]
                    s_words = [words[i] for i in idx]
                    for wi, gi in enumerate(idx):
                        prefix_str = " ".join(s_words[:wi])
                        cur_str = s_words[wi]
                        p_ids = tok(prefix_str, add_special_tokens=False)["input_ids"] if wi > 0 else []
                        c_ids = tok(cur_str, add_special_tokens=False)["input_ids"]
                        if len(c_ids) == 0:
                            raise ValueError(f"Empty token span for word {cur_str!r}")
                        seq = [cls_id] + p_ids + c_ids + [sep_id]
                        max_tok = max(max_tok, len(seq))
                        ss = 1 + len(p_ids)
                        se = ss + len(c_ids)
                        inp = torch.tensor([seq], dtype=torch.long)
                        hs = mdl(input_ids=inp, output_hidden_states=True).hidden_states
                        arr[:, gi, :] = torch.stack([h[0, ss:se].mean(dim=0) for h in hs], dim=0).float().cpu().numpy()
            del mdl
            m_meta = {
                "model": m,
                "input_unit": "cumulative_within_sentence_current_word_mean_non_special",
                "max_tokens": max_tok,
                "truncated_presentations": 0,
                "layer_names": ["embeddings"] + [f"encoder.layer.{k}" for k in range(n_hs - 1)],
                "shape": list(arr.shape),
            }

        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite features for {m}")
        np.save(feat_dir / f"{m}.npy", arr)
        m_meta["extract_seconds"] = round(time.perf_counter() - t0, 2)
        meta["models"][m] = m_meta
        feats[m] = arr
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[Fedorenko2016:features] saved {m} shape={arr.shape} ({m_meta['extract_seconds']}s)", flush=True)

    return feats, meta


_W: dict = {}


def _init_worker(state: dict) -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _W.clear()
    _W.update(state)


def _score_with_oof(cache, Y: np.ndarray):
    oof = np.empty_like(Y, dtype=np.float64)
    fold_meds = []
    for f in cache:
        Y_tr = Y[f["tr"]]
        ym = Y_tr.mean(axis=0)
        Yc = Y_tr - ym
        U = f["U"]
        UtY = U.T @ Yc
        rem_Y = Yc - U @ UtY
        best_mse = None
        best_M = None
        for a, D_col, d_col, M_out in f["alpha_ops"]:
            looe = (U @ (D_col * UtY) + rem_Y / a) / d_col
            mse = float(np.mean(looe ** 2))
            if best_mse is None or mse < best_mse:
                best_mse = mse
                best_M = M_out
        pred = best_M @ Yc + ym
        oof[f["te"]] = pred
        fold_meds.append(float(np.nanmedian(sr.pearsonr_1e8(pred, Y[f["te"]]))))
    return float(np.mean(fold_meds)), oof


def _eval_real_cell(task: tuple[int, str, int, str]) -> dict:
    mi, _m, li, fpath = task
    st = _W
    X = np.asarray(np.load(fpath, mmap_mode="r")[li], dtype=np.float64)
    Y_all = st["Y_all"]
    splits = st["splits"]
    subj_slices = st["subj_slices"]
    subjects = st["subjects"]

    X0 = X - X.mean(axis=0, keepdims=True)
    K_full = X0 @ X0.T
    cache = sr.build_kernel_ridge_gcv_cache(K_full, splits, is_kernel=True)

    pooled_det = sr.score_ridge_gcv_from_cache(
        cache, Y_all, subj_slices=subj_slices, subjects=subjects, return_details=True
    )
    no_s1_pooled = sr.score_ridge_gcv_from_cache(cache, Y_all[:, st["no_s1_cols"]])

    n_s = len(subjects)
    n_k = len(splits)
    ps_scores = np.empty(n_s, dtype=np.float64)
    ps_folds = np.empty((n_s, n_k), dtype=np.float64)
    ps_neuroid_r: dict[str, np.ndarray] = {}
    oof_all = np.empty_like(Y_all, dtype=np.float64)
    for si, s in enumerate(subjects):
        sl = subj_slices[s]
        det = sr.score_ridge_gcv_from_cache(cache, Y_all[:, sl], return_details=True)
        ps_scores[si] = det["score"]
        ps_folds[si] = det["fold_medians"]
        ps_neuroid_r[s] = det["mean_neuroid_r"]
        _, oof_s = _score_with_oof(cache, Y_all[:, sl])
        oof_all[:, sl] = oof_s

    Y_list = [Y_all[:, subj_slices[s]] for s in subjects]
    fe_ps = sr.fast_encode_eigh_score(X, Y_list, st["groups"], n_outer=10, n_inner=4)

    return {
        "mi": mi,
        "li": li,
        "pooled_raw": pooled_det["score"],
        "pooled_subj_medians": pooled_det["per_subj_medians"],
        "pooled_neuroid_r": pooled_det["mean_neuroid_r"],
        "no_s1_pooled_raw": float(no_s1_pooled),
        "per_subj_scores": ps_scores,
        "per_subj_fold_medians": ps_folds,
        "per_subj_neuroid_r": ps_neuroid_r,
        "fe_per_subj": fe_ps,
        "oof_all": oof_all,
    }


def _eval_null_fold(fold_idx: int) -> dict:
    """Fold-parallel lazy low-rank batched null evaluation (<60 MB RAM/worker)."""
    st = _W
    tr, te = st["splits"][fold_idx]
    all_perms = st["unif_perms"] + st["sblock_perms"] + st["sblock_shuf_perms"] + st["within_perms"]
    cell_specs = [(fp, li) for _, _, li, fp in st["cell_tasks"]]
    sc = sr.eval_fold_batched_nulls(
        cell_specs, st["Y_all"], tr, te, st["subj_slices"], all_perms, perm_chunk=22, gcv_dtype=np.float32
    )
    return {"fold_idx": fold_idx, "scores": sc}


def _eval_half_cell(task: tuple[int, str, int, str]) -> dict:
    """Cell-parallel split-half evaluation reusing K_full once across all 26-vs-26 splits."""
    mi, _m, li, fpath = task
    st = _W
    Y_all = st["Y_all"]
    subjects = st["subjects"]
    subj_slices = st["subj_slices"]
    half_splits_meta = st["half_splits_meta"]

    X = np.asarray(np.load(fpath, mmap_mode="r")[li], dtype=np.float64)
    X0 = X - X.mean(axis=0, keepdims=True)
    K_full = X0 @ X0.T

    R = len(half_splits_meta)
    sa = np.empty((R, len(subjects)), dtype=np.float64)
    sb = np.empty((R, len(subjects)), dtype=np.float64)
    for r, (idx_a, sp_a, idx_b, sp_b) in enumerate(half_splits_meta):
        ca = sr.build_kernel_ridge_gcv_cache(K_full[np.ix_(idx_a, idx_a)], sp_a, is_kernel=True)
        cb = sr.build_kernel_ridge_gcv_cache(K_full[np.ix_(idx_b, idx_b)], sp_b, is_kernel=True)
        for si, s in enumerate(subjects):
            sl = subj_slices[s]
            sa[r, si] = sr.score_ridge_gcv_from_cache(ca, Y_all[idx_a][:, sl])
            sb[r, si] = sr.score_ridge_gcv_from_cache(cb, Y_all[idx_b][:, sl])
    return {"mi": mi, "li": li, "a": sa, "b": sb}


def _make_sentence_block_perms(groups: np.ndarray, n_perms: int, seed: int, shuffle_within: bool = False) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    uniq = sorted(set(groups.tolist()), key=lambda x: int(x))
    idx_map = {s: np.where(groups == s)[0] for s in uniq}
    perms = []
    for _ in range(n_perms):
        order = rng.permutation(len(uniq))
        p = np.empty(len(groups), dtype=np.int64)
        for dp, sp in enumerate(order):
            dst = idx_map[uniq[dp]]
            src = idx_map[uniq[sp]]
            if shuffle_within:
                src = rng.permutation(src)
            p[dst] = src
        perms.append(p)
    return perms


def _make_within_sentence_perms(groups: np.ndarray, n_perms: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    uniq = sorted(set(groups.tolist()), key=lambda x: int(x))
    idx_map = {s: np.where(groups == s)[0] for s in uniq}
    perms = []
    for _ in range(n_perms):
        p = np.arange(len(groups), dtype=np.int64)
        for s in uniq:
            idx = idx_map[s]
            p[idx] = rng.permutation(idx)
        perms.append(p)
    return perms


def _summarize_null_bank(arr: np.ndarray, valid_mask: np.ndarray, label: str) -> dict:
    B, S, M, L = arr.shape
    vals = arr[:, :, valid_mask]
    cell_meds = np.nanmedian(arr, axis=1)
    overall_mean = float(vals.mean())
    perm_means = vals.mean(axis=(1, 2))
    mc_se = float(np.std(perm_means, ddof=1) / np.sqrt(B))
    gate_thr = max(3.0 * mc_se, 0.005)
    return {
        "label": label,
        "B": int(B),
        "n_valid_cells": int(valid_mask.sum()),
        "overall_mean": overall_mean,
        "mc_se": mc_se,
        "gate_threshold": gate_thr,
        "passes_bias_gate": bool(abs(overall_mean) <= gate_thr),
        "overall_p05": float(np.quantile(vals, 0.05)),
        "overall_p95": float(np.quantile(vals, 0.95)),
        "overall_p99": float(np.quantile(vals, 0.99)),
        "max_abs_cell_mean": float(np.max(np.abs(vals.mean(axis=(0, 1))))),
        "max_abs_single_subj_cell": float(np.max(np.abs(vals))),
        "frac_subj_cell_perm_gt_005": float(np.mean(np.abs(vals) > 0.05)),
        "mean_across_b_of_max_cell_med": float(np.mean(np.nanmax(cell_meds[:, valid_mask], axis=1))),
    }


def verify_sklearn_parity(feats: dict[str, np.ndarray], Y_all: np.ndarray, splits, subj_slices: dict[str, slice]) -> dict:
    checks = []
    cases = [
        ("gpt2", 11, "pooled", slice(None)),
        ("gpt2", 11, "1", subj_slices["1"]),
        ("word-position", 0, "1", subj_slices["1"]),
        ("distilgpt2", 5, "2", subj_slices["2"]),
    ]
    max_diff = 0.0
    for m, li, label, sl in cases:
        X = feats[m][li].astype(np.float64)
        Y = Y_all[:, sl]
        cache = sr.build_kernel_ridge_gcv_cache(X, splits)
        got = sr.score_ridge_gcv_from_cache(cache, Y)
        sk_meds = []
        for tr, te in splits:
            reg = RidgeCV(alphas=sr.UPSTREAM_ALPHAS, fit_intercept=True, scoring=None)
            reg.fit(X[tr], Y[tr])
            sk_meds.append(float(np.nanmedian(sr.pearsonr_1e8(reg.predict(X[te]), Y[te]))))
        ref = float(np.mean(sk_meds))
        diff = abs(got - ref)
        max_diff = max(max_diff, diff)
        checks.append({"model": m, "layer": li, "target": label, "sklearn": ref, "svd_cache": got, "abs_diff": diff})
    if max_diff >= 1e-10:
        raise AssertionError(f"Fedorenko2016 RidgeCV parity failed: max_diff={max_diff}")
    return {"max_abs_diff": max_diff, "checks": checks}


def _sentence_cluster_bootstrap(
    oof_preds_by_cell: dict[tuple[int, int], np.ndarray],
    Y_all: np.ndarray,
    groups: np.ndarray,
    subjects: list[str],
    subj_slices: dict[str, slice],
    layer_counts: dict[str, int],
    trained_idx: list[int],
    n_boot: int = 300,
    seed: int = 20261223,
) -> dict:
    """52-sentence cluster bootstrap CIs on median Kendall tau-b and top-model margin using OOF predictions."""
    uniq = sorted(set(groups.tolist()), key=lambda x: int(x))
    sent_rows = np.array([np.where(groups == s)[0] for s in uniq], dtype=np.int64)  # [52, 8]
    n_sent = len(uniq)
    S = len(subjects)
    M = len(ALL_MODELS)
    L_max = max(layer_counts.values())

    rng = np.random.default_rng(seed)
    boot_tau_all = np.empty(n_boot, dtype=np.float64)
    boot_tau_tr = np.empty(n_boot, dtype=np.float64)
    boot_gap_tr = np.empty(n_boot, dtype=np.float64)
    # Fixed layers from full OOF for fast margin CI
    full_scores = np.full((S, M, L_max), np.nan)
    for (mi, li), oof in oof_preds_by_cell.items():
        rv = sr.pearsonr_1e8(oof, Y_all)
        for si, s in enumerate(subjects):
            full_scores[si, mi, li] = float(np.nanmedian(rv[subj_slices[s]]))
    fixed_all = ranking.loo_rankings(full_scores)
    fixed_tr = ranking.loo_rankings(full_scores[:, trained_idx, :])

    # Evaluate only at each subject's LOO-selected layers (per-subject fixed layer keeps bootstrap O(n_boot * S * M))
    for b in range(n_boot):
        pick = rng.integers(0, n_sent, size=n_sent)
        rows = sent_rows[pick].ravel()
        Yb = Y_all[rows]
        ps_all = np.empty((S, M), dtype=np.float64)
        gs_all = np.empty((S, M), dtype=np.float64)
        # Collect per-cell per-subject median across required (mi, li)
        needed = set()
        for si in range(S):
            for mi in range(M):
                needed.add((mi, int(fixed_all["layer"][si, mi])))
            for ti, mi in enumerate(trained_idx):
                needed.add((mi, int(fixed_tr["layer"][si, ti])))
        cell_subj = {}
        for key in needed:
            rv = sr.pearsonr_1e8(oof_preds_by_cell[key][rows], Yb)
            cell_subj[key] = [float(np.nanmedian(rv[subj_slices[s]])) for s in subjects]
        for si in range(S):
            others = [j for j in range(S) if j != si]
            for mi in range(M):
                li = int(fixed_all["layer"][si, mi])
                ps_all[si, mi] = cell_subj[(mi, li)][si]
                gs_all[si, mi] = float(np.mean([cell_subj[(mi, li)][j] for j in others]))
        from scipy.stats import kendalltau

        t_all = [kendalltau(ps_all[si], gs_all[si]).statistic for si in range(S)]
        boot_tau_all[b] = float(np.nanmedian(t_all))

        ps_tr = np.empty((S, len(trained_idx)), dtype=np.float64)
        gs_tr = np.empty((S, len(trained_idx)), dtype=np.float64)
        for si in range(S):
            others = [j for j in range(S) if j != si]
            for ti, mi in enumerate(trained_idx):
                li = int(fixed_tr["layer"][si, ti])
                ps_tr[si, ti] = cell_subj[(mi, li)][si]
                gs_tr[si, ti] = float(np.mean([cell_subj[(mi, li)][j] for j in others]))
        t_tr = [kendalltau(ps_tr[si], gs_tr[si]).statistic for si in range(S)]
        boot_tau_tr[b] = float(np.nanmedian(t_tr))
        srt = np.sort(ps_tr, axis=1)
        boot_gap_tr[b] = float(np.mean(srt[:, -1] - srt[:, -2]))

    return {
        "n_boot": n_boot,
        "note": "Resamples 52 sentences with replacement over OOF predictions at full-dataset LOO layers.",
        "all_models_median_tau_ci95": [float(np.quantile(boot_tau_all, 0.025)), float(np.quantile(boot_tau_all, 0.975))],
        "all_models_median_tau_boot_sd": float(np.std(boot_tau_all, ddof=1)),
        "trained_only_median_tau_ci95": [float(np.quantile(boot_tau_tr, 0.025)), float(np.quantile(boot_tau_tr, 0.975))],
        "trained_only_median_tau_boot_sd": float(np.std(boot_tau_tr, ddof=1)),
        "trained_only_top1_minus_top2_ci95": [float(np.quantile(boot_gap_tr, 0.025)), float(np.quantile(boot_gap_tr, 0.975))],
    }


def main():
    parser = argparse.ArgumentParser(description="Fedorenko2016.language subject-level ranking extension")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--n-null", type=int, default=100)
    parser.add_argument("--n-within-null", type=int, default=20)
    parser.add_argument("--n-splits", type=int, default=10)
    parser.add_argument("--force-features", action="store_true")
    paths.add_path_args(parser)
    args = parser.parse_args()
    data_dir, _feat_dir, out_dir, hf_home = paths.apply_path_env(args)
    workers = min(4, max(1, args.workers))

    t0 = time.perf_counter()
    nc_path = data_dir / "assy_Fedorenko2016_language.nc"
    sha1, sha256 = _sha1_sha256(nc_path)
    if sha1 != EXPECTED_SHA1:
        raise AssertionError(f"Fedorenko2016 SHA-1 mismatch: got {sha1}, expected {EXPECTED_SHA1}")

    data = sr.load_brainscore_assembly_xy(
        nc_path, subject_col="subject_UID", group_col="sentence_id", stimulus_order_by_group=True
    )
    Y_all = data["Y_all"]
    subjects = data["subjects"]
    subj_slices = data["subj_slices"]
    groups = data["groups"]
    word_nums = np.asarray(data["word_num"], dtype=np.int64)
    assert Y_all.shape == (416, 97) and data["n_nan"] == 0
    counts = {s: int(subj_slices[s].stop - subj_slices[s].start) for s in subjects}
    print(f"[Fedorenko2016] loaded {Y_all.shape}, n_nan={data['n_nan']}, counts={counts}, sha1_ok=True", flush=True)

    feat_dir = out_dir / "phase5_features" / "fedorenko2016"
    feats, feat_meta = ensure_features(data, feat_dir, force=args.force_features)

    splits = list(
        GroupKFold(n_splits=UPSTREAM_N_SPLITS, shuffle=True, random_state=UPSTREAM_RANDOM_STATE).split(Y_all, groups=groups)
    )
    parity = verify_sklearn_parity(feats, Y_all, splits, subj_slices)
    print(f"[Fedorenko2016] sklearn RidgeCV parity verified: max |diff| = {parity['max_abs_diff']:.3e}", flush=True)

    # One-hot word_num diagnostic (outside 14-model panel)
    X_oh = np.eye(8, dtype=np.float64)[word_nums]
    oh_res = sr.ridge_gcv_cv_scores(X_oh, Y_all, splits, subject_slices=subj_slices)
    oh_diag = {
        "pooled_raw": float(oh_res["pooled_raw"]),
        "equal_person_mean_own_alpha": float(np.mean(oh_res["per_subj_scores"])),
        "per_subject_own_alpha": {subjects[si]: float(oh_res["per_subj_scores"][si]) for si in range(len(subjects))},
    }

    layer_counts = {m: int(feats[m].shape[0]) for m in ALL_MODELS}
    L_max = max(layer_counts.values())
    feat_paths = {m: str(feat_dir / f"{m}.npy") for m in ALL_MODELS}
    trained_idx = [ALL_MODELS.index(m) for m in TRAINED_MODELS]
    no_s1_cols = np.where(data["subj_vec"] != "1")[0]

    rng_u = np.random.default_rng(201)
    unif_perms = [rng_u.permutation(len(groups)) for _ in range(args.n_null)]
    sblock_perms = _make_sentence_block_perms(groups, args.n_null, seed=202, shuffle_within=False)
    sblock_shuf_perms = _make_sentence_block_perms(groups, args.n_null, seed=203, shuffle_within=True)
    within_perms = _make_within_sentence_perms(groups, args.n_within_null, seed=204)

    wstate = {
        "Y_all": Y_all,
        "subjects": subjects,
        "subj_slices": subj_slices,
        "groups": groups,
        "splits": splits,
        "no_s1_cols": no_s1_cols,
        "unif_perms": unif_perms,
        "sblock_perms": sblock_perms,
        "sblock_shuf_perms": sblock_shuf_perms,
        "within_perms": within_perms,
        "feat_paths": feat_paths,
        "L_max": L_max,
    }

    S = len(subjects)
    M = len(ALL_MODELS)
    cell_tasks = [(mi, m, li, feat_paths[m]) for mi, m in enumerate(ALL_MODELS) for li in range(layer_counts[m])]
    valid_mask = np.zeros((M, L_max), dtype=bool)
    for mi, m in enumerate(ALL_MODELS):
        valid_mask[mi, : layer_counts[m]] = True

    ckpt_dir = feat_dir / "_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    stage1_ckpt = ckpt_dir / "stage1.npz"
    stage1_oof_ckpt = ckpt_dir / "stage1_oof.npz"

    pooled_raw = np.full((M, L_max), np.nan)
    pooled_subj = np.full((S, M, L_max), np.nan)
    pooled_neuroid = np.full((M, L_max, Y_all.shape[1]), np.nan)
    no_s1_pooled = np.full((M, L_max), np.nan)
    per_subj = np.full((S, M, L_max), np.nan)
    per_subj_folds = np.full((S, M, L_max, UPSTREAM_N_SPLITS), np.nan)
    per_subj_neuroid = np.full((M, L_max, Y_all.shape[1]), np.nan)
    fe_subj = np.full((S, M, L_max), np.nan)
    oof_preds_by_cell: dict[tuple[int, int], np.ndarray] = {}

    if stage1_ckpt.exists() and stage1_oof_ckpt.exists() and not args.force_features:
        print(f"[Fedorenko2016] Stage 1: loaded checkpoint {stage1_ckpt}", flush=True)
        z = np.load(stage1_ckpt)
        pooled_raw = z["pooled_raw"]
        pooled_subj = z["pooled_subj"]
        pooled_neuroid = z["pooled_neuroid"]
        no_s1_pooled = z["no_s1_pooled"]
        per_subj = z["per_subj"]
        per_subj_folds = z["per_subj_folds"]
        per_subj_neuroid = z["per_subj_neuroid"]
        fe_subj = z["fe_subj"]
        zo = np.load(stage1_oof_ckpt)
        for mi, _m, li, _fp in cell_tasks:
            oof_preds_by_cell[(mi, li)] = zo[f"c_{mi}_{li}"]
    else:
        print(f"[Fedorenko2016] Stage 1: scoring {len(cell_tasks)} cells across {workers} workers...", flush=True)
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(wstate,)) as ex:
            for done_i, fut in enumerate(as_completed([ex.submit(_eval_real_cell, t) for t in cell_tasks]), 1):
                r = fut.result()
                mi, li = r["mi"], r["li"]
                pooled_raw[mi, li] = r["pooled_raw"]
                pooled_subj[:, mi, li] = r["pooled_subj_medians"]
                pooled_neuroid[mi, li] = r["pooled_neuroid_r"]
                no_s1_pooled[mi, li] = r["no_s1_pooled_raw"]
                per_subj[:, mi, li] = r["per_subj_scores"]
                per_subj_folds[:, mi, li, :] = r["per_subj_fold_medians"]
                for si, s in enumerate(subjects):
                    per_subj_neuroid[mi, li, subj_slices[s]] = r["per_subj_neuroid_r"][s]
                fe_subj[:, mi, li] = r["fe_per_subj"]
                oof_preds_by_cell[(mi, li)] = r["oof_all"]
                if done_i % 30 == 0 or done_i == len(cell_tasks):
                    print(f"  stage1 cells {done_i}/{len(cell_tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)
        np.savez_compressed(
            stage1_ckpt,
            pooled_raw=pooled_raw,
            pooled_subj=pooled_subj,
            pooled_neuroid=pooled_neuroid,
            no_s1_pooled=no_s1_pooled,
            per_subj=per_subj,
            per_subj_folds=per_subj_folds,
            per_subj_neuroid=per_subj_neuroid,
            fe_subj=fe_subj,
        )
        np.savez(stage1_oof_ckpt, **{f"c_{mi}_{li}": arr.astype(np.float32) for (mi, li), arr in oof_preds_by_cell.items()})
        print(f"  saved Stage 1 checkpoints {stage1_ckpt}", flush=True)

    # Stage 2: Fold-parallel lazy low-rank batched nulls with per-fold checkpoints
    wstate["cell_tasks"] = cell_tasks
    n_tot_p = args.n_null * 3 + args.n_within_null
    null_sum = np.zeros((n_tot_p, S, len(cell_tasks)), dtype=np.float64)
    todo_folds = []
    for fi in range(len(splits)):
        fp_ckpt = ckpt_dir / f"null_fold_{fi}.npy"
        if fp_ckpt.exists() and not args.force_features:
            null_sum += np.load(fp_ckpt)
        else:
            todo_folds.append(fi)
    print(f"[Fedorenko2016] Stage 2: lazy batched nulls ({len(todo_folds)}/{len(splits)} folds to run)...", flush=True)
    if todo_folds:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(wstate,)) as ex:
            for done_i, fut in enumerate(as_completed([ex.submit(_eval_null_fold, fi) for fi in todo_folds]), 1):
                res = fut.result()
                fi = res["fold_idx"]
                np.save(ckpt_dir / f"null_fold_{fi}.npy", res["scores"])
                null_sum += res["scores"]
                print(f"  null fold {fi} saved ({done_i}/{len(todo_folds)}, {time.perf_counter() - t0:.1f}s)", flush=True)
    null_all = null_sum / len(splits)

    null_unif = np.full((args.n_null, S, M, L_max), np.nan)
    null_sb = np.full((args.n_null, S, M, L_max), np.nan)
    null_sb_shuf = np.full((args.n_null, S, M, L_max), np.nan)
    null_within = np.full((args.n_within_null, S, M, L_max), np.nan)
    nu = args.n_null
    for ci, (mi, _m, li, _fp) in enumerate(cell_tasks):
        null_unif[:, :, mi, li] = null_all[:nu, :, ci]
        null_sb[:, :, mi, li] = null_all[nu : 2 * nu, :, ci]
        null_sb_shuf[:, :, mi, li] = null_all[2 * nu : 3 * nu, :, ci]
        null_within[:, :, mi, li] = null_all[3 * nu :, :, ci]

    # Stage 3: Even-vs-odd + R=10 random 26-vs-26 independent sentence split-halves (cell-parallel + checkpoint)
    stage3_ckpt = ckpt_dir / "stage3_halves.npz"
    if stage3_ckpt.exists() and not args.force_features:
        print(f"[Fedorenko2016] Stage 3: loaded checkpoint {stage3_ckpt}", flush=True)
        z3 = np.load(stage3_ckpt)
        sa, sb = z3["sa"], z3["sb"]
    else:
        even_mask = (np.asarray([int(g) for g in groups]) % 2) == 0
        halves = [(even_mask, ~even_mask)]
        rng_h = np.random.default_rng(20261223)
        uniq_sents = sorted(set(groups.tolist()), key=lambda x: int(x))
        for _ in range(args.n_splits):
            pick = set(rng_h.choice(uniq_sents, size=len(uniq_sents) // 2, replace=False).tolist())
            ma = np.array([g in pick for g in groups], dtype=bool)
            halves.append((ma, ~ma))

        half_splits_meta = []
        for ma, mb in halves:
            idx_a = np.where(ma)[0]
            idx_b = np.where(mb)[0]
            sp_a = list(GroupKFold(n_splits=5, shuffle=True, random_state=UPSTREAM_RANDOM_STATE).split(idx_a, groups=groups[idx_a]))
            sp_b = list(GroupKFold(n_splits=5, shuffle=True, random_state=UPSTREAM_RANDOM_STATE).split(idx_b, groups=groups[idx_b]))
            half_splits_meta.append((idx_a, sp_a, idx_b, sp_b))
        wstate["half_splits_meta"] = half_splits_meta

        sa = np.full((len(halves), S, M, L_max), np.nan)
        sb = np.full((len(halves), S, M, L_max), np.nan)
        print(f"[Fedorenko2016] Stage 3: even-odd + R={args.n_splits} random 26-vs-26 split-halves (cell-parallel)...", flush=True)
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(wstate,)) as ex:
            for done_i, fut in enumerate(as_completed([ex.submit(_eval_half_cell, t) for t in cell_tasks]), 1):
                res = fut.result()
                sa[:, :, res["mi"], res["li"]] = res["a"]
                sb[:, :, res["mi"], res["li"]] = res["b"]
                if done_i % 30 == 0 or done_i == len(cell_tasks):
                    print(f"  split-half cells {done_i}/{len(cell_tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)
        np.savez_compressed(stage3_ckpt, sa=sa, sb=sb)
        print(f"  saved Stage 3 checkpoint {stage3_ckpt}", flush=True)

    rep_per_subj = sr.audit_subject_panel(
        per_subj, subjects, ALL_MODELS, trained_indices=trained_idx, fold_scores=per_subj_folds, n_tau_null=2000, seed=0
    )
    rep_pooled_subj = sr.audit_subject_panel(
        pooled_subj, subjects, ALL_MODELS, trained_indices=trained_idx, n_tau_null=2000, seed=10
    )
    rep_fe = sr.audit_subject_panel(
        fe_subj, subjects, ALL_MODELS, trained_indices=trained_idx, n_tau_null=2000, seed=20
    )
    # Subject-1-excluded {2, 3, 4, 5}
    s_no1_idx = [si for si, s in enumerate(subjects) if s != "1"]
    rep_no_s1 = sr.audit_subject_panel(
        per_subj[s_no1_idx], [subjects[i] for i in s_no1_idx], ALL_MODELS, trained_indices=trained_idx, n_tau_null=2000, seed=30
    )

    even_odd_sh = sr.split_half_tau_summary(sa[:1], sb[:1], trained_indices=trained_idx, fixed_layers=rep_per_subj.all_models_loo["layer"])
    rand_sh = sr.split_half_tau_summary(sa[1:], sb[1:], trained_indices=trained_idx, fixed_layers=rep_per_subj.all_models_loo["layer"])
    boot = _sentence_cluster_bootstrap(oof_preds_by_cell, Y_all, groups, subjects, subj_slices, layer_counts, trained_idx, n_boot=300)

    # Subject-1 dominance audit at best pooled layer per model
    agg_summary = {}
    for mi, m in enumerate(ALL_MODELS):
        best_l = int(np.nanargmax(pooled_raw[mi, : layer_counts[m]]))
        d_m = sr.compute_aggregation_delta(pooled_neuroid[mi, best_l], data["subj_vec"], agg="median")
        agg_summary[m] = {
            "best_pooled_layer": best_l,
            "pooled_raw": float(pooled_raw[mi, best_l]),
            "pooled_without_subject1_refit": float(no_s1_pooled[mi, best_l]),
            "pooled_without_subject1_neuroid_drop": float(pooled_raw[mi, best_l] + float(d_m["loo_pooled_shift_without_subject"]["1"])),
            "equal_person_mean": float(d_m["equal_person_mean"]),
            "equal_person_median": float(d_m["equal_person_median"]),
            "delta_pooled_minus_equal_mean": float(d_m["delta_pooled_minus_equal_mean"]),
            "delta_pooled_minus_equal_median": float(d_m["delta_pooled_minus_equal_median"]),
            "subject1_share": float(d_m["dominant_share"]),
            "loo_pooled_shift": {k: float(v) for k, v in d_m["loo_pooled_shift_without_subject"].items()},
            "per_subject_pooled_alpha": [float(pooled_subj[si, mi, best_l]) for si in range(S)],
            "per_subject_own_alpha": [float(per_subj[si, mi, best_l]) for si in range(S)],
        }

    # Subsampled equal-electrode (8 electrodes/subject, R=10 draws) pooled median comparison at best pooled layer per trained model
    rng_eq = np.random.default_rng(20261224)
    eq_elec_summary = {}
    for m in TRAINED_MODELS:
        mi = ALL_MODELS.index(m)
        best_l = int(np.nanargmax(pooled_raw[mi, : layer_counts[m]]))
        nr = pooled_neuroid[mi, best_l]
        draws = []
        for _ in range(10):
            cols = np.concatenate([rng_eq.choice(np.where(data["subj_vec"] == s)[0], size=8, replace=False) for s in subjects])
            draws.append(float(np.nanmedian(nr[cols])))
        eq_elec_summary[m] = {
            "best_pooled_layer": best_l,
            "pooled_raw_full97": float(pooled_raw[mi, best_l]),
            "equal_8elec_per_subj_median_mean": float(np.mean(draws)),
            "equal_8elec_per_subj_median_sd": float(np.std(draws, ddof=1)),
        }

    committed = {}
    for m, li in COMMITTED_GPT_LAYERS.items():
        mi = ALL_MODELS.index(m)
        committed[m] = {
            "layer_idx": li,
            "pooled_raw": float(pooled_raw[mi, li]),
            "pooled_no_s1": float(no_s1_pooled[mi, li]),
            "equal_person_mean_pooled_alpha": float(np.mean(pooled_subj[:, mi, li])),
            "equal_person_mean_own_alpha": float(np.mean(per_subj[:, mi, li])),
            "per_subject_own_alpha": {subjects[si]: float(per_subj[si, mi, li]) for si in range(S)},
        }

    null_summary = {
        "uniform_row_perm": _summarize_null_bank(null_unif, valid_mask, "uniform_row_perm"),
        "sentence_block_perm": _summarize_null_bank(null_sb, valid_mask, "sentence_block_perm"),
        "sentence_block_shuffled_within": _summarize_null_bank(null_sb_shuf, valid_mask, "sentence_block_shuffled_within"),
        "within_sentence_perm": _summarize_null_bank(null_within, valid_mask, "within_sentence_perm"),
    }

    # Save per-neuroid export outside repo
    exp_dir = out_dir / "exports"
    exp_dir.mkdir(parents=True, exist_ok=True)
    gz_path = exp_dir / "fedorenko2016_per_neuroid.csv.gz"
    electrodes = data["neuroid_electrode"]
    with gzip.open(gz_path, "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "layer_idx", "subject_UID", "electrode", "pooled_alpha_r", "per_subject_alpha_r"])
        for mi, m in enumerate(ALL_MODELS):
            for li in range(layer_counts[m]):
                for vi in range(Y_all.shape[1]):
                    w.writerow([
                        m, li, data["subj_vec"][vi], electrodes[vi],
                        f"{pooled_neuroid[mi, li, vi]:.6f}", f"{per_subj_neuroid[mi, li, vi]:.6f}",
                    ])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "fedorenko2016_per_subject.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "is_trained", "layer_idx", "subject_UID", "n_electrodes", "per_subject_alpha_r", "pooled_alpha_r", "fast_encode_std_r"])
        for mi, m in enumerate(ALL_MODELS):
            is_tr = int(m in TRAINED_MODELS)
            for li in range(layer_counts[m]):
                for si, s in enumerate(subjects):
                    w.writerow([
                        m, is_tr, li, s, counts[s],
                        f"{per_subj[si, mi, li]:.6f}", f"{pooled_subj[si, mi, li]:.6f}",
                        f"{fe_subj[si, mi, li]:.6f}",
                    ])

    out_json = {
        "benchmark": "Fedorenko2016.language",
        "upstream_repo_sha": "2ec4603e236a8ee5f9c63bdbce8634706831b550",
        "upstream_license": "MIT",
        "data_file": "assy_Fedorenko2016_language.nc",
        "data_sha1": sha1,
        "data_sha256": sha256,
        "shape": list(Y_all.shape),
        "n_nan": data["n_nan"],
        "subjects": subjects,
        "electrode_counts": counts,
        "subject1_neuroid_share": float(counts["1"] / Y_all.shape[1]),
        "n_sentences": len(uniq_sents),
        "overlap_with_pereira2018": 0,
        "ceiling_note": "Official Fedorenko2016 ExtrapolationCeiling file not present locally; raw Pearson r scores reported without ceiling normalization.",
        "sklearn_ridge_cv_parity": parity,
        "null_gcv_blas_precision": "float32_lowrank_Ur_with_float64_eigh_and_float64_pred_corr",
        "word_position_onehot_diagnostic": oh_diag,
        "feature_extraction_meta": {m: {k: v for k, v in v.items() if k != "layer_names"} for m, v in feat_meta["models"].items()},
        "per_subject_alpha_audit": rep_per_subj.to_summary_dict(),
        "pooled_alpha_subject_audit": rep_pooled_subj.to_summary_dict(),
        "subject1_excluded_audit": rep_no_s1.to_summary_dict(),
        "fast_encode_standardized_audit": rep_fe.to_summary_dict(),
        "even_odd_split_half": even_odd_sh,
        "random_26v26_split_half": rand_sh,
        "sentence_cluster_bootstrap": boot,
        "subject1_dominance_by_model": agg_summary,
        "equal_8elec_subsample_sensitivity": eq_elec_summary,
        "committed_gpt_layers": committed,
        "null_controls": null_summary,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "hf_home_resolved": str(hf_home.name),
    }
    json_path = RESULTS_DIR / "fedorenko2016_results.json"
    json_path.write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    t7 = rep_per_subj.trained_only_tau_null
    a14 = rep_per_subj.all_models_tau_null
    sh7 = rand_sh["trained_only"]["independent_half_loo_layers"]
    reg7 = rep_per_subj.nested_oos_regret["trained_only"]
    print(f"\n=== Fedorenko2016 DONE ({out_json['runtime_seconds']}s) ===")
    print(f"  per_subject_alpha trained7 median tau-b={t7['observed_median_tau']:+.3f} (null p95={t7['null_p95']:+.3f}, p={t7['p_value_ge']:.4f})")
    print(f"  per_subject_alpha all14    median tau-b={a14['observed_median_tau']:+.3f} (null p95={a14['null_p95']:+.3f}, p={a14['p_value_ge']:.4f})")
    print(f"  no-Subject-1      tr7      median tau-b={rep_no_s1.trained_only_tau_null['observed_median_tau']:+.3f}")
    print(f"  fast_encode std   tr7      median tau-b={rep_fe.trained_only_tau_null['observed_median_tau']:+.3f}")
    print(f"  26v26 split-half  tr7: within={sh7['overall_median_of_subject_within_tau']:+.3f} vs between={sh7['overall_median_of_subject_between_tau']:+.3f}")
    print(f"  OOS regret tr7 model-only: {reg7['group_mean_regret_model_only']:+.5f} (naive={reg7['group_mean_naive_model']:+.5f})")
    print(f"  word_num one-hot diag: pooled={oh_diag['pooled_raw']:+.4f}, eq_mean={oh_diag['equal_person_mean_own_alpha']:+.4f}")
    for k, nv in null_summary.items():
        print(f"  NULL {k:32s}: mean={nv['overall_mean']:+.5f} p95={nv['overall_p95']:+.4f} gt.05={nv['frac_subj_cell_perm_gt_005']:.3f} gate={nv['passes_bias_gate']}")
    print(f"  Wrote {json_path}, {csv_path}, {gz_path}")


if __name__ == "__main__":
    main()
