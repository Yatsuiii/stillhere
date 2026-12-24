"""Phase 5 extension: Blank2014.fROI subject-level ranking, controls, reliability, and OOS regret.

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
from scipy.stats import kendalltau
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
    "word-count",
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
UPSTREAM_N_SPLITS = 8
UPSTREAM_RANDOM_STATE = 1234
MAX_GPT_CTX = 1024
MAX_BIDIR_CTX = 128
MIN_CIRC_SHIFT = 15
EXPECTED_SHA1 = "af1e868821b897cb1684e4c8dcd33977121ef552"
RESULTS_DIR = PHASE5_DIR / "results"


def _sha1_sha256(path: Path) -> tuple[str, str]:
    h1, h2 = hashlib.sha1(), hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h1.update(chunk)
            h2.update(chunk)
    return h1.hexdigest(), h2.hexdigest()


def _extract_causal_story_2pass(model, tok, excerpts: list[str], n_blocks: int, torch_mod):
    """Exact 1-pass prefix [0:1024] + trailing 1024-token window [L-1024:L] per story."""
    ctxs = []
    cur = ""
    for ex in excerpts:
        s = ex.strip()
        cur = f"{cur} {s}".strip() if cur else s
        ctxs.append(cur)

    full_ids = tok(ctxs[-1], add_special_tokens=False)["input_ids"]
    end_pos = []
    pfx_mismatch = 0
    for c in ctxs:
        ids = tok(c, add_special_tokens=False)["input_ids"]
        ep = len(ids)
        end_pos.append(ep)
        if ep <= MAX_GPT_CTX and ids != full_ids[:ep]:
            pfx_mismatch += 1

    if pfx_mismatch > 0:
        raise RuntimeError(f"Unexpected BPE prefix mismatch count={pfx_mismatch}")

    hooked = {}

    def _make_hook(k: int):
        def _fn(_m, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            hooked[k] = t[0].detach().float().cpu().numpy()

        return _fn

    handles = [model.transformer.h[k].register_forward_hook(_make_hook(k)) for k in range(n_blocks)]
    try:
        with torch_mod.no_grad():
            L_full = len(full_ids)
            if L_full <= MAX_GPT_CTX:
                hooked.clear()
                model(input_ids=torch_mod.tensor([full_ids]))
                p1 = np.stack([hooked[k] for k in range(n_blocks)], axis=0)
                p2 = None
                offset = 0
            else:
                hooked.clear()
                model(input_ids=torch_mod.tensor([full_ids[:MAX_GPT_CTX]]))
                p1 = np.stack([hooked[k] for k in range(n_blocks)], axis=0)
                offset = L_full - MAX_GPT_CTX
                hooked.clear()
                model(input_ids=torch_mod.tensor([full_ids[offset:]]))
                p2 = np.stack([hooked[k] for k in range(n_blocks)], axis=0)
    finally:
        for h in handles:
            h.remove()

    dim = p1.shape[-1]
    out = np.empty((n_blocks, len(excerpts), dim), dtype=np.float32)
    for i, ep in enumerate(end_pos):
        if ep <= MAX_GPT_CTX:
            out[:, i, :] = p1[:, ep - 1, :]
        else:
            out[:, i, :] = p2[:, ep - 1 - offset, :]
    min_tail_ctx = int(MAX_GPT_CTX - offset) if p2 is not None else int(L_full)
    return out, ctxs, end_pos, int(L_full), min_tail_ctx


def _check_literal_tail_parity(model, tok, ctxs: list[str], end_pos: list[int], fast_arr: np.ndarray, n_blocks: int, torch_mod) -> dict:
    """Compare 2-pass extraction against literal per-TR left-truncated forward calls."""
    hooked = {}

    def _make_hook(k: int):
        def _fn(_m, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            hooked[k] = t[0, -1, :].detach().float().cpu().numpy()

        return _fn

    handles = [model.transformer.h[k].register_forward_hook(_make_hook(k)) for k in range(n_blocks)]
    pfx_max_diff = 0.0
    tail_max_diff = 0.0
    tail_corrs = []
    tail_indices = [i for i, ep in enumerate(end_pos) if ep > MAX_GPT_CTX]
    pfx_sample = [i for i in (0, len(ctxs) // 4, len(ctxs) // 2) if end_pos[i] <= MAX_GPT_CTX]
    try:
        with torch_mod.no_grad():
            for i in pfx_sample + tail_indices:
                ids = tok(ctxs[i], add_special_tokens=False)["input_ids"]
                if len(ids) > MAX_GPT_CTX:
                    ids = ids[-MAX_GPT_CTX:]
                hooked.clear()
                model(input_ids=torch_mod.tensor([ids]))
                lit = np.stack([hooked[k] for k in range(n_blocks)], axis=0)
                diff = float(np.max(np.abs(lit - fast_arr[:, i, :])))
                if end_pos[i] <= MAX_GPT_CTX:
                    pfx_max_diff = max(pfx_max_diff, diff)
                else:
                    tail_max_diff = max(tail_max_diff, diff)
                    c = np.corrcoef(lit[-1], fast_arr[-1, i])[0, 1]
                    tail_corrs.append(float(c))
    finally:
        for h in handles:
            h.remove()
    return {
        "n_pfx_checked": len(pfx_sample),
        "n_tail_checked": len(tail_indices),
        "pfx_max_abs_diff": pfx_max_diff,
        "tail_max_abs_diff": tail_max_diff,
        "tail_last_layer_min_r": float(min(tail_corrs)) if tail_corrs else None,
        "tail_last_layer_mean_r": float(np.mean(tail_corrs)) if tail_corrs else None,
    }


def _extract_bidir_story_batched(model, tok, excerpts: list[str], torch_mod, batch_size: int = 16) -> np.ndarray:
    """Cumulative trailing 128-token context, mean-pooled over the current excerpt's non-special tokens."""
    cls_id = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
    sep_id = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    max_body = MAX_BIDIR_CTX - 2

    items = []
    hist_ids: list[int] = []
    for ex in excerpts:
        s = ex.strip()
        cur_ids = tok(s, add_special_tokens=False)["input_ids"]
        if len(cur_ids) == 0:
            raise ValueError(f"Empty tokenization for excerpt: {ex!r}")
        comb = hist_ids + cur_ids
        if len(comb) > max_body:
            comb = comb[-max_body:]
        span_len = min(len(cur_ids), len(comb))
        seq = [cls_id] + comb + [sep_id]
        span_start = 1 + len(comb) - span_len
        span_end = 1 + len(comb)
        items.append((seq, span_start, span_end))
        hist_ids = (hist_ids + cur_ids)[-max_body:]

    per_sample = []
    with torch_mod.no_grad():
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            max_l = max(len(x[0]) for x in batch)
            inp = torch_mod.full((len(batch), max_l), pad_id, dtype=torch_mod.long)
            attn = torch_mod.zeros((len(batch), max_l), dtype=torch_mod.long)
            for bi, (seq, _ss, _se) in enumerate(batch):
                inp[bi, : len(seq)] = torch_mod.tensor(seq, dtype=torch_mod.long)
                attn[bi, : len(seq)] = 1
            hs = model(input_ids=inp, attention_mask=attn, output_hidden_states=True).hidden_states
            # hs: tuple of [B, T, D]
            for bi, (_seq, ss, se) in enumerate(batch):
                stacked = torch_mod.stack([h[bi, ss:se].mean(dim=0) for h in hs], dim=0)
                per_sample.append(stacked.float().cpu().numpy())

    return np.stack(per_sample, axis=1).astype(np.float32)


def ensure_features(data: dict, feat_dir: Path, force: bool = False) -> tuple[dict[str, np.ndarray], dict]:
    """Extract or load cached Blank2014 features [L, 1317, D] strictly offline on CPU."""
    feat_dir.mkdir(parents=True, exist_ok=True)
    meta_path = feat_dir / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if (meta_path.exists() and not force) else {"models": {}}
    stimuli = [str(s) for s in data["stimulus"]]
    groups = data["groups"]
    timepoints = np.asarray(data["timepoint_value"], dtype=np.float64)
    uniq_stories = sorted(set(groups.tolist()))
    story_idx = {st: np.where(groups == st)[0] for st in uniq_stories}
    n_total = len(stimuli)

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
        print(f"[Blank2014:features] extracting {m} on CPU...", flush=True)
        if m == "word-count":
            arr = np.array([[len(s.strip().split())] for s in stimuli], dtype=np.float32)[None]
            m_meta = {"model": m, "layer_names": ["word_count"], "shape": list(arr.shape)}
        elif m == "char-count":
            arr = np.array([[len(s.strip())] for s in stimuli], dtype=np.float32)[None]
            m_meta = {"model": m, "layer_names": ["char_count"], "shape": list(arr.shape)}
        elif m == "structural-timing":
            rows = np.zeros((n_total, 3), dtype=np.float32)
            for st in uniq_stories:
                idx = story_idx[st]
                denom = max(1, len(idx) - 1)
                for pos, gi in enumerate(idx):
                    rows[gi] = [float(pos), float(pos) / denom, float(timepoints[gi])]
            arr = rows[None]
            m_meta = {"model": m, "layer_names": ["story_t_rel_timepoint"], "shape": list(arr.shape)}
        elif m == "token-count":
            ldir = upstream_repro.resolve_hf_local_dir("gpt2", resolved_root)
            tok = AutoTokenizer.from_pretrained(str(ldir), local_files_only=True)
            arr = np.array([[len(tok(s.strip(), add_special_tokens=False)["input_ids"])] for s in stimuli], dtype=np.float32)[None]
            m_meta = {"model": m, "layer_names": ["gpt2_token_count"], "shape": list(arr.shape)}
        elif m == "static-wte":
            ldir = upstream_repro.resolve_hf_local_dir("gpt2", resolved_root)
            tok = AutoTokenizer.from_pretrained(str(ldir), local_files_only=True)
            mdl = AutoModelForCausalLM.from_pretrained(str(ldir), local_files_only=True)
            mdl.eval()
            wte = mdl.transformer.wte
            vecs = []
            with torch.no_grad():
                for s in stimuli:
                    ids = tok(s.strip(), return_tensors="pt", add_special_tokens=False)["input_ids"]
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
            story_info = {}
            parity = {}
            rng_shuf = np.random.default_rng(0) if m == "shuffled-context" else None
            for st in uniq_stories:
                idx = story_idx[st]
                excerpts = [stimuli[i] for i in idx]
                if rng_shuf is not None:
                    perm = rng_shuf.permutation(len(excerpts))
                    excerpts = [excerpts[p] for p in perm]
                st_arr, ctxs, end_pos, l_full, min_tail_ctx = _extract_causal_story_2pass(
                    mdl, tok, excerpts, n_blocks, torch
                )
                arr[:, idx, :] = st_arr
                story_info[st] = {
                    "n_tr": len(idx),
                    "max_tok": l_full,
                    "n_over_1024": int(sum(ep > MAX_GPT_CTX for ep in end_pos)),
                    "min_tail_ctx": min_tail_ctx,
                }
                if m == "distilgpt2" or (m == "gpt2" and st == "Aqua"):
                    parity[st] = _check_literal_tail_parity(mdl, tok, ctxs, end_pos, st_arr, n_blocks, torch)
                    print(
                        f"  [parity {m}/{st}] pfx_diff={parity[st]['pfx_max_abs_diff']:.2e} "
                        f"tail_last_r={parity[st]['tail_last_layer_mean_r']:.4f} (min={parity[st]['tail_last_layer_min_r']:.4f})",
                        flush=True,
                    )
            del mdl
            m_meta = {
                "model": m,
                "extraction_mode": "2pass_prefix_exact_plus_trailing_1024_window",
                "input_unit": "shuffled_within_story_cumulative" if m == "shuffled-context" else "cumulative_within_story_pre_ln_f_last_token",
                "layer_names": [f"transformer.h.{k}" for k in range(n_blocks)],
                "committed_layer_idx": COMMITTED_GPT_LAYERS.get(m),
                "stories": story_info,
                "literal_tail_parity": parity if parity else None,
                "shape": list(arr.shape),
            }
        else:
            ldir = upstream_repro.resolve_hf_local_dir(m, resolved_root)
            tok = AutoTokenizer.from_pretrained(str(ldir), local_files_only=True)
            mdl = AutoModel.from_pretrained(str(ldir), local_files_only=True)
            mdl.eval()
            n_hs = mdl.config.num_hidden_layers + 1
            dim = mdl.config.hidden_size
            arr = np.empty((n_hs, n_total, dim), dtype=np.float32)
            batch_check = None
            for st in uniq_stories:
                idx = story_idx[st]
                excerpts = [stimuli[i] for i in idx]
                st_arr = _extract_bidir_story_batched(mdl, tok, excerpts, torch, batch_size=16)
                if st == "Aqua" and m == "roberta-base":
                    one = _extract_bidir_story_batched(mdl, tok, excerpts[:2], torch, batch_size=1)
                    batch_check = float(np.max(np.abs(st_arr[:, :2, :] - one)))
                arr[:, idx, :] = st_arr
            del mdl
            m_meta = {
                "model": m,
                "extraction_mode": "cumulative_trailing_128_batched_current_excerpt_mean",
                "layer_names": ["embeddings"] + [f"encoder.layer.{k}" for k in range(n_hs - 1)],
                "batch16_vs_batch1_max_diff": batch_check,
                "shape": list(arr.shape),
            }

        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite features for {m}")
        np.save(feat_dir / f"{m}.npy", arr)
        m_meta["extract_seconds"] = round(time.perf_counter() - t0, 2)
        meta["models"][m] = m_meta
        feats[m] = arr
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[Blank2014:features] saved {m} shape={arr.shape} ({m_meta['extract_seconds']}s)", flush=True)

    return feats, meta


_W: dict = {}


def _init_worker(state: dict) -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _W.clear()
    _W.update(state)


def _eval_real_cell(task: tuple[int, str, int, str]) -> dict:
    mi, _m, li, fpath = task
    st = _W
    arr = np.load(fpath, mmap_mode="r")
    X = np.asarray(arr[li], dtype=np.float64)
    Y_all = st["Y_all"]
    splits = st["splits"]
    subj_slices = st["subj_slices"]
    subjects = st["subjects"]

    # Compute full centered kernel ONCE per cell and reuse for pooled, per-subject, LH, RH, and prefix-only
    X0 = X - X.mean(axis=0, keepdims=True)
    K_full = X0 @ X0.T
    full_cache = sr.build_kernel_ridge_gcv_cache(K_full, splits, is_kernel=True)

    pooled_det = sr.score_ridge_gcv_from_cache(
        full_cache, Y_all, subj_slices=subj_slices, subjects=subjects, return_details=True
    )

    n_s = len(subjects)
    n_k = len(splits)
    ps_scores = np.empty(n_s, dtype=np.float64)
    ps_folds = np.empty((n_s, n_k), dtype=np.float64)
    ps_alphas = np.empty((n_s, n_k), dtype=np.float64)
    ps_neuroid_r: dict[str, np.ndarray] = {}
    lh_scores = np.empty(n_s, dtype=np.float64)
    rh_scores = np.empty(n_s, dtype=np.float64)
    for si, s in enumerate(subjects):
        sl = subj_slices[s]
        det = sr.score_ridge_gcv_from_cache(full_cache, Y_all[:, sl], return_details=True)
        ps_scores[si] = det["score"]
        ps_folds[si] = det["fold_medians"]
        ps_alphas[si] = det["chosen_alphas"]
        ps_neuroid_r[s] = det["mean_neuroid_r"]
        lh_cols = np.where(st["is_lh"][sl])[0]
        rh_cols = np.where(~st["is_lh"][sl])[0]
        lh_scores[si] = sr.score_ridge_gcv_from_cache(full_cache, Y_all[:, sl][:, lh_cols])
        rh_scores[si] = sr.score_ridge_gcv_from_cache(full_cache, Y_all[:, sl][:, rh_cols])

    # Prefix-only (<= 1024 GPT-2 tokens) sensitivity check reusing K_full submatrix
    pfx_idx = np.where(st["pfx_mask"])[0]
    pfx_cache = sr.build_kernel_ridge_gcv_cache(K_full[np.ix_(pfx_idx, pfx_idx)], st["pfx_splits"], is_kernel=True)
    pfx_ps = np.array(
        [sr.score_ridge_gcv_from_cache(pfx_cache, Y_all[pfx_idx][:, subj_slices[s]]) for s in subjects],
        dtype=np.float64,
    )

    # Standardized fast_encode sensitivity (8 outer / 4 inner) via exact kernel eigh
    Y_list = [Y_all[:, subj_slices[s]] for s in subjects]
    fe_ps = sr.fast_encode_eigh_score(X, Y_list, st["groups"], n_outer=8, n_inner=4)

    return {
        "mi": mi,
        "li": li,
        "pooled_raw": pooled_det["score"],
        "pooled_subj_medians": pooled_det["per_subj_medians"],
        "pooled_neuroid_r": pooled_det["mean_neuroid_r"],
        "pooled_alphas": pooled_det["chosen_alphas"],
        "per_subj_scores": ps_scores,
        "per_subj_fold_medians": ps_folds,
        "per_subj_alphas": ps_alphas,
        "per_subj_neuroid_r": ps_neuroid_r,
        "lh_scores": lh_scores,
        "rh_scores": rh_scores,
        "pfx_per_subj": pfx_ps,
        "fe_per_subj": fe_ps,
    }


def _eval_null_fold_full(fold_idx: int) -> dict:
    """Fold-parallel lazy low-rank batched null evaluation (full 1317 TRs, <60 MB RAM/worker)."""
    st = _W
    tr, te = st["splits"][fold_idx]
    all_perms = st["circ_perms"] + st["unif_perms"] + st["within_perms"]
    cell_specs = [(fp, li) for _, _, li, fp in st["cell_tasks"]]
    sc = sr.eval_fold_batched_nulls(
        cell_specs, st["Y_all"], tr, te, st["subj_slices"], all_perms, perm_chunk=22, gcv_dtype=np.float32
    )
    return {"fold_idx": fold_idx, "scores": sc}


def _eval_null_fold_prefix(fold_idx: int) -> dict:
    """Fold-parallel lazy low-rank batched null evaluation (fixed 135-TR prefix, <60 MB RAM/worker)."""
    st = _W
    pref_idx = st["bp_pref_idx"]
    tr, te = st["bp_splits"][fold_idx]
    all_perms = st["bp_perms"] + st["bp_shuf_perms"]
    cell_specs = [(fp, li) for _, _, li, fp in st["cell_tasks"]]
    sc = sr.eval_fold_batched_nulls(
        cell_specs,
        st["Y_all"][pref_idx],
        tr,
        te,
        st["subj_slices"],
        all_perms,
        row_idx=pref_idx,
        perm_chunk=22,
        gcv_dtype=np.float32,
    )
    return {"fold_idx": fold_idx, "scores": sc}


def _eval_half_cell(task: tuple[int, str, int, str]) -> dict:
    """Cell-parallel split-half evaluation reusing K_full once across all 15 4-vs-4 splits."""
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


def _summarize_null_bank(arr: np.ndarray, valid_mask: np.ndarray, label: str) -> dict:
    """Summarize null scores [B, S, M, L] using frozen bias gate max(3*MC_SE, 0.005)."""
    B, S, M, L = arr.shape
    cell_meds = np.nanmedian(arr, axis=1)  # [B, M, L] median across subjects per perm
    # Cell-level mean over B permutations
    vals = arr[:, :, valid_mask]  # [B, S, C_valid]
    flat_means = vals.mean(axis=(0, 1))
    overall_mean = float(vals.mean())
    perm_means = vals.mean(axis=(1, 2))
    mc_se = float(np.std(perm_means, ddof=1) / np.sqrt(B))
    gate_thr = max(3.0 * mc_se, 0.005)
    # Per (perm, cell) median voxel r across subjects, checking |val| > 0.05
    frac_gt_005 = float(np.mean(np.abs(vals) > 0.05))
    max_abs_cell_mean = float(np.max(np.abs(flat_means)))
    max_abs_single = float(np.max(np.abs(vals)))
    # Also distribution of median-across-subjects cell means across perms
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
        "max_abs_cell_mean": max_abs_cell_mean,
        "max_abs_single_subj_cell": max_abs_single,
        "frac_subj_cell_perm_gt_005": frac_gt_005,
        "mean_across_b_of_max_cell_med": float(np.mean(np.nanmax(cell_meds[:, valid_mask], axis=1))),
    }


def verify_sklearn_parity(feats: dict[str, np.ndarray], Y_all: np.ndarray, splits, subj_slices: dict[str, slice]) -> dict:
    checks = []
    cases = [
        ("gpt2", 11, "pooled", slice(None)),
        ("gpt2", 11, "061", subj_slices["061"]),
        ("word-count", 0, "061", subj_slices["061"]),
        ("distilgpt2", 5, "098", subj_slices["098"]),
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
        raise AssertionError(f"Blank2014 RidgeCV parity failed: max_diff={max_diff}")
    return {"max_abs_diff": max_diff, "checks": checks}


def _make_fixed_prefix_block_perms(pref_groups: np.ndarray, n_perms: int, seed: int, shuffle_within: bool = False) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    uniq = sorted(set(pref_groups.tolist()))
    idx_map = {st: np.where(pref_groups == st)[0] for st in uniq}
    perms = []
    for _ in range(n_perms):
        order = rng.permutation(len(uniq))
        p = np.empty(len(pref_groups), dtype=np.int64)
        for dp, sp in enumerate(order):
            dst = idx_map[uniq[dp]]
            src = idx_map[uniq[sp]]
            if shuffle_within:
                src = rng.permutation(src)
            p[dst] = src
        perms.append(p)
    return perms


def _make_within_story_perms(groups: np.ndarray, n_perms: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    uniq = sorted(set(groups.tolist()))
    idx_map = {st: np.where(groups == st)[0] for st in uniq}
    perms = []
    for _ in range(n_perms):
        p = np.arange(len(groups), dtype=np.int64)
        for st in uniq:
            idx = idx_map[st]
            p[idx] = rng.permutation(idx)
        perms.append(p)
    return perms


def _make_balanced_4v4_halves(groups: np.ndarray, n_splits: int = 15, seed: int = 20261223):
    from itertools import combinations

    uniq = sorted(set(groups.tolist()))
    # Deduplicate complement pairs (half_a, half_b)
    all_pairs = []
    seen = set()
    for comb in combinations(uniq, 4):
        key = frozenset(comb)
        comp = frozenset(set(uniq) - key)
        if comp in seen:
            continue
        seen.add(key)
        all_pairs.append(sorted(key))
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(all_pairs), size=min(n_splits, len(all_pairs)), replace=False)
    out = []
    for pi in pick:
        set_a = set(all_pairs[int(pi)])
        ma = np.array([g in set_a for g in groups], dtype=bool)
        out.append((ma, ~ma))
    return out


def _story_jackknife_tau_ci(fold_scores: np.ndarray, trained_idx: list[int]) -> dict:
    """Leave-one-story-out jackknife on median tau-b and top-model margin."""
    S, M, L, K = fold_scores.shape
    out = {}
    for name, idx in (("all_models", list(range(M))), ("trained_only", trained_idx)):
        sub = fold_scores[:, idx, :, :]
        full_mean = sub.mean(axis=3)
        full_loo = ranking.loo_rankings(full_mean)
        full_med_tau = float(np.median(full_loo["tau"]))
        jk_med_taus = []
        jk_top_margins = []
        for k in range(K):
            keep = [j for j in range(K) if j != k]
            jm = sub[:, :, :, keep].mean(axis=3)
            jl = ranking.loo_rankings(jm)
            jk_med_taus.append(float(np.median(jl["tau"])))
            # mean gap between rank 1 and rank 2 across subjects
            sorted_ps = np.sort(jl["person_score"], axis=1)
            jk_top_margins.append(float(np.mean(sorted_ps[:, -1] - sorted_ps[:, -2])))
        jk_arr = np.array(jk_med_taus)
        jk_se = float(np.sqrt((K - 1) / K * np.sum((jk_arr - jk_arr.mean()) ** 2)))
        sorted_full = np.sort(full_loo["person_score"], axis=1)
        out[name] = {
            "full_median_tau": full_med_tau,
            "jk_median_taus": [float(x) for x in jk_arr],
            "jk_se_median_tau": jk_se,
            "jk_ci95_approx": [float(full_med_tau - 1.96 * jk_se), float(full_med_tau + 1.96 * jk_se)],
            "mean_top1_minus_top2_margin": float(np.mean(sorted_full[:, -1] - sorted_full[:, -2])),
            "jk_top1_minus_top2_se": float(np.sqrt((K - 1) / K * np.sum((np.array(jk_top_margins) - np.mean(jk_top_margins)) ** 2))),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description="Blank2014.fROI subject-level ranking extension")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--n-null", type=int, default=100)
    parser.add_argument("--n-within-null", type=int, default=20)
    parser.add_argument("--n-splits", type=int, default=15)
    parser.add_argument("--force-features", action="store_true")
    paths.add_path_args(parser)
    args = parser.parse_args()
    data_dir, _feat_dir, out_dir, hf_home = paths.apply_path_env(args)
    workers = min(4, max(1, args.workers))

    t0 = time.perf_counter()
    nc_path = data_dir / "assy_Blank2014_fROI.nc"
    sha1, sha256 = _sha1_sha256(nc_path)
    if sha1 != EXPECTED_SHA1:
        raise AssertionError(f"Blank2014 SHA-1 mismatch: got {sha1}, expected {EXPECTED_SHA1}")

    data = sr.load_brainscore_assembly_xy(
        nc_path, subject_col="subject_id", group_col="story", stimulus_order_by_group=True
    )
    Y_all = data["Y_all"]
    subjects = data["subjects"]
    subj_slices = data["subj_slices"]
    groups = data["groups"]
    froi_areas = data["neuroid_fROI_area"]
    is_lh = np.array(["_LH_" in x for x in froi_areas], dtype=bool)
    assert Y_all.shape == (1317, 60) and data["n_nan"] == 0
    print(f"[Blank2014] loaded {Y_all.shape}, n_nan={data['n_nan']}, subjects={subjects}, sha1_ok=True", flush=True)

    feat_dir = out_dir / "phase5_features" / "blank2014"
    feats, feat_meta = ensure_features(data, feat_dir, force=args.force_features)

    # Prefix-only mask (TRs where gpt2 cumulative context <= 1024 tokens)
    pfx_mask = np.ones(len(groups), dtype=bool)
    gpt2_meta = feat_meta["models"]["gpt2"]["stories"]
    for st in sorted(set(groups.tolist())):
        idx = np.where(groups == st)[0]
        n_over = gpt2_meta[st]["n_over_1024"]
        if n_over > 0:
            pfx_mask[idx[-n_over:]] = False
    pfx_splits = list(
        GroupKFold(n_splits=UPSTREAM_N_SPLITS, shuffle=True, random_state=UPSTREAM_RANDOM_STATE).split(
            Y_all[pfx_mask], groups=groups[pfx_mask]
        )
    )
    print(f"[Blank2014] prefix-only TRs (<=1024 GPT-2 tokens): {int(pfx_mask.sum())}/{len(groups)}", flush=True)

    splits = list(
        GroupKFold(n_splits=UPSTREAM_N_SPLITS, shuffle=True, random_state=UPSTREAM_RANDOM_STATE).split(Y_all, groups=groups)
    )
    parity = verify_sklearn_parity(feats, Y_all, splits, subj_slices)
    print(f"[Blank2014] sklearn RidgeCV parity verified: max |diff| = {parity['max_abs_diff']:.3e}", flush=True)

    layer_counts = {m: int(feats[m].shape[0]) for m in ALL_MODELS}
    L_max = max(layer_counts.values())
    feat_paths = {m: str(feat_dir / f"{m}.npy") for m in ALL_MODELS}
    trained_idx = [ALL_MODELS.index(m) for m in TRAINED_MODELS]

    bp_pref_idx = sr.make_fixed_prefix_indices(groups, prefix_len=135)
    bp_groups = groups[bp_pref_idx]
    bp_splits = list(
        GroupKFold(n_splits=UPSTREAM_N_SPLITS, shuffle=True, random_state=UPSTREAM_RANDOM_STATE).split(
            Y_all[bp_pref_idx], groups=bp_groups
        )
    )

    rng_c = np.random.default_rng(101)
    rng_u = np.random.default_rng(102)
    circ_perms = [sr.circular_shift_within_story(groups, rng_c, min_shift=MIN_CIRC_SHIFT) for _ in range(args.n_null)]
    unif_perms = [rng_u.permutation(len(groups)) for _ in range(args.n_null)]
    within_perms = _make_within_story_perms(groups, args.n_within_null, seed=105)
    bp_perms = _make_fixed_prefix_block_perms(bp_groups, args.n_null, seed=103, shuffle_within=False)
    bp_shuf_perms = _make_fixed_prefix_block_perms(bp_groups, args.n_null, seed=104, shuffle_within=True)

    wstate = {
        "Y_all": Y_all,
        "subjects": subjects,
        "subj_slices": subj_slices,
        "groups": groups,
        "is_lh": is_lh,
        "splits": splits,
        "pfx_mask": pfx_mask,
        "pfx_splits": pfx_splits,
        "bp_pref_idx": bp_pref_idx,
        "bp_splits": bp_splits,
        "circ_perms": circ_perms,
        "unif_perms": unif_perms,
        "within_perms": within_perms,
        "bp_perms": bp_perms,
        "bp_shuf_perms": bp_shuf_perms,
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

    pooled_raw = np.full((M, L_max), np.nan)
    pooled_subj = np.full((S, M, L_max), np.nan)
    pooled_neuroid = np.full((M, L_max, Y_all.shape[1]), np.nan)
    per_subj = np.full((S, M, L_max), np.nan)
    per_subj_folds = np.full((S, M, L_max, UPSTREAM_N_SPLITS), np.nan)
    per_subj_neuroid = np.full((M, L_max, Y_all.shape[1]), np.nan)
    lh_subj = np.full((S, M, L_max), np.nan)
    rh_subj = np.full((S, M, L_max), np.nan)
    pfx_subj = np.full((S, M, L_max), np.nan)
    fe_subj = np.full((S, M, L_max), np.nan)

    if stage1_ckpt.exists() and not args.force_features:
        print(f"[Blank2014] Stage 1: loaded checkpoint {stage1_ckpt}", flush=True)
        z = np.load(stage1_ckpt)
        pooled_raw = z["pooled_raw"]
        pooled_subj = z["pooled_subj"]
        pooled_neuroid = z["pooled_neuroid"]
        per_subj = z["per_subj"]
        per_subj_folds = z["per_subj_folds"]
        per_subj_neuroid = z["per_subj_neuroid"]
        lh_subj = z["lh_subj"]
        rh_subj = z["rh_subj"]
        pfx_subj = z["pfx_subj"]
        fe_subj = z["fe_subj"]
    else:
        print(f"[Blank2014] Stage 1: scoring {len(cell_tasks)} cells across {workers} workers...", flush=True)
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(wstate,)) as ex:
            for done_i, fut in enumerate(as_completed([ex.submit(_eval_real_cell, t) for t in cell_tasks]), 1):
                r = fut.result()
                mi, li = r["mi"], r["li"]
                pooled_raw[mi, li] = r["pooled_raw"]
                pooled_subj[:, mi, li] = r["pooled_subj_medians"]
                pooled_neuroid[mi, li] = r["pooled_neuroid_r"]
                per_subj[:, mi, li] = r["per_subj_scores"]
                per_subj_folds[:, mi, li, :] = r["per_subj_fold_medians"]
                for si, s in enumerate(subjects):
                    per_subj_neuroid[mi, li, subj_slices[s]] = r["per_subj_neuroid_r"][s]
                lh_subj[:, mi, li] = r["lh_scores"]
                rh_subj[:, mi, li] = r["rh_scores"]
                pfx_subj[:, mi, li] = r["pfx_per_subj"]
                fe_subj[:, mi, li] = r["fe_per_subj"]
                if done_i % 20 == 0 or done_i == len(cell_tasks):
                    print(f"  stage1 cells {done_i}/{len(cell_tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)
        np.savez_compressed(
            stage1_ckpt,
            pooled_raw=pooled_raw,
            pooled_subj=pooled_subj,
            pooled_neuroid=pooled_neuroid,
            per_subj=per_subj,
            per_subj_folds=per_subj_folds,
            per_subj_neuroid=per_subj_neuroid,
            lh_subj=lh_subj,
            rh_subj=rh_subj,
            pfx_subj=pfx_subj,
            fe_subj=fe_subj,
        )
        print(f"  saved Stage 1 checkpoint {stage1_ckpt}", flush=True)

    # Stage 2: Fold-parallel lazy low-rank batched nulls with per-fold checkpoints
    wstate["cell_tasks"] = cell_tasks
    n_full_p = args.n_null * 2 + args.n_within_null
    full_null_sum = np.zeros((n_full_p, S, len(cell_tasks)), dtype=np.float64)
    todo_full = []
    for fi in range(len(splits)):
        fp_ckpt = ckpt_dir / f"null_full_fold_{fi}.npy"
        if fp_ckpt.exists() and not args.force_features:
            full_null_sum += np.load(fp_ckpt)
        else:
            todo_full.append(fi)
    print(f"[Blank2014] Stage 2a: full-length nulls ({len(todo_full)}/{len(splits)} folds to run, circ B={args.n_null}, unif B={args.n_null}, within B={args.n_within_null})...", flush=True)
    if todo_full:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(wstate,)) as ex:
            for done_i, fut in enumerate(as_completed([ex.submit(_eval_null_fold_full, fi) for fi in todo_full]), 1):
                res = fut.result()
                fi = res["fold_idx"]
                np.save(ckpt_dir / f"null_full_fold_{fi}.npy", res["scores"])
                full_null_sum += res["scores"]
                print(f"  full null fold {fi} saved ({done_i}/{len(todo_full)}, {time.perf_counter() - t0:.1f}s)", flush=True)
    full_null_all = full_null_sum / len(splits)

    null_circ = np.full((args.n_null, S, M, L_max), np.nan)
    null_unif = np.full((args.n_null, S, M, L_max), np.nan)
    null_within = np.full((args.n_within_null, S, M, L_max), np.nan)
    nc = args.n_null
    for ci, (mi, _m, li, _fp) in enumerate(cell_tasks):
        null_circ[:, :, mi, li] = full_null_all[:nc, :, ci]
        null_unif[:, :, mi, li] = full_null_all[nc : 2 * nc, :, ci]
        null_within[:, :, mi, li] = full_null_all[2 * nc :, :, ci]

    n_pref_p = args.n_null * 2
    pref_null_sum = np.zeros((n_pref_p, S, len(cell_tasks)), dtype=np.float64)
    todo_pref = []
    for fi in range(len(bp_splits)):
        fp_ckpt = ckpt_dir / f"null_pref_fold_{fi}.npy"
        if fp_ckpt.exists() and not args.force_features:
            pref_null_sum += np.load(fp_ckpt)
        else:
            todo_pref.append(fi)
    print(f"[Blank2014] Stage 2b: fixed-prefix (135 TRs) block nulls ({len(todo_pref)}/{len(bp_splits)} folds to run, block B={args.n_null}, block_shuf B={args.n_null})...", flush=True)
    if todo_pref:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(wstate,)) as ex:
            for done_i, fut in enumerate(as_completed([ex.submit(_eval_null_fold_prefix, fi) for fi in todo_pref]), 1):
                res = fut.result()
                fi = res["fold_idx"]
                np.save(ckpt_dir / f"null_pref_fold_{fi}.npy", res["scores"])
                pref_null_sum += res["scores"]
                print(f"  prefix null fold {fi} saved ({done_i}/{len(todo_pref)}, {time.perf_counter() - t0:.1f}s)", flush=True)
    pref_null_all = pref_null_sum / len(bp_splits)

    null_bp = np.full((args.n_null, S, M, L_max), np.nan)
    null_bpshuf = np.full((args.n_null, S, M, L_max), np.nan)
    for ci, (mi, _m, li, _fp) in enumerate(cell_tasks):
        null_bp[:, :, mi, li] = pref_null_all[:nc, :, ci]
        null_bpshuf[:, :, mi, li] = pref_null_all[nc:, :, ci]

    # Stage 3: 15 balanced 4-vs-4 independent story split-halves (cell-parallel K_full reuse + checkpoint)
    stage3_ckpt = ckpt_dir / "stage3_halves.npz"
    if stage3_ckpt.exists() and not args.force_features:
        print(f"[Blank2014] Stage 3: loaded checkpoint {stage3_ckpt}", flush=True)
        z3 = np.load(stage3_ckpt)
        sa, sb = z3["sa"], z3["sb"]
    else:
        halves = _make_balanced_4v4_halves(groups, n_splits=args.n_splits, seed=20261223)
        half_splits_meta = []
        for ma, mb in halves:
            idx_a = np.where(ma)[0]
            idx_b = np.where(mb)[0]
            sp_a = list(GroupKFold(n_splits=4, shuffle=True, random_state=UPSTREAM_RANDOM_STATE).split(idx_a, groups=groups[idx_a]))
            sp_b = list(GroupKFold(n_splits=4, shuffle=True, random_state=UPSTREAM_RANDOM_STATE).split(idx_b, groups=groups[idx_b]))
            half_splits_meta.append((idx_a, sp_a, idx_b, sp_b))
        wstate["half_splits_meta"] = half_splits_meta

        sa = np.full((len(halves), S, M, L_max), np.nan)
        sb = np.full((len(halves), S, M, L_max), np.nan)
        print(f"[Blank2014] Stage 3: R={len(halves)} independent 4-vs-4 story split-halves (cell-parallel)...", flush=True)
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(wstate,)) as ex:
            for done_i, fut in enumerate(as_completed([ex.submit(_eval_half_cell, t) for t in cell_tasks]), 1):
                res = fut.result()
                sa[:, :, res["mi"], res["li"]] = res["a"]
                sb[:, :, res["mi"], res["li"]] = res["b"]
                if done_i % 20 == 0 or done_i == len(cell_tasks):
                    print(f"  split-half cells {done_i}/{len(cell_tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)
        np.savez_compressed(stage3_ckpt, sa=sa, sb=sb)
        print(f"  saved Stage 3 checkpoint {stage3_ckpt}", flush=True)

    # Audits
    rep_per_subj = sr.audit_subject_panel(
        per_subj, subjects, ALL_MODELS, trained_indices=trained_idx, fold_scores=per_subj_folds, n_tau_null=2000, seed=0
    )
    rep_pooled_subj = sr.audit_subject_panel(
        pooled_subj, subjects, ALL_MODELS, trained_indices=trained_idx, n_tau_null=2000, seed=10
    )
    rep_lh = sr.audit_subject_panel(lh_subj, subjects, ALL_MODELS, trained_indices=trained_idx, n_tau_null=2000, seed=20)
    rep_rh = sr.audit_subject_panel(rh_subj, subjects, ALL_MODELS, trained_indices=trained_idx, n_tau_null=2000, seed=30)
    rep_pfx = sr.audit_subject_panel(pfx_subj, subjects, ALL_MODELS, trained_indices=trained_idx, n_tau_null=2000, seed=40)
    rep_fe = sr.audit_subject_panel(fe_subj, subjects, ALL_MODELS, trained_indices=trained_idx, n_tau_null=2000, seed=50)

    split_half = sr.split_half_tau_summary(sa, sb, trained_indices=trained_idx, fixed_layers=rep_per_subj.all_models_loo["layer"])
    jk = _story_jackknife_tau_ci(per_subj_folds, trained_idx)

    # Per-fROI (12 fROIs) across subjects summary at committed/best layers
    uniq_frois = sorted(set(froi_areas.tolist()))
    froi_scores = np.full((len(uniq_frois), M, L_max), np.nan)
    for fi, fn in enumerate(uniq_frois):
        cols = np.where(froi_areas == fn)[0]
        froi_scores[fi] = np.nanmedian(per_subj_neuroid[:, :, cols], axis=2)
    froi_loo_tr = ranking.loo_rankings(froi_scores[:, trained_idx, :])

    # Aggregation delta at best pooled layer per model
    agg_summary = {}
    for mi, m in enumerate(ALL_MODELS):
        best_l = int(np.nanargmax(pooled_raw[mi, : layer_counts[m]]))
        d_m = sr.compute_aggregation_delta(pooled_neuroid[mi, best_l], data["subj_vec"], agg="median")
        agg_summary[m] = {
            "best_pooled_layer": best_l,
            "pooled_raw": float(pooled_raw[mi, best_l]),
            "equal_person_mean": float(d_m["equal_person_mean"]),
            "equal_person_median": float(d_m["equal_person_median"]),
            "delta_pooled_minus_equal_mean": float(d_m["delta_pooled_minus_equal_mean"]),
            "per_subject_pooled_alpha": [float(pooled_subj[si, mi, best_l]) for si in range(S)],
            "per_subject_own_alpha": [float(per_subj[si, mi, best_l]) for si in range(S)],
        }

    # Committed GPT layer summary
    committed = {}
    for m, li in COMMITTED_GPT_LAYERS.items():
        mi = ALL_MODELS.index(m)
        committed[m] = {
            "layer_idx": li,
            "pooled_raw": float(pooled_raw[mi, li]),
            "equal_person_mean_pooled_alpha": float(np.mean(pooled_subj[:, mi, li])),
            "equal_person_mean_own_alpha": float(np.mean(per_subj[:, mi, li])),
            "per_subject_own_alpha": {subjects[si]: float(per_subj[si, mi, li]) for si in range(S)},
        }

    null_summary = {
        "circular_shift_within_story": _summarize_null_bank(null_circ, valid_mask, "circular_shift_within_story"),
        "uniform_row_perm": _summarize_null_bank(null_unif, valid_mask, "uniform_row_perm"),
        "block_perm_fixed_prefix_135": _summarize_null_bank(null_bp, valid_mask, "block_perm_fixed_prefix_135"),
        "block_perm_shuffled_within_135": _summarize_null_bank(null_bpshuf, valid_mask, "block_perm_shuffled_within_135"),
        "within_story_perm": _summarize_null_bank(null_within, valid_mask, "within_story_perm"),
    }

    # Save exports outside repo
    exp_dir = out_dir / "exports"
    exp_dir.mkdir(parents=True, exist_ok=True)
    gz_path = exp_dir / "blank2014_per_neuroid.csv.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "layer_idx", "subject_id", "fROI_area", "pooled_alpha_r", "per_subject_alpha_r"])
        for mi, m in enumerate(ALL_MODELS):
            for li in range(layer_counts[m]):
                for vi in range(Y_all.shape[1]):
                    w.writerow([
                        m, li, data["subj_vec"][vi], froi_areas[vi],
                        f"{pooled_neuroid[mi, li, vi]:.6f}", f"{per_subj_neuroid[mi, li, vi]:.6f}",
                    ])

    # Save compact committed results in repo
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "blank2014_per_subject.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "is_trained", "layer_idx", "subject_id", "per_subject_alpha_r", "pooled_alpha_r", "lh_r", "rh_r", "prefix_only_r", "fast_encode_std_r"])
        for mi, m in enumerate(ALL_MODELS):
            is_tr = int(m in TRAINED_MODELS)
            for li in range(layer_counts[m]):
                for si, s in enumerate(subjects):
                    w.writerow([
                        m, is_tr, li, s,
                        f"{per_subj[si, mi, li]:.6f}", f"{pooled_subj[si, mi, li]:.6f}",
                        f"{lh_subj[si, mi, li]:.6f}", f"{rh_subj[si, mi, li]:.6f}",
                        f"{pfx_subj[si, mi, li]:.6f}", f"{fe_subj[si, mi, li]:.6f}",
                    ])

    out_json = {
        "benchmark": "Blank2014.fROI",
        "upstream_repo_sha": "2ec4603e236a8ee5f9c63bdbce8634706831b550",
        "upstream_license": "MIT",
        "data_file": "assy_Blank2014_fROI.nc",
        "data_sha1": sha1,
        "data_sha256": sha256,
        "shape": list(Y_all.shape),
        "n_nan": data["n_nan"],
        "subjects": subjects,
        "fROI_areas": uniq_frois,
        "n_stories": len(set(groups.tolist())),
        "overlap_with_pereira2018": 0,
        "ceiling_note": "Official Blank2014 ExtrapolationCeiling file not present locally; raw Pearson r scores reported without ceiling normalization.",
        "sklearn_ridge_cv_parity": parity,
        "null_gcv_blas_precision": "float32_lowrank_Ur_with_float64_eigh_and_float64_pred_corr",
        "feature_extraction_meta": {m: {k: v for k, v in v.items() if k != "layer_names"} for m, v in feat_meta["models"].items()},
        "per_subject_alpha_audit": rep_per_subj.to_summary_dict(),
        "pooled_alpha_subject_audit": rep_pooled_subj.to_summary_dict(),
        "lh_froi_audit": rep_lh.to_summary_dict(),
        "rh_froi_audit": rep_rh.to_summary_dict(),
        "prefix_only_1024_audit": rep_pfx.to_summary_dict(),
        "fast_encode_standardized_audit": rep_fe.to_summary_dict(),
        "per_froi_trained7_median_tau": float(np.median(froi_loo_tr["tau"])),
        "per_froi_trained7_taus": {uniq_frois[i]: float(froi_loo_tr["tau"][i]) for i in range(len(uniq_frois))},
        "split_half_4v4_independent": split_half,
        "story_jackknife": jk,
        "aggregation_delta_by_model": agg_summary,
        "committed_gpt_layers": committed,
        "null_controls": null_summary,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "hf_home_resolved": str(hf_home.name),
    }
    json_path = RESULTS_DIR / "blank2014_results.json"
    json_path.write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    # Concise console summary
    t7 = rep_per_subj.trained_only_tau_null
    a14 = rep_per_subj.all_models_tau_null
    sh7 = split_half["trained_only"]["independent_half_loo_layers"]
    reg7 = rep_per_subj.nested_oos_regret["trained_only"]
    print(f"\n=== Blank2014 DONE ({out_json['runtime_seconds']}s) ===")
    print(f"  per_subject_alpha trained7 median tau-b={t7['observed_median_tau']:+.3f} (null p95={t7['null_p95']:+.3f}, p={t7['p_value_ge']:.4f})")
    print(f"  per_subject_alpha all14    median tau-b={a14['observed_median_tau']:+.3f} (null p95={a14['null_p95']:+.3f}, p={a14['p_value_ge']:.4f})")
    print(f"  prefix-only (<=1024) tr7   median tau-b={rep_pfx.trained_only_tau_null['observed_median_tau']:+.3f}")
    print(f"  fast_encode std      tr7   median tau-b={rep_fe.trained_only_tau_null['observed_median_tau']:+.3f}")
    print(f"  4v4 split-half tr7: within={sh7['overall_median_of_subject_within_tau']:+.3f} vs between={sh7['overall_median_of_subject_between_tau']:+.3f}")
    print(f"  OOS regret tr7 model-only: {reg7['group_mean_regret_model_only']:+.5f} (naive={reg7['group_mean_naive_model']:+.5f})")
    for k, nv in null_summary.items():
        print(f"  NULL {k:32s}: mean={nv['overall_mean']:+.5f} p95={nv['overall_p95']:+.4f} gt.05={nv['frac_subj_cell_perm_gt_005']:.3f} gate={nv['passes_bias_gate']}")
    print(f"  Wrote {json_path}, {csv_path}, {gz_path}")


if __name__ == "__main__":
    main()
