# Phase 1 Audit Report: Pereira 2018 Per-Person vs Leave-One-Out Model Rankings

**Audit scope:** Independent Phase 1 verification of dataset structure, cached features, ridge regression and preprocessing mathematics, exact Dec 11 reproduction, upstream `brain-score/language` differences, and `README.md` vs `PREREG.md` / `ranking.py` semantics.  
**Worktree:** `C:\claude_scratch\work\pereira\stillhere-audit` (branch `pereira-audit-v2`)  
**Machine-readable artifacts:** [`pereira/audit_v2/results/phase1_audit.json`](results/phase1_audit.json)

---

## 1. Environment, Commits, Data, and Model Provenance

### 1.1 Git Commits and Branch State
- **Frozen Phase 2/3 protocol commit (`pereira-audit-v2`):** `a2a8dbd61a19047d92b6d82e6b9f355c4011940d` (`pereira/audit_v2: freeze follow-up protocol, SVD-cached engine, and 10 synthetic/adversarial tests`)
- **Base results branch (`origin/pereira-per-person-ranking`):** `87efc7492bfb2e66bbf81cde645b550e46fd598a` (`pereira: extra null seeds, correct the share of null cells above 0.05`)
- **Local `pereira-per-person-ranking` branch:** `c1ffd3ab995d614388cfdd2548671a4d417f2c78` (verified `git diff --stat 87efc74 c1ffd3a` is empty; identical tree to `87efc74`)
- **Repository `main`:** `21eb426bd1cb218901f47b98ab838169b1c388bd`

### 1.2 Runtime and Dependency Versions
- **OS / Hardware:** `Windows-11-10.0.26300-SP0`, `16` logical CPUs
- **Python:** `3.12.10` (`C:\claude_scratch\work\pereira\venv-win\Scripts\python.exe`)
- **Core packages (full freeze in [`env_freeze.txt`](env_freeze.txt)):**
  - `numpy==2.2.6`
  - `scipy==1.18.1`
  - `scikit-learn==1.9.1`
  - `xarray==2026.12.0`
  - `torch==2.15.0+cpu` (`cuda: False`)
  - `transformers==5.27.1`
  - `huggingface-hub==2.7.0`
  - `matplotlib==3.11.2`
  - `pytest==9.2.0`

### 1.3 Dataset File Verification
- **Path:** `C:\claude_scratch\work\pereira\data\assy_Pereira2018_language.nc`
- **Size:** `35,604,141` bytes
- **SHA-1:** `f8434b4022f5b2c862f0ff2854d5b3f5f2a7fb96`
- **SHA-256:** `9e4d695a8446485920a108b3681cdf0d9bf7bb55780d32d367d68542363629f8`
- **Dimensions / dtype:** `presentation=627`, `neuroid=13553`, `data` dtype `float64`

### 1.4 Hugging Face Snapshot SHAs and Windows Symlink Note
From `C:\claude_scratch\work\pereira\hf\hub\models--*\refs\main`:

| Model | Snapshot Revision SHA | Snapshot Files |
| --- | --- | --- |
| `bert-base-uncased` | `86b5e0934494bd15c9632b12f734a8a67f723594` | 5 (`IntxLNK\x01`) |
| `distilgpt2` | `2290a62682d06624634c1f46a6ad5be0f47f38aa` | 6 (`IntxLNK\x01`) |
| `gpt2` | `607a30d783dfa663caf39e06633721c8d4cfcd7e` | 6 (`IntxLNK\x01`) |
| `gpt2-medium` | `6dcaa7a952f72f9298047fd5137cd6e4f05f41da` | 6 (`IntxLNK\x01`) |
| `gpt2-large` | `32b71b12589c2f8d625668d2335a01cac3249519` | 6 (`IntxLNK\x01`) |
| `roberta-base` | `e2da8e2f811d1448a5b465c236feacd80ffbac7b` | 6 (`IntxLNK\x01`) |
| `roberta-large` | `722cf37b1afa9454edce342e7895e588b6ff1d59` | 6 (`IntxLNK\x01`) |

**Environment caveat found on Windows:** The HF cache in `C:\claude_scratch\work\pereira\hf\hub\` was originally populated under Linux `ntfs-3g`, so every file in `snapshots/<rev>/` (and `blobs/248dfc...` for `gpt2/model.safetensors`, a 2-hop link) is an `IntxLNK\x01` UTF-16LE symlink file rather than a native Windows reparse point. Direct `AutoTokenizer.from_pretrained("gpt2")` fails on Windows with `JSONDecodeError` on `config.json`. To run offline CPU feature extraction without modifying `C:\claude_scratch\work\pereira\hf`, `phase1_audit.py` resolves `IntxLNK\x01` symlinks read-only into a temporary directory during the `gpt2` check and cleans it up afterwards. Any Phase 3 Windows CPU extraction script will need the same read-only `IntxLNK\x01` resolution.

---

## 2. Exact Dataset and Feature Structure

### 2.1 Experiment Structure and Overlap
- **243sentences:**
  - `N = 243` unique sentences across `24` stories (`n_stories = 24`, `n_passages = 24`, `n_passage_categories = 24`; `story == passage_label == passage_category`).
  - Story sizes: `{9: 1 ("243sentences.taste"), 10: 19, 11: 4 ("beekeeping", "bone_fracture", "opera", "rock_climbing")}`.
  - Kept subjects (`6`): `018`, `215`, `288`, `289`, `296`, `426` (`1316..1357` finite neuroids out of `1337..1358` total; `0` zero-variance voxels). The remaining `4` subjects (`199`, `343`, `366`, `407`) have `0` finite neuroids (`1358` NaN). The `ok.sum() >= 50` filter drops **zero** partial subjects.
  - Word count stats: `min=5`, `median=13.0`, `max=20`, `mean=13.140`, `sd=2.917`; `R^2` explained by `story` (and `passage`): `0.15298` (`15.30%`).
- **384sentences:**
  - `N = 384` unique sentences across `24` stories (every story has exact size `16`) and `96` passages (every passage has exact size `4`), `24` passage categories.
  - Kept subjects (`9`): `018`, `199`, `288`, `289`, `296`, `343`, `366`, `407`, `426` (`1323..1358` finite neuroids; `018` has `18` zero-variance voxels, all others have `0`). Subject `215` has `0` finite neuroids (`1358` NaN). `ok.sum() >= 50` drops **zero** partial subjects.
  - Word count stats: `min=7`, `median=12.0`, `max=19`, `mean=11.815`, `sd=2.088`; `R^2` explained by `story`: `0.13632` (`13.63%`); `R^2` explained by `passage`: `0.51057` (`51.06%`).
- **Subject overlap:** **5 of 6** `243sentences` subjects (`018`, `288`, `289`, `296`, `426`) also appear in `384sentences`. Subject `215` is in `243sentences` only; subjects `199`, `343`, `366`, `407` are in `384sentences` only. Thus `384sentences` is secondary and NOT independent of `243sentences`.

### 2.2 Per-Subject Voxel Correlation, PCA, and Effective Rank

| Experiment | Subject | Finite / Total | Zero-Var Voxels | Top-1 Var Ratio | Top-5 Var Ratio | Effective Rank | Mean Pairwise Voxel r | Median Pairwise Voxel r | `|r(PC1, word_count)|` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 243sentences | 018 | 1316 / 1358 | 0 | 0.4015 | 0.5922 | 5.690 | 0.3806 | 0.3858 | 0.1129 |
| 243sentences | 215 | 1358 / 1358 | 0 | 0.4882 | 0.6445 | 4.029 | 0.4750 | 0.4759 | 0.1279 |
| 243sentences | 288 | 1329 / 1352 | 0 | 0.3331 | 0.5811 | 7.484 | 0.2932 | 0.2848 | 0.1882 |
| 243sentences | 289 | 1346 / 1358 | 0 | 0.4354 | 0.6289 | 4.922 | 0.4202 | 0.4147 | 0.2905 |
| 243sentences | 296 | 1325 / 1337 | 0 | 0.3588 | 0.6150 | 6.642 | 0.3391 | 0.3384 | 0.1587 |
| 243sentences | 426 | 1357 / 1358 | 0 | 0.4598 | 0.6918 | 4.304 | 0.4432 | 0.4445 | 0.4165 |
| 384sentences | 018 | 1358 / 1358 | 18 | 0.4231 | 0.5931 | 5.243 | 0.4069 | 0.4079 | 0.1640 |
| 384sentences | 199 | 1358 / 1358 | 0 | 0.3409 | 0.5158 | 7.778 | 0.3201 | 0.3096 | 0.0171 |
| 384sentences | 288 | 1341 / 1352 | 0 | 0.2896 | 0.5440 | 9.296 | 0.2586 | 0.2403 | 0.0240 |
| 384sentences | 289 | 1356 / 1358 | 0 | 0.4250 | 0.6275 | 5.130 | 0.4101 | 0.4002 | 0.0105 |
| 384sentences | 296 | 1323 / 1337 | 0 | 0.3736 | 0.6061 | 6.352 | 0.3517 | 0.3551 | 0.0035 |
| 384sentences | 343 | 1355 / 1358 | 0 | 0.5292 | 0.6888 | 3.452 | 0.5139 | 0.5176 | 0.0279 |
| 384sentences | 366 | 1355 / 1358 | 0 | 0.5151 | 0.6780 | 3.625 | 0.5004 | 0.5044 | 0.0043 |
| 384sentences | 407 | 1352 / 1358 | 0 | 0.4692 | 0.6521 | 4.308 | 0.4517 | 0.4540 | 0.0727 |
| 384sentences | 426 | 1357 / 1358 | 0 | 0.4501 | 0.6987 | 4.412 | 0.4374 | 0.4396 | 0.0524 |

Every subject's `1316..1358` language-network voxels are strongly correlated (`mean_r` `0.259..0.514`, effective rank `3.45..9.30` vs `1300+` nominal voxels). This low effective dimensionality explains why null variance across permutations is much wider than `1300` independent voxels would suggest (investigated directly in Phase 2).

### 2.3 Cached Features and Fresh CPU Extraction Check
- Across all 10 models (`148` total layers) in both `243sentences` and `384sentences`, cached `.npy` arrays (`float32`) are 100% finite, have `0` zero-variance columns in any layer, match `.sentences.txt` in exact sentence order against `assy_Pereira2018_language.nc`, and have identical SHA-256 digests between `C:\claude_scratch\work\pereira\out\` and `C:\claude_scratch\work\pereira\out_audit\repro_dec11\`.
- Fresh CPU extraction (`HF_HUB_OFFLINE=1`, `243sentences`) vs Dec 11 cached `.npy`:
  - `word-count` (`(1, 243, 1)`): `shape_match=true`, `max_abs_diff = 0.0`, `mean_abs_diff = 0.0`.
  - `gpt2` (`(13, 243, 768)`): `shape_match=true`, `max_abs_diff = 1.2207e-4` (`0.0001220703125`), `mean_abs_diff = 1.2113e-6`. Relative to `max(|gpt2|) = 305.036`, the maximum difference is `4.00e-7` (standard float32 GPU vs CPU matmul precision).

---

## 3. Dec 11 Reproduction and Existing Test Suites

### 3.1 Unit and Adversarial Tests
- `pereira/test_encode.py` + `pereira/test_ranking.py`: `13 passed in 11.26s` (`C:\claude_scratch\work\pereira\out_audit\logs\existing_pereira_tests.log`).
- `pereira/audit_v2/test_audit_v2.py`: `10 passed in 18.11s` (`C:\claude_scratch\work\pereira\out_audit\logs\test_audit_v2.log`).

### 3.2 Full Reproduction Diffs vs Committed `pereira/results/`
Both experiments were reproduced into `C:\claude_scratch\work\pereira\out_audit\repro_dec11\`:
- `243sentences` ran end-to-end with unmodified `pereira/run.py` (`main` and `--shuffle-null`) and `pereira/plot.py`.
- `384sentences` was reproduced via [`repro_384_fast.py`](repro_384_fast.py) (`ProcessPoolExecutor(max_workers=3)` with `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `595.9s`), gated by 20 spot-checks across all 9 subjects and 10 models against unmodified `encode.subject_score` (`max |diff| = 2.220e-16`, `< 1e-12`), plus `pereira/plot.py` for `ranking.png`.

| Metric / Check | 243sentences (unmodified `run.py`) | 384sentences (`repro_384_fast.py`) |
| --- | --- | --- |
| `scores.npy` max `|diff|` | `8.257e-16` | `6.613e-15` |
| `shuffle_null.npy` max `|diff|` | `2.261e-15` | `2.554e-15` |
| `tau` max `|diff|` | `0.0` | `0.0` |
| `median_tau` diff | `0.0` (`0.200000`) | `0.0` (`0.555556`) |
| `null_median_tau_p95` diff | `0.0` (`0.200000`) | `0.0` (`0.200000`) |
| `layer` exact match | `true` | `true` |
| `person_rank` exact match | `true` | `true` |
| `group_rank` exact match | `true` | `true` |
| `pair_agreement` exact match | `true` | `true` |
| Layer / person-score / group-score ties | `0 / 0 / 0` | `0 / 0 / 0` |

### 3.3 Partial Unmodified `run.py` Log Checks
Before full completion (for `243`) and alongside `repro_384_fast.py` (for `384`), unmodified `pereira/run.py` stdout logs in `C:\claude_scratch\work\pereira\out_audit\logs\` matched `pereira/results/` at 3-decimal print precision on every logged cell:
- `repro_243_main.log`: `60 / 60` subject-model cells logged, `max |logged_3dp - round(ref, 3)| = 0.0`.
- `repro_243_null.log`: `60 / 60` subject-model cells logged, `max |logged_3dp - round(ref, 3)| = 0.0`.
- `repro_384_main.log`: `20 / 90` subject-model cells logged (`018`, `199`), `max |logged_3dp - round(ref, 3)| = 0.0`.
- `repro_384_null.log`: `21 / 90` subject-model cells logged (`018`, `199`, `288 gpt2`), `max |logged_3dp - round(ref, 3)| = 0.0`.

---

## 4. Independent `sklearn` Verification and Double-Standardization Audit

- **Synthetic ridge checks (`encode.py` vs `sklearn.preprocessing.StandardScaler` + `sklearn.linear_model.Ridge(fit_intercept=True, solver="svd")`):**
  - `d < n` (`n=100, d=20, v=15`): `max_pred_diff = 4.441e-16`, `score_diff = 0.0`.
  - `d > n` (`n=80, d=150, v=15`): `max_pred_diff = 1.776e-15`, `score_diff = 0.0`.
- **Real-data `sklearn` checks (`243sentences`, subjects `018` and `426`, models `gpt2` L0/L1/L8, `static-wte` L0, `word-count` L0; 10 slices):**
  - `max_real_sklearn_abs_diff = 5.551e-17` (well below the `< 1e-10` acceptance threshold).
- **Double-standardization scan (`encode.py:58-62`):**
  - `encode.subject_score` standardizes `X[tr]`/`X[te]` on the outer fold (`Xtr, Xte = _standardize(...)`) and then calls `_standardize(Xtr[itr], Xtr[ite])` inside the inner 4-fold loop rather than `_standardize(X[tr][itr], X[tr][ite])`.
  - Scanning all `148` model layers across all `5` outer folds and `4` inner folds in both `243sentences` and `384sentences` found **zero** columns with `sd < 1e-6` (`zero_var_fold_cols` empty in both experiments).
  - Direct numerical comparison against single-standardization (`_standardize(X[tr][itr], X[tr][ite])`) across `21` representative layers spanning all `10` models on `243sentences` subject `018` yielded `max_abs_diff = 0.0`. Because all columns have `sd >= 1e-6 >> 1e-8`, scaling each column by `1 / sd_outer` before inner standardization cancels out identically (`((x / s_out - m_in/s_out) / (s_in/s_out)) == (x - m_in) / s_in`).

---

## 5. Upstream `brain-score/language` vs Local `pereira/` Comparison

| Dimension | Upstream `brain-score/language` | Local `pereira/` (Dec 11 PREREG) |
| --- | --- | --- |
| Benchmark IDs | `Pereira2018.243sentences-linear`, `Pereira2018.384sentences-linear` (packaged assembly `Pereira2018.language`) | Same packaged assembly (`assy_Pereira2018_language.nc`), split by `experiment` coordinate (`243sentences`, `384sentences`) |
| Stimulus context | Cumulative passage context (`prepare_context`: prior sentences in the same passage prepended) | Single sentence in isolation, no preceding context (`features.py:27-35`, `PREREG.md` sec 3) |
| Layer extraction | `HuggingfaceSubject` hooks transformer block outputs before `ln_f` (causal LMs only) | `output_hidden_states=True` (embedding layer 0 + all transformer layers; last token for GPT-2/distilgpt2, mean over `[1:-1]` non-special tokens for BERT/RoBERTa) |
| Voxel filter | Packaged `Pereira2018.language` language-network ROIs; non-finite/per-subject handling in metric/benchmark | Per subject, keep voxels finite on all experiment rows (`ok = np.isfinite(x).all(axis=0)`), require `ok.sum() >= 50` (drops 0 partial subjects) |
| Outer CV split | `GroupKFold(n_splits=10, shuffle=True, random_state=1234)` on `story` | `GroupKFold(n_splits=5)` (deterministic, no shuffle) on `story` |
| Regression & penalty | `RidgeGCVTorch` / `RidgeCV(alphas=np.logspace(-3, 3, 7), fit_intercept=True)` without `X` standardization; pooled alpha across all subjects' voxels | Per-subject standardized `X` (`_standardize`), inner `GroupKFold(n_splits=4)` maximizing mean voxel `R^2` over `alphas = 10^0 .. 10^6` (7 values) |
| Correlation stability | Batched Pearson `r` with `+1e-8` denominator regularization | `_pearson_cols`: if `den < 1e-12` (constant prediction), `r = 0.0` (`PREREG.md` sec 10) |
| Aggregation & ceiling | Pooled median across all subjects' neuroids, normalized by benchmark ceiling | Equal-person weighting (`ranking.py`): per-subject mean over 5 outer folds of median-over-voxels raw Pearson `r`; no ceiling normalization |

---

## 6. Resolution of Ambiguous `pereira/README.md` Wording

Lines 8-9 of [`pereira/README.md`](../README.md#L8-L9) read:
- **Line 8:** `"Score for a person and model and layer: ridge regression from features to voxels, 5 outer folds grouped by story, alpha chosen by an inner grouped 4-fold, score = the mean over folds of the median over voxels of the Pearson r. Each person's score for a model is its best layer."`
- **Line 9:** `"Agreement for a person: Kendall's tau-b between that person's ten model scores and the mean score of all other people, with the same best-layer rule applied inside the group (leave one person out)."`

Read in isolation, Line 8 ("Each person's score for a model is its best layer") can be misread as `person_score[s, m] = max_l scores[s, m, l]` (person `s` selecting their own best layer). In addition, `pereira/run.py:24` prints `np.nanmax(scores[si, mi])` to stdout during execution (for example, `018 roberta-large best layer r=0.216` on `243sentences`), which differs from `result.json` `person_score[0][5] = 0.144464`.

The governing specification and executed implementation resolve this unambiguously:
1. **`pereira/PREREG.md` Section 5 (lines 41-46):**
   - Step 1: *"The layer used for m is the one with the highest mean score over the other persons (not s). Persons in the 'other' set are never tuned on s's data."*
   - Step 2: *"Person ranking: rank of m by s's own score at that layer. Group ranking: rank of m by the other persons' mean score at that layer."*
2. **`pereira/ranking.py` lines 29-32:**
   ```python
   layer[s] = best_layer(g)          # g = np.nanmean(scores[others], axis=0)
   idx = np.arange(m)
   gs[s] = g[idx, layer[s]]          # group score at group-selected layer[s]
   ps[s] = scores[s, idx, layer[s]]  # person s's score at THAT SAME layer[s]
   ```
Both `person_score[s, m]` and `group_score[s, m]` in `result.json` are evaluated at the **leave-one-out group-selected layer `layer[s, m]`**, preventing own-layer selection leakage on the held-out person `s`.
