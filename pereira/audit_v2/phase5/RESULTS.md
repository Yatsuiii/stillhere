# Phase 5 Results: Blank2014.fROI and Fedorenko2016.language Subject-Level Rankings

Date completed: 2026-12-24
Branch: `feat/blank2014-fedorenko2016-rankings` (off `pereira-audit-v2` at `ce1630c`)
Frozen protocol: [PROTOCOL.md](PROTOCOL.md) (committed at `f9973f6` before any real-data run)

## 1. Bottom-line findings (skeptical summary)

Across two new public Brain-Score Language cohorts with **zero participant overlap** with `Pereira2018` (`n=5` fMRI in `Blank2014.fROI`, `n=5` ECoG in `Fedorenko2016.language`), three findings stand out:

1. **Temporal / word-position confounds replicate strongly on both benchmarks and break naive block-permutation nulls.**
   - **`Fedorenko2016.language`**: A 4-feature `structural-timing` baseline (`[word_num, word_num/7, is_first, is_last]`) scores **pooled raw `r = +0.2347`**, exceeding every trained LLM in the panel (best: `bert-base-uncased L8 = +0.2340`). A 2-feature `word-position` baseline hits `+0.2136` (beating all 4 causal GPT models), and an 8-dim one-hot `word_num` diagnostic hits `+0.2201` (equal-person mean `+0.1962`). Whole-sentence block permutation (`sentence_block_perm`, keeping word position `0..7` aligned) fails badly: **`mean = +0.10849, p95 = +0.2319, 79.1% > 0.05` (`gate=False`)**. Shuffling word order inside each sentence (`sentence_block_shuffled_within`) drops the null mean straight to **`-0.00090` (`gate=True`)**. A smaller residual sentence-identity bias remains in `within_sentence_perm` (`mean = +0.01082, gate=False`).
   - **`Blank2014.fROI`**: Story-block permutation on the common 135-TR prefix (`block_perm_fixed_prefix_135`, keeping TR index aligned across stories) fails: **`mean = +0.03133, p95 = +0.1078, 24.1% > 0.05` (`gate=False`)**. Shuffling within-story order on the exact same 135-TR prefix (`block_perm_shuffled_within_135`) drops it to **`-0.00045` (`gate=True`)**, and autocorrelation-preserving `circular_shift_within_story` (primary null, shift `>= 15` TRs) passes at **`-0.00014` (`gate=True`)**. A 3-scalar `structural-timing` baseline (`[t_idx, t_idx/(L-1), timepoint_value]`) scores `+0.0231`, beating all 4 upstream committed GPT layers (`+0.0014..+0.0195`).
2. **Moderate cross-person LOO `tau-b` on the 7 trained LMs is largely driven by representation-family and pooling differences, not consistent within-family or idiosyncratic ordering.**
   - **`Blank2014`**: Trained-7 LOO median `tau-b = +0.619` (`p = 0.0010`), `LH = +0.810`, `RH = +0.524`, `prefix-only (<=1024) = +0.524`, standardized `fast_encode = +0.714`. However, bidirectional excerpt-mean early/embedding layers (`roberta-base L1 +0.0753`, `roberta-large L0 +0.0646`, `bert-base-uncased L0 +0.0618`) sit far above causal last-token GPT (`+0.0263..+0.0449`), and `gpt2-untrained L10` (`+0.0297`) beats `gpt2 L1` (`+0.0263`) and all 4 committed GPT layers. Within-family LOO median `tau-b` drops to **`+0.333`** for causal GPT-4 and **`+0.333`** for bidirectional-3.
   - **`Fedorenko2016`**: Trained-7 LOO median `tau-b = +0.429` (`p = 0.0110`), but the 52-sentence cluster bootstrap 95% CI spans zero (**`[-0.048, +0.619]`**), standardizing feature dimensions (`fast_encode`) collapses it to **`+0.048`**, and within-family causal GPT-4 LOO median `tau-b` is **`0.000`** (`bidir3 = +0.333`).
3. **No evidence of reliable idiosyncratic person-specific model rankings in either new cohort; `Fedorenko2016` pooled medians are inflated by Subject 1 (`47/97 = 48.5%` of electrodes).**
   - **`Blank2014`** (`4-vs-4` independent story split-halves, `R=15`): `within = +0.143` vs `between = +0.187`; 8-fold nested `R_OOS` (model-only) = **`-0.00172`** (joint `-0.01530`, naive `+0.00215`, only `1/5` subjects positive).
   - **`Fedorenko2016`** (`26-vs-26` random sentence split-halves, `R=10`): `within = +0.267` vs `between = +0.329` (even-vs-odd: `+0.238` vs `+0.429`); 10-fold nested `R_OOS` (model-only) = **`+0.00567 ± 0.00667`** (crosses zero; joint `+0.00078`, naive `+0.00683`).
   - **Subject-1 electrode dominance (`Fedorenko2016`)**: Dropping Subject 1 (`47/97 = 48.5%` vs `20.0%` equal weight) reduces pooled raw `r` by `0.029..0.048` across all 7 trained LMs (e.g., `bert-base-uncased`: `+0.2340` pooled vs `+0.1963` equal-person mean vs `+0.1872` without Subject 1 vs `+0.2071` equal-8-electrode subsample; `gpt2-large`: `+0.1964` vs `+0.1639` vs `+0.1596` vs `+0.1589`). Excluding Subject 1 leaves trained-7 LOO median `tau-b` unchanged at `+0.429`.

*Note: Brain-Score encoding correlations measure statistical alignment between model representations and neural time series. No clinical, diagnostic, consciousness, or comprehension claims are made.*

## 2. Provenance, upstream verification, and numerical parity

Upstream reference: `brain-score/language` (`MIT` license), verified `main` SHA `2ec4603e236a8ee5f9c63bdbce8634706831b550`.

| Benchmark | File | SHA-1 (matches upstream) | Shape `(N, V)` | NaNs | Overlap w/ Pereira2018 | `sklearn.RidgeCV` parity |
| --- | --- | --- | --- | ---: | ---: | ---: |
| `Blank2014.fROI` | `assy_Blank2014_fROI.nc` | `af1e868821b897cb1684e4c8dcd33977121ef552` | `(1317, 60)` | 0 | 0 | `1.811e-14` |
| `Fedorenko2016.language` | `assy_Fedorenko2016_language.nc` | `2966b6d78e972a72068aa6907377483f427e8d9a` | `(416, 97)` | 0 | 0 | `1.636e-14` |

Missing official artifact gap: local `ExtrapolationCeiling` `.nc` files for `Blank2014` and `Fedorenko2016` are absent, so all scores are reported as **raw Pearson `r`** (no unverified external downloads).

Implementation notes (documented deviations from initial protocol wording, zero change to statistical estimands):
- **Null-engine compute & RAM**: To avoid `2.3 GB` `N^2` Gram allocations per worker on a 16 GB laptop, real scoring used exact `float64` kernel `eigh` (`<= 1.81e-14` vs `sklearn.linear_model.RidgeCV`), and null permutation loops used lazy per-cell `eval_fold_batched_nulls` with exact `float64` kernel `eigh`, exact `float64` predictions/Pearson `r`, and batched low-rank `float32` BLAS for GCV alpha selection (verified against exact `float64` on real `Blank2014` `gpt2 L11`: `max |diff| = 1.060e-7`, `mean |diff| = 2.0e-8`; unit test `< 1e-10` in `float64`, `< 1e-5` in `float32`).
- **`Blank2014` causal tail window**: `1,075 / 1,317` (`81.6%`) TRs are `<= 1024` GPT-2 tokens (`0` BPE prefix mismatches across all 8 stories; 1-pass prefix `max |diff| <= 7.63e-5`). The `242` tail TRs use a trailing `1024`-token window across all causal GPT models. Measured literal per-TR `truncation_side='left'` tail parity: `gpt2/Aqua` `mean r = 0.9983` (`min = 0.9951`); `distilgpt2` all 8 stories `mean r = 0.9676..0.9773` (`min = 0.9271..0.9582`). Prefix-only (`<= 1024` TRs) sensitivity retains `med tau-b = +0.524`.
- **`Blank2014` story jackknife**: All 8 leave-one-story-out median `tau-b` values landed on the discrete Kendall step `13/21 = 0.619`, yielding `jk_se_median_tau = 0.0`. That reflects median discreteness over 7 models and 5 subjects, not zero sampling uncertainty.

## 3. Null control summary

Gate rule: `|overall_mean| <= max(3 * MC_SE, 0.005)`. Every failed gate is preserved below.

| Benchmark | Null scheme | `B` | Overall mean | `p95` | `|r| > 0.05` frac | Gate |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| `Blank2014` | `circular_shift_within_story` (primary) | 100 | `-0.00014` | `+0.0324` | `0.013` | PASS |
| `Blank2014` | `uniform_row_perm` | 100 | `-0.00081` | `+0.0280` | `0.005` | PASS |
| `Blank2014` | `block_perm_fixed_prefix_135` | 100 | `+0.03133` | `+0.1078` | `0.241` | **FAIL** |
| `Blank2014` | `block_perm_shuffled_within_135` | 100 | `-0.00045` | `+0.0319` | `0.011` | PASS |
| `Blank2014` | `within_story_perm` | 20 | `+0.00070` | `+0.0279` | `0.005` | PASS |
| `Fedorenko2016` | `uniform_row_perm` | 100 | `-0.00032` | `+0.0441` | `0.067` | PASS |
| `Fedorenko2016` | `sentence_block_perm` | 100 | `+0.10849` | `+0.2319` | `0.791` | **FAIL** |
| `Fedorenko2016` | `sentence_block_shuffled_within` | 100 | `-0.00090` | `+0.0445` | `0.070` | PASS |
| `Fedorenko2016` | `within_sentence_perm` | 20 | `+0.01082` | `+0.0539` | `0.086` | **FAIL** |

## 4. Key model scores (best pooled layer, raw Pearson `r`)

### Blank2014.fROI (`n=5`, 12 fROIs each)

| Model | Layer | Pooled `r` | Equal-person mean | Per-subject (`061, 085, 088, 090, 098`) |
| --- | ---: | ---: | ---: | --- |
| `roberta-base` | 1 | `+0.0753` | `+0.0798` | `0.091, 0.070, 0.066, 0.128, 0.053` |
| `roberta-large` | 0 | `+0.0646` | `+0.0628` | `0.092, 0.050, 0.057, 0.121, 0.026` |
| `bert-base-uncased` | 0 | `+0.0618` | `+0.0648` | `0.102, 0.068, 0.043, 0.103, 0.032` |
| `gpt2-large` | 2 | `+0.0449` | `+0.0484` | `0.059, 0.019, 0.038, 0.118, 0.003` |
| `gpt2-medium` | 5 | `+0.0362` | `+0.0315` | `0.016, 0.008, 0.061, 0.081, 0.018` |
| `distilgpt2` | 3 | `+0.0310` | `+0.0316` | `0.030, 0.014, 0.031, 0.060, 0.032` |
| `gpt2-untrained` (ctrl) | 10 | `+0.0297` | `+0.0278` | `0.053, 0.012, 0.017, 0.056, 0.015` |
| `gpt2` | 1 | `+0.0263` | `+0.0292` | `0.045, -0.005, 0.010, 0.124, -0.016` |
| `shuffled-context` (ctrl) | 0 | `+0.0235` | `+0.0199` | `0.005, 0.018, 0.036, 0.071, 0.009` |
| `structural-timing` (ctrl) | 0 | `+0.0231` | `+0.0269` | `0.001, 0.022, 0.032, 0.032, 0.026` |
| `static-wte` (ctrl) | 0 | `+0.0100` | `+0.0199` | `0.016, 0.033, 0.008, 0.005, 0.011` |
| `word-count` (ctrl) | 0 | `+0.0045` | `+0.0080` | `0.029, 0.002, -0.016, 0.031, -0.006` |
| `token-count` (ctrl) | 0 | `+0.0011` | `+0.0102` | `-0.023, 0.011, -0.019, 0.040, 0.018` |
| `char-count` (ctrl) | 0 | `-0.0018` | `+0.0058` | `0.005, -0.005, -0.025, 0.029, 0.010` |

Committed upstream GPT layers (pooled raw `r`): `distilgpt2 L5 = +0.0195`, `gpt2 L11 = +0.0081`, `gpt2-medium L22 = +0.0014`, `gpt2-large L33 = +0.0085`.

### Fedorenko2016.language (`n=5` ECoG, `{1:47, 2:8, 3:9, 4:15, 5:18}`)

| Model | Layer | Pooled `r` | Excl. Subj 1 | Equal-person mean | Equal-8-elec median (SD) |
| --- | ---: | ---: | ---: | ---: | --- |
| `structural-timing` (ctrl) | 0 | **`+0.2347`** | `+0.1824` | `+0.1919` | n/a |
| `bert-base-uncased` | 8 | `+0.2340` | `+0.1872` | `+0.1963` | `+0.2071` (`0.021`) |
| `roberta-base` | 3 | `+0.2254` | `+0.1781` | `+0.1803` | `+0.1892` (`0.026`) |
| `roberta-large` | 23 | `+0.2210` | `+0.1768` | `+0.1872` | `+0.1957` (`0.023`) |
| `word_num` one-hot (diag) | 0 | `+0.2201` | n/a | `+0.1962` | n/a |
| `word-position` (ctrl) | 0 | `+0.2136` | `+0.1712` | `+0.1890` | n/a |
| `gpt2-large` | 0 | `+0.1964` | `+0.1596` | `+0.1639` | `+0.1589` (`0.014`) |
| `distilgpt2` | 0 | `+0.1923` | `+0.1515` | `+0.1502` | `+0.1387` (`0.016`) |
| `gpt2-untrained` (ctrl) | 3 | `+0.1895` | `+0.1443` | `+0.1518` | n/a |
| `gpt2` | 0 | `+0.1794` | `+0.1365` | `+0.1509` | `+0.1448` (`0.017`) |
| `gpt2-medium` | 5 | `+0.1679` | `+0.1378` | `+0.1594` | `+0.1297` (`0.010`) |
| `shuffled-context` (ctrl) | 1 | `+0.1333` | `+0.0961` | `+0.1061` | n/a |
| `static-wte` (ctrl) | 0 | `+0.0991` | `+0.0938` | `+0.0882` | n/a |
| `char-count` (ctrl) | 0 | `+0.0379` | `+0.0296` | `+0.0443` | n/a |
| `token-count` (ctrl) | 0 | `+0.0354` | `+0.0452` | `+0.0517` | n/a |

Committed upstream GPT layers (pooled raw `r`): `distilgpt2 L5 = +0.1175`, `gpt2 L11 = +0.1180`, `gpt2-medium L22 = +0.1019`, `gpt2-large L33 = +0.1290`.

## 5. Figures

- [blank2014_per_person_ranking.png](blank2014_per_person_ranking.png)
- [fedorenko2016_per_person_ranking.png](fedorenko2016_per_person_ranking.png)
- [cross_benchmark_summary.png](cross_benchmark_summary.png)

## 6. Reproduction commands

Set `PEREIRA_DATA_DIR`, `PEREIRA_AUDIT_OUT_DIR`, and `HF_HOME` to local directories containing the public NetCDF assemblies and offline Hugging Face snapshots:

```bash
export CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

pytest -q pereira
python -u pereira/audit_v2/phase5/run_blank2014.py --workers 4
python -u pereira/audit_v2/phase5/run_fedorenko2016.py --workers 4
python pereira/audit_v2/phase5/plot_phase5.py
```

Raw `.nc` assemblies, cached `.npy` feature arrays, `_ckpt/` checkpoints, and per-neuroid `.csv.gz` exports stay strictly outside the git repository under `$PEREIRA_AUDIT_OUT_DIR`.

## 7. Known hygiene gap

The laptop-only private-clip blocklist file (`~/.config/stillhere/question_blocklist.txt` / `STILLHERE_QUESTION_BLOCKLIST`) is not present on this Windows machine, so `scripts/hygiene_scan.py` fails closed if invoked directly. Instead, all branch diffs and commit messages were scanned directly in Python against every regex, size (`<= 10 MB`), data-exclusion, attribution, and path rule in `scripts/hygiene_scan.py`.
