# Pereira 2018 Per-Person vs Leave-One-Out Model Rankings: Methods, Audit Results, and Diagnostics

**Branch:** `pereira-audit-v2` (isolated worktree; `main` at `21eb426` and `pereira-per-person-ranking` at `87efc74` / `c1ffd3a` left unmodified)  
**Pre-registered follow-up protocol:** [`PROTOCOL.md`](PROTOCOL.md) (frozen at commit `a2a8dbd` prior to Phase 2 and Phase 3 real-data runs)  
**Phase 1 codebase & reproduction audit:** [`AUDIT_REPORT.md`](AUDIT_REPORT.md)  
**Primary promised deliverable plot (243 sentences, `n = 6`):** [`results/243sentences_ranking_verified.png`](results/243sentences_ranking_verified.png)

---

## 1. Executive Verdict

1. **Primary result (`Pereira2018` `243sentences`, `n = 6`, `243` unique sentences, `24` stories):** Individual-subject agreement with leave-one-person-out (LOO) group model rankings is **weak and statistically indistinguishable from chance once trivial controls are removed**.
   - **All 10 models (`7` trained LMs + `gpt2-untrained`, `static-wte`, `word-count`):** median Kendall `tau-b = 0.200` across the 6 held-out participants (per-subject range `0.067` to `0.333`; 10,000-shuffle `tau_null` 95th percentile `= 0.200`, `p = 0.054`; story-OOF bootstrap 95% CI `[-0.044, +0.422]` with `fixed_loo_layers`, `[-0.022, +0.444]` with `reselected_loo_layers`).
   - **Trained LMs only (`7` models):** **median Kendall `tau-b = 0.000`** (`taus = [-0.048, +0.143, +0.429, +0.048, -0.429, -0.333]`; `tau_null` p95 `= 0.238`, **`p = 0.556`**, story-OOF bootstrap 95% CI `[-0.381, +0.381]` with `fixed_loo_layers`, `[-0.333, +0.429]` with `reselected_loo_layers`). Six different models place #1 across subjects, and across all `126` within-subject pairs of trained LMs (`6 x 21`), only **`13 / 126` (`10.3%`)** have 95% story-bootstrap CIs excluding zero (even before correcting for ~85% empirical CV coverage).
   - Across all `6` sensitivity variants using LOO or own-best layer selection on trained LMs (`3` aggregations x `2` layer rules), median `tau-b` stays between `-0.095` and `+0.095`. Among the `4` Brain-Score committed GPT models (`distilgpt2`, `gpt2`, `gpt2-medium`, `gpt2-large`), trained-only LOO agreement is `0.000` (`-0.167` at committed blocks).
2. **Secondary result (`Pereira2018` `384sentences`, `n = 9`, `384` sentences, `24` stories, `96` 4-sentence passages):** Agreement is higher (`all_10` median `tau-b = 0.556`, `p < 0.001`; `trained_only_7` median `tau-b = 0.429`, `p = 0.0001`), **but `5` of `6` subjects from `243sentences` (`018`, `288`, `289`, `296`, `426`) overlap**, so `384sentences` is NOT independent validation and only `51 / 189` (`27.0%`) within-subject trained-model pairs exclude zero.
3. **Why the Dec 11 shuffled-brain control (`C2`) failed, and what our follow-up diagnostics proved:**
   - **No CV or label leakage:** Under the exact Dec 11 `uniform_row_perm` control extended to `B = 100` seeds, global mean `r` is `-0.00209 +/- 0.00124` (`243`) and `+0.00043 +/- 0.00070` (`384`), with **`0 / 148`** model-layer cells exceeding the pre-registered bias gate.
   - **Why `max |r| <= 0.05` failed ~100% of seeds:** Each participant's `1,316..1,358` language-network voxels are heavily correlated (`mean pairwise r = 0.259..0.514`, effective rank only `4.0..7.5` on `243` and `3.5..9.3` on `384`). Breaking voxel spatial correlation (`indep_voxel_perm`, row-shuffled on `243`) shrinks null SD by **`13.2x`** (`0.0393 -> 0.0030`) and family-wise max `|r|` by **`12.5x`** (`0.113 -> 0.009`). With correlated voxels, the family-wise max over `888` (`243`) or `1,332` (`384`) cells has empirical median `0.113` (p95 `0.150`) and `0.097` (p95 `0.130`), so the Dec 11 `+/-0.05` rule rejected `100%` of valid null runs (`min` max-`|r| = 0.077 > 0.05`).
   - **CRITICAL secondary discovery (`block_perm` positive bias):** Preserving story blocks (`block_perm`, `B = 100`) failed the pre-registered positive bias gate (`+0.00496 +/- 0.00148`, `56 / 148` cells on `243`; `+0.02813 +/- 0.00089`, `143 / 148` cells on `384`), **and under upstream cumulative passage context (`243sentences`), `block_perm` jumped to `+0.04435 +/- 0.00037`!** Follow-up tests (`position_diagnostic.py`) prove this is NOT CV leakage, but **shared serial-position structure within stories and 4-sentence passages**: explicit `within_story_rel_pos` alone scores `+0.071` on `243sentences`, explicit `within_passage_pos` (`0..3`) alone scores **`+0.101`** on `384sentences`, and randomly shuffling within-story sentence order (`block_perm_shuffled_within`) collapses bias cleanly to zero (`+0.00087 +/- 0.00123`, `z = +0.71` on `243`; `+0.00054 +/- 0.00084`, `z = +0.64` on `384`).
   - Because stimulus-position and passage-length signals (`word-count` `0.19..0.26` in subjects `289` and `426` on `243`, and cumulative token counts under `prepare_context`) inflate variance and even yield positive LOO agreement under scrambled stories in upstream mode (`block_null` all-10 `median_tau = +0.179`), individual-level rankings on Pereira 2018 must be treated as **inconclusive regarding semantic representation differences across trained models on 243 sentences**.

---

## 2. Separation of Dec 11 Pilot vs Audit v2 Artifacts

| Property | Dec 11 Exploratory Pilot | Audit v2 Verified Package |
|---|---|---|
| Branch & path | `pereira-per-person-ranking` (`87efc74`), `pereira/` | `pereira-audit-v2`, `pereira/audit_v2/` |
| Feature caching / execution | Prior extraction + sequential `pereira/encode.py` | Verified bit-exact `fast_encode.py` (`<= 8.3e-16` vs `encode.py`); CPU offline re-extraction verified (`word-count` `0.0`, `gpt2` `4.0e-7` rel.) |
| Null control sweep | `1` to `4` uniform row-shuffle seeds (`+/-0.05` rule failed) | `B = 100` uniform row + `B = 100` story-block + `B = 20` within-story/indep-voxel/reversed/shuffled-within diagnostics |
| Model panel & uncertainty | Fixed all-10 models, point scores only | Trained-7 separated from 3 controls, 24-story OOF bootstrap CIs (`B = 2000`) + empirical null calibration check |
| Upstream parity check | Single-sentence context, 5-fold standardized Ridge | Added exact upstream cumulative passage context, 10-fold `GroupKFold(1234)`, `RidgeCV(10^-3..10^3)`, S3 ceilings, per-neuroid/subject exports |

---

## 3. Exact Phase 1 & Phase 2 Verification Summary

- **Existing repo tests:** `13 / 13` passed (`pereira/test_encode.py`, `pereira/test_ranking.py`).
- **Audit v2 unit & synthetic ground-truth tests (`test_audit_v2.py`):** `10 / 10` passed (independent `sklearn` ridge parity `< 1e-12`; recovers `tau = 1.0` on shared true ranking, `0.0` on independent noise and unequal-voxel counts, person-specific cluster splits, story-ID confound detection, zeroed scores on label/row mismatch, and deliberate catch of outer-fold scaler leakage, own-layer selection leakage, and within-person-vs-all leakage).
- **Dec 11 exact reproduction:** `243sentences` unmodified `pereira/run.py` matched committed `scores.npy` to `8.257e-16` and `shuffle_null.npy` to `2.261e-15`; `384sentences` (`repro_384_fast.py`) matched to `6.613e-15` and `2.554e-15`; `tau`, `median_tau`, `layer`, `person_rank`, `group_rank` exact (`0.0` diff).
- **Independent `sklearn` & double-standardization checks:** Synthetic `max_pred_diff <= 1.78e-15`; 10 real slices `max_abs_diff = 5.551e-17`; zero columns with `sd < 1e-6` across all 148 layers/folds (`21`-layer single- vs double-standardization `max_abs_diff = 0.0`).
- **`README.md` ambiguity resolved:** `ranking.py:29-32` and `PREREG.md` Sec 5 evaluate BOTH `person_score[s, m]` and `group_score[s, m]` strictly at the LOO group-best layer (`layer[s, m]` selected from `others` only), with zero held-out person leakage.

---

## 4. Phase 2 Null Control & Position Confound Diagnostics

| Experiment | Permutation Scheme | `B` | Global Mean `+/-` MC SE | Cell SD | Family-wise max `|r|` Med (p95) | Cells `> bias gate` | Interpretation |
|---|---|---:|---:|---:|---:|---:|---|
| `243sentences` | `uniform_row_perm` (Dec 11 C2) | 100 | `-0.00209 +/- 0.00124` | `0.0393` | `0.1132` (`0.1501`) | `0 / 148` | Unbiased (0 leakage); `+/-0.05` threshold wrong due to correlated voxels |
| `243sentences` | `indep_voxel_perm` (row/voxel) | 20 | `+0.00018 +/- 0.00021` | `0.0030` | `0.0091` (`0.0107`) | `0 / 148` | Removing voxel correlation collapses SD `13.2x` and max `|r|` `12.5x` |
| `243sentences` | `block_perm` (size-matched story) | 100 | `+0.00496 +/- 0.00148` | `0.0446` | `0.1243` (`0.1604`) | `56 / 148` | **Fails bias gate** (`word-count L0 = +0.0128`): size-bucket fixed points (`~12.8%`) + story-position alignment (`derange_10_11` drops `wc` to `+0.00197`) |
| `243sentences` | `within_story_perm` | 20 | `+0.01313 +/- 0.00267` | `0.0403` | `0.1229` (`0.1451`) | `112 / 148` | Story-level topic/BOLD autocorrelation preserved even when sentence order inside story is broken |
| `384sentences` | `uniform_row_perm` | 100 | `+0.00043 +/- 0.00070` | `0.0318` | `0.0965` (`0.1296`) | `0 / 148` | Unbiased (0 leakage); family-wise max `~0.10` from voxel correlation |
| `384sentences` | `indep_voxel_perm` (block/voxel) | 20 | `+0.02642 +/- 0.00013` | `0.0293` | `0.1236` (`0.1260`) | `141 / 148` | Story-block permutation per voxel preserves within-story/passage position while averaging voxel noise out (`z > 200`) |
| `384sentences` | `block_perm` (whole story) | 100 | `+0.02813 +/- 0.00089` | `0.0462` | `0.1514` (`0.1924`) | `143 / 148` | **Fails bias gate** (`gpt2-large L20 = +0.04895`): preserved within-story & 4-sentence passage order aligns BOLD & stimulus gradients |
| `384sentences` | `within_story_perm` | 20 | `+0.00493 +/- 0.00183` | `0.0343` | `0.1053` (`0.1250`) | `52 / 148` | Breaking within-story order drops bias ~6x from `+0.0281` to `+0.0049` |

### Within-Story / Within-Passage Position Ablation (`position_diagnostic.py`, `10` cells, `B = 100`)

- **243sentences:** Explicit `within_story_rel_pos` scores `mean = +0.07110` (`median = +0.07549`). Permutation means: `uniform_row_perm = -0.00159 +/- 0.00116`, `block_perm = +0.00580 +/- 0.00133` (`z = +4.37`, `wc = +0.01278`), `block_perm_reversed_within = +0.00172 +/- 0.00110`, **`block_perm_shuffled_within = +0.00087 +/- 0.00123` (`z = +0.71`, `wc = -0.00131`, `gpt2 L11 = +0.00064`)**.
- **384sentences:** Explicit `within_passage_pos` (`0..3`) alone scores `mean = +0.10122` (`median = +0.07892`); `story_plus_passage_pos` scores `mean = +0.08437` (`median = +0.08160`). Permutation means: `uniform_row_perm = +0.00075 +/- 0.00065`, `block_perm = +0.02441 +/- 0.00082` (`z = +29.65`, `gpt2 L11 = +0.02981`), `block_perm_reversed_within = +0.01863 +/- 0.00077` (ridge negates weights on symmetric linear position), **`block_perm_shuffled_within = +0.00054 +/- 0.00084` (`z = +0.64`, `gpt2 L11 = -0.00012`)**.

---

## 5. Individual Model Rankings & Uncertainty (`Pereira2018`)

### 5.1 Primary Benchmark: `243sentences` (`n = 6`, PREREG Isolated-Sentence Encoding)

- **Bootstrap CI calibration warning:** Across `B = 20` null seeds (`1,200` subject-model cells), 24-story OOF bootstrap 95% CIs cover zero **`84.5%`** of the time (`uniform_row_perm`) and `83.9%` (`block_perm`), below nominal 95% due to overlapping outer CV training sets (Nadeau-Bengio dependence). Fold-SE normal CIs cover zero only `69-72%` of the time. Even with anti-conservative 85% coverage, `89.7%` of within-subject trained-LM pairs still include zero.
- **Per-subject summary:** `tau_10` (`tau_7` trained-only):
  - `018`: `+0.333` (`-0.048`), #1 trained = `gpt2` (`0.209`, win prob `54.3%`)
  - `215`: `+0.156` (`+0.143`), #1 trained = `roberta-large` (`0.115`) / `bert-base` (`0.115`) [overall #1 = `static-wte` `0.120`]
  - `288`: `+0.067` (`+0.429`), #1 trained = `gpt2-medium` (`0.096`) [overall #1 = `gpt2-untrained` `0.138`, win prob `69.1%`]
  - `289`: `+0.289` (`+0.048`), #1 trained = `roberta-base` (`0.184`)
  - `296`: `+0.244` (`-0.429`), #1 trained = `distilgpt2` (`0.188`)
  - `426`: `+0.156` (`-0.333`), #1 trained = `gpt2-large` (`0.302`)
  - Equal-person mean scores (`10` models): `roberta-base 0.176`, `roberta-large 0.175`, `gpt2-medium 0.170`, `gpt2 0.170`, `gpt2-large 0.166`, `bert-base-uncased 0.157`, `distilgpt2 0.156` | controls: `word-count 0.138`, `static-wte 0.118`, `gpt2-untrained 0.111`.

### 5.2 Secondary Benchmark: `384sentences` (`n = 9`, `5/6` subjects overlap with `243`)

- All-10 median `tau-b = 0.556` (`taus = [0.378, 0.600, 0.422, 0.689, 0.733, 0.733, 0.556, 0.156, 0.556]`, `p < 0.0001`, 95% boot CI `[+0.333, +0.644]`); trained-only-7 median `tau-b = 0.429` (`taus = [0.143, 0.333, 0.333, 0.429, 0.524, 0.524, 0.333, 0.619, 0.524]`, `p = 0.0001`, 95% boot CI `[-0.048, +0.524]`, still spanning zero across resampled stories).
- Pairwise trained-LM differences exclude zero in `51 / 189` (`27.0%`) pairs. Equal-person mean scores (`10` models): `roberta-base 0.140`, `roberta-large 0.134`, `gpt2-large 0.129`, `bert-base-uncased 0.126`, `gpt2-medium 0.124`, `gpt2 0.122`, `distilgpt2 0.103` | controls: `static-wte 0.103`, `gpt2-untrained 0.058`, `word-count 0.019`.
- Calibration under `384`: `uniform_row_perm` coverage `82.9%`, whereas `block_perm` drops to `61.4%` because within-passage position bias (`+0.028` mean) shifts null intervals away from zero.

### 5.3 Within-Subject Split-Half Reliability and Nested Out-of-Sample Regret (`reliability_regret.py`)

To distinguish genuine individual model preferences from stimulus-limited estimation noise across `24` stories, [`reliability_regret.py`](reliability_regret.py) evaluates `R = 10` disjoint size-balanced `12-vs-12` story split halves (refit independently with `n_outer=4, n_inner=3` and zero shared stories or layer choices), `R = 200` OOF `12-vs-12` story splits, and unbiased `5`-fold nested out-of-sample model-selection regret `R_OOS` (`trained_only_7` parity checked against `scores.npy` to `<= 6.6e-15`):

- **Independent `12-vs-12` split-half Kendall `tau-b` (`trained_only_7`, zero shared stories/layers):**
  - `243sentences`: **median `within_tau = 0.000`** (`mean = +0.006`, per-subject range `-0.105` to `+0.105`) vs **`between_tau` median `+0.062`** (`mean = +0.078`; fixed full-LOO layers give `+0.091` within vs `+0.141` between). All-10 models: `+0.167` within vs `+0.180` between. (`200`-split full-OOF `12-vs-12` `trained_only_7` median `= +0.210`).
  - `384sentences`: **median `within_tau = +0.029`** (`mean = +0.047`, per-subject range `-0.076` to `+0.210`) vs **`between_tau` median `+0.086`** (`mean = +0.102`; fixed full-LOO layers give `-0.010` within vs `+0.081` between). All-10 models: `+0.258` within vs `+0.369` between. (`200`-split full-OOF `12-vs-12` `trained_only_7` median `= +0.291`).
  - In both benchmarks, a single subject's trained-LM ranking on `12` independent stories has near-zero internal reliability and is no more consistent with itself than with the `LOO` group mean.
- **Unbiased `5`-fold nested OOS regret (`R_OOS = own(-k)_evaluated_on_k - group_LOO(-s,-k)_evaluated_on_k`, `trained_only_7`):**
  - `384sentences`: naive in-sample regret looks slightly positive (`+0.00511` model-only, `+0.01397` joint), whereas **unbiased OOS regret is negative (`model-only = -0.00554 +/- 0.00302`, only `1/9` subjects positive; `joint = -0.00667 +/- 0.00768`, `3/9` positive)**. Selecting a trained LM on an individual's own `4` training folds performs slightly worse out of sample (`0.1334`) than adopting the other `8` participants' LOO winner (`0.1390`).
  - `243sentences`: `model-only R_OOS = +0.02047 +/- 0.01213` (`4/6` positive, vs naive `+0.02982`); `joint (model, layer) R_OOS = +0.03951 +/- 0.01346` (`6/6` positive, vs naive `+0.06005`), reflecting larger layer/feature sensitivity on `243` (where `t = 1.69` across `n = 6` on model-only regret does not cleanly establish stable model-level personalization given `within_tau = 0.000`).

---

## 6. Upstream Brain-Score Comparison (`Pereira2018.{243,384}sentences-ridge`)

Upstream `brain-score/language` differs from the PREREG pipeline in cumulative passage context (`prepare_context`), `GroupKFold(n_splits=10, shuffle=True, random_state=1234)`, unstandardized `X`, `RidgeCV(alphas=logspace(-3, 3, 7))` sharing one `alpha_` across all pooled subjects' neuroids, `+1e-8` batched Pearson `r`, pooled-neuroid median, and scalar S3 ceiling normalization clipped to `[0, 1]`. All RidgeCV SVD optimizations passed exact `sklearn.linear_model.RidgeCV` parity (`max_pred_diff <= 1.52e-12`, `max_score_diff <= 2.07e-15`).

### 6.1 `243sentences` Upstream Results (ceiling `= 0.133707`)

- **Committed upstream GPT blocks (`pooled_alpha` raw / ceiled vs `equal_person_mean`):**
  - `distilgpt2` (`transformer.h.5`): `0.1098` (`0.8212`) vs eq-mean `0.1083`
  - `gpt2` (`transformer.h.11`): `0.1117` (`0.8353`) vs eq-mean `0.1101`
  - `gpt2-medium` (`transformer.h.22`): `0.0876` (`0.6550`) vs eq-mean `0.0889`
  - `gpt2-large` (`transformer.h.33`): `0.1061` (`0.7936`) vs eq-mean `0.1070`
  - LOO `tau-b` across those 4 committed blocks (`per_subject_alpha`): **median `tau-b = -0.500`** (`[-0.667, -0.333, -0.667, -0.333, 0.000, -0.667]`).
- **Peak layers with cumulative passage context (`per_subject_alpha` LOO):**
  - All 10 models median `tau-b = +0.489`, trained-only 7 median `tau-b = +0.381`.
  - However, peak pooled raw scores exceed ceiling (`0.133707`, clipped to `1.0`) for `5` of the `7` trained models (`gpt2 = 0.1649`, `gpt2-medium = 0.1779`, `gpt2-large = 0.1908`, `distilgpt2 = 0.1590`, `roberta-large = 0.1380`) plus `word-count` (`0.1381`, beating committed GPT blocks and matching `roberta-large`), while `roberta-base` (`0.1326`, ceiled `0.9917`) and `bert-base-uncased` (`0.1311`, ceiled `0.9804`) sit just below `0.133707`. Under scrambled-story `block_permutation_null` (`B = 20`), cumulative passage context produces a global mean of **`+0.04435 +/- 0.00037`** (even yielding `block_null` LOO `median_tau = +0.179` across all 10 models!), whereas `uniform_permutation_null` is **`-0.00114 +/- 0.00029`**. Cumulative passage context strongly amplifies serial-position alignment in `243sentences`.

### 6.2 `384sentences` Upstream Results & Exports (ceiling `= 0.135212`)

- **Committed upstream GPT blocks (`pooled_alpha` raw / ceiled vs `equal_person_mean`):**
  - `distilgpt2` (`transformer.h.5`): `0.0789` (`0.5832`) vs eq-mean `0.0808`
  - `gpt2` (`transformer.h.11`): `0.0888` (`0.6564`) vs eq-mean `0.0897`
  - `gpt2-medium` (`transformer.h.22`): `0.0774` (`0.5724`) vs eq-mean `0.0757`
  - `gpt2-large` (`transformer.h.33`): `0.0863` (`0.6381`) vs eq-mean `0.0863`
  - LOO `tau-b` across those 4 committed blocks (`per_subject_alpha`): **median `tau-b = 0.000`** (`[-0.333, -0.667, 0.000, 0.000, 0.000, +0.333, +0.667, -0.333, +0.333]`).
- **Peak layers with cumulative passage context (`per_subject_alpha` LOO):**
  - All 10 models median `tau-b = +0.511` (`null_p95 = 0.156`); trained-only 7 median `tau-b = +0.429` (`null_p95 = 0.238`, matching PREREG single-sentence `trained_only_7 = +0.429`).
  - Pooled best raw scores again exceed `0.1352` ceiling (`1.0` clipped) for `gpt2` (`0.1453`), `gpt2-medium` (`0.1408`), and `gpt2-large` (`0.1469`). Note `word-count` remains low (`0.0184`, `0.1362` ceiled) on `384` under isolated sentence word count.
  - Under scrambled-story `block_permutation_null` (`B = 20`), cumulative passage context yields a global mean of **`+0.04084 +/- 0.00035`** (with scrambled-story LOO `median_tau` already reaching `+0.287` on all 10 models and `+0.200` on trained-7 purely from shared within-block position structure), whereas `uniform_permutation_null` is **`+0.00061 +/- 0.00019`**.
- **Per-neuroid & per-subject exports (`8,031` neuroid rows for `243`, `12,155` neuroid rows for `384`):**
  - `C:\claude_scratch\work\pereira\out_audit\exports\pereira_243_per_neuroid.csv.gz`
  - `C:\claude_scratch\work\pereira\out_audit\exports\pereira_384_per_neuroid.csv.gz`
  - [`results/upstream_per_subject_243.csv`](results/upstream_per_subject_243.csv), [`results/upstream_per_subject_243.json`](results/upstream_per_subject_243.json)
  - [`results/upstream_per_subject_384.csv`](results/upstream_per_subject_384.csv), [`results/upstream_per_subject_384.json`](results/upstream_per_subject_384.json)

---

## 7. Pinned Reproduction Commands & Limitations

All Python scripts under `pereira/audit_v2/` resolve data, feature, output, and Hugging Face cache paths via [`paths.py`](paths.py) using environment variables (`PEREIRA_DATA_DIR`, `PEREIRA_FEAT_DIR`, `PEREIRA_AUDIT_OUT_DIR`, `HF_HOME`, defaulting to repo-relative `./data`, `./out`, `./out_audit`, `~/.cache/huggingface`) or CLI flags (`--data-dir`, `--features-dir`, `--out-dir`, `--hf-home`).

```powershell
$PY = "python"  # or your venv python executable
$env:HF_HUB_OFFLINE = "1"
$env:PEREIRA_DATA_DIR = "<path-to-nc-files>"
$env:PEREIRA_FEAT_DIR = "<path-to-cached-features>"
$env:PEREIRA_AUDIT_OUT_DIR = "<path-to-audit-outputs>"
$env:HF_HOME = "<path-to-hf-cache>"

# Unit & adversarial checks
& $PY -m pytest -q pereira

# Phase 2 null diagnostics, uncertainty/sensitivity, position confound, & split-half/OOS regret
& $PY -u pereira/audit_v2/diagnostics.py --experiment all --mode all --workers 4
& $PY -u pereira/audit_v2/position_diagnostic.py
& $PY -u pereira/audit_v2/reliability_regret.py --n-splits 10 --workers 10

# Phase 3 upstream Brain-Score reproduction & verified plots
& $PY -u pereira/audit_v2/upstream_repro.py --experiments 243sentences 384sentences --workers 3
& $PY pereira/audit_v2/plot_deliverable.py
```

**Scope & limitations:** Public benchmark data only (`Pereira2018.language`); strictly CPU offline execution with zero paid compute; zero patient, clinical, or diagnostic claims. Findings on `243sentences` show near-tied trained models (`tau_7 = 0.000`), near-zero `12-vs-12` within-subject split-half reliability (`tau_7 = 0.000`), and substantial sensitivity to stimulus/passage serial-position structure (`within_story` / `within_passage`), precluding strong claims about individual differences in semantic model preference without multi-benchmark extension ([`EXTENSION_PLAN.md`](EXTENSION_PLAN.md)). Windows note: [`upstream_repro.py`](upstream_repro.py) and [`phase1_audit.py`](phase1_audit.py) include read-only `IntxLNK\x01` resolution in case the Hugging Face cache was populated under Linux `ntfs-3g`.
