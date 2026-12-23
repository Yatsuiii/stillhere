# Phase 5 Frozen Protocol: Blank2014 and Fedorenko2016 Subject-Level Rankings

Date frozen: 2026-12-23 (committed before running any Blank2014 or Fedorenko2016 scoring)
Branch: `feat/blank2014-fedorenko2016-rankings` (branched from `pereira-audit-v2` at `ce1630c`)
Scope: Smallest rigorous extension following Prof. Martin Schrimpf's Dec 2, 2026 advice and our Dec 16, 2026 email on Pereira2018.

## 1. Non-claims and scope boundaries

- No clinical, diagnostic, or consciousness/comprehension claims are made from Brain-Score language encoding correlations.
- Pereira2018 analyses are already completed on `pereira-audit-v2` and are not repeated here (only existing pytest regression tests are re-run).
- All negative results, failed controls, null biases, missingness, and unequal-neuroid distortions are preserved and reported as observed.
- CPU-only execution (`CUDA_VISIBLE_DEVICES=""`, `HF_HUB_OFFLINE=1`, `torch.set_num_threads(4)`, `OPENBLAS_NUM_THREADS=1`, `workers <= 4`) with zero paid compute and zero new large downloads.

## 2. Verified upstream reference and public data provenance

Upstream repository: `brain-score/language` (MIT License)
Verified `main` SHA: `2ec4603e236a8ee5f9c63bdbce8634706831b550` (committed `2026-12-10T13:39:50Z`)

| Benchmark | File | Bytes | SHA-1 (matches upstream) | SHA-256 | Shape `(N, V)` | NaNs | Subjects | Overlap with Pereira2018 |
| --- | --- | ---: | --- | --- | --- | ---: | --- | --- |
| `Blank2014.fROI` | `assy_Blank2014_fROI.nc` | 990,539 | `af1e868821b897cb1684e4c8dcd33977121ef552` | `9fa9c7a847fc12fae4b8807cb7086c5985d0817f6f68fb105b1396240e54dc0b` | `(1317, 60)` | 0 / 79,020 | 5 (`061, 085, 088, 090, 098`), 12 fROIs each | 0 (Pereira2018 uses `018, 199, 215, 288, 289, 296, 343, 366, 407, 426`) |
| `Fedorenko2016.language` | `assy_Fedorenko2016_language.nc` | 349,975 | `2966b6d78e972a72068aa6907377483f427e8d9a` | `522ca2f6bc01b9ea8f99a4cf5d7e413a52b208f66237c71f37a2a263f139a677` | `(416, 97)` | 0 / 40,352 | 5 (`1: 47, 2: 8, 3: 9, 4: 15, 5: 18` electrodes) | 0 (distinct ECoG cohort) |

Upstream committed GPT layers (`brainscore_language/models/gpt/__init__.py`):
- `distilgpt2`: `transformer.h.5`
- `gpt2`: `transformer.h.11`
- `gpt2-medium`: `transformer.h.22`
- `gpt2-large`: `transformer.h.33`

### Dataset ordering and unit details

- **Blank2014.fROI**: Raw NetCDF presentation rows are interleaved across stories (`timepoint_value` starts `[6, 6, 6, 6, 6]`). Per upstream `Blank2014.__call__`, rows are sorted by `(story, timepoint_value, stimulus_id)` before cumulative context construction and scoring. Eight naturalistic stories have unequal TR lengths: `Aqua: 143`, `Boar: 153`, `Elvis: 135`, `HighSchool: 157`, `KingOfBirds: 181`, `MatchstickSeller: 181`, `MrSticky: 189`, `Tulips: 178`.
- **Fedorenko2016.language**: 52 sentences (`sentence_id` `0..51`) x 8 words (`word_num` `0..7`), uppercase single-word presentations, max 18 GPT-2 tokens per cumulative sentence (zero truncation). Neuroid counts are severely unbalanced: Subject `1` owns `47 / 97 = 48.5%` of all electrodes (vs `20.0%` equal weight).

## 3. Model panel (7 trained LMs + 7 controls)

Trained LMs (all loaded strictly offline from local Hugging Face cache):
1. `gpt2`
2. `gpt2-medium`
3. `gpt2-large`
4. `distilgpt2`
5. `roberta-base`
6. `roberta-large`
7. `bert-base-uncased`

Controls:
1. `gpt2-untrained` (random init from `gpt2` config, `torch.manual_seed(0)`)
2. `static-wte` (mean GPT-2 input token embedding over current excerpt/word)
3. `word-count` (Blank2014: excerpt word count) / `word-position` (Fedorenko2016: `[word_num, word_num/7.0]`, because single-word presentations have constant `word-count = 1`; one-hot `word_num` reported as an explicit diagnostic)
4. `structural-timing` (Blank2014: `[t_idx, t_idx / (story_len - 1), timepoint_value]`; Fedorenko2016: `[word_num, word_num / 7.0, is_first_word, is_last_word]`)
5. `char-count` (character length of current excerpt/word)
6. `token-count` (GPT-2 token count of current excerpt/word)
7. `shuffled-context` (seed `0`: GPT-2 layer-matched cumulative extraction on within-story / within-sentence shuffled excerpts, measuring non-order lexical/bag-of-words drift)

### Context extraction rules

- **Blank2014.fROI**:
  - Causal GPT models (`distilgpt2`, `gpt2`, `gpt2-medium`, `gpt2-large`, `gpt2-untrained`): hook pre-`ln_f` block outputs `transformer.h.k` at the last token `[:, -1, :]` with cumulative within-story text (`" ".join(s.strip() for s in stim[:i+1])`, `max_length = 1024`). Across all 8 stories, BPE prefix tokenization has `0` boundary mismatches (`1,075 / 1,317 = 81.6%` of TRs are `<= 1024` tokens). All prefix TRs use exact 1-pass causal prefix extraction `[0:1024]` (measured `max |diff| = 3.05e-5` vs literal per-TR calls on `distilgpt2` `MrSticky`). For the remaining `242 / 1,317` (`18.4%`) tail TRs (`> 1024` tokens, `min_tail_ctx = 689` tokens on longest story `MrSticky`), all causal GPT models use the same trailing `1024`-token causal window `[max_tok - 1024 : max_tok]` so every model shares an identical extraction rule within CPU budget (measured `distilgpt2` `MrSticky` layer-5 tail correlation vs literal per-TR `truncation_side='left'`: `mean r = 0.971`, `min r = 0.948`, `max |diff| = 37.46`, caused by shifted `wpe` position indices and omitted early sink tokens). As an explicit sensitivity check, `run_blank2014.py` also compares `2-pass` vs literal per-TR `truncation_side='left'` on `distilgpt2` (all 8 stories) and `gpt2` (`Aqua`), and reports prefix-only (`<= 1024` tokens) score sensitivity.
  - Bidirectional masked LMs (`roberta-base`, `roberta-large`, `bert-base-uncased`): upstream `HuggingfaceSubject` only hooks causal LMs; we document our bidirectional extension explicitly as cumulative within-story right-truncated (trailing `max_length = 128` tokens) context, mean-pooled over the current excerpt's non-special tokens.
- **Fedorenko2016.language**:
  - Exact cumulative within-sentence text (words `0..w` of sentence `s`). Max length is `18` tokens for GPT-2 family and `< 30` for RoBERTa/BERT (zero truncation across all 416 presentations).
  - Causal GPT models: pre-`ln_f` last token `[:, -1, :]`.
  - Bidirectional masked LMs: mean over non-special tokens belonging to the current word (`word_num = w`) within the cumulative sentence context.

## 4. Scoring, aggregation, and CV rules

- **Primary estimator (upstream Brain-Score match)**:
  - `Blank2014`: `GroupKFold(n_splits=8, shuffle=True, random_state=1234)` on `story`.
  - `Fedorenko2016`: `GroupKFold(n_splits=10, shuffle=True, random_state=1234)` on `sentence_id`.
  - Unstandardized `RidgeCV(alphas=np.logspace(-3, 3, 7), fit_intercept=True, scoring=None)` and batched Pearson `r` with `+1e-8` denominator epsilon.
  - Custom SVD/Gram implementations in `pereira/audit_v2/subject_ranking.py` must match literal `sklearn.linear_model.RidgeCV` with `max |diff| < 1e-10` on both synthetic and real-data slices.
- **Reported scoring modes (all reported; no post-hoc selection)**:
  - `pooled_alpha`: one alpha selected across all subjects' concatenated neuroids per split; reports official pooled median, equal-person mean/median, and Subject-1-excluded pooled median (`Fedorenko2016`).
  - `per_subject_alpha`: independent `RidgeCV` alpha per subject per split; primary basis for LOO per-person rankings.
  - Standardized `fast_encode` sensitivity check (`Blank2014`: 8 outer / 4 inner; `Fedorenko2016`: 10 outer / 4 inner; `alphas = 10^[0..6]`).
  - Ceiling-normalized scores using upstream `ExtrapolationCeiling` only if official ceiling files/values are available locally; otherwise raw scores are reported with that explicit gap stated (no unverified external downloads).

## 5. Ranking, reliability, regret, and null controls

All LOO rankings delegate to `pereira/ranking.py` (`best_layer` chosen strictly from the other `S-1` subjects; held-out person scored at those same layers; Kendall `tau-b` with average-rank ties). Both `all_models` (14) and `trained_only` (7) are reported separately.

### Null permutation batteries and bias gate

Gate criterion for each null distribution: `|mean_null| <= max(3 * MC_SE, 0.005)`, reported alongside `p95`, `p99`, and fraction of valid model-layer cells with `|median_null| > 0.05` (no cell is dropped or softened if it fails).

- **Blank2014 nulls** (evaluated via exact Gram-cached `Q_flat @ K_flat` on `per_subject_alpha`):
  1. `circular_shift_within_story` (`B = 100`, shift `>= 15` TRs within each story): **primary** autocorrelation-preserving null for continuous fMRI.
  2. `uniform_row_perm` (`B = 100`): full random row permutation baseline.
  3. `block_perm_fixed_prefix` (`B = 100`): story-block permutation after trimming every story to the common contiguous prefix length `min_len = 135` TRs so cross-story pairing preserves exact within-story autocorrelation with identical fold sizes.
  4. `block_perm_shuffled_within` (`B = 100`): story-block permutation with row order shuffled inside each story.
  5. `within_story_perm` (`B = 20`): row order shuffled strictly inside each story (destroys within-story alignment while keeping story-mean shifts intact).
- **Fedorenko2016 nulls** (all 52 sentences have exact length 8):
  1. `uniform_row_perm` (`B = 100`)
  2. `sentence_block_perm` (`B = 100`): whole 8-word sentence permutation preserving within-sentence position structure.
  3. `sentence_block_shuffled_within` (`B = 100`): whole-sentence permutation with within-sentence word order shuffled.
  4. `within_sentence_perm` (`B = 20`): shuffles word order strictly within each sentence.

### Reliability, OOS regret, and uncertainty

- **Blank2014**:
  - 15 balanced `4-vs-4` story split-halves (independent fits per half, both half-specific LOO layers and fixed full-dataset LOO layers) comparing within-person vs between-person Kendall `tau-b`.
  - 8-fold nested out-of-sample model-selection regret `R_OOS` (model-only and joint `(model, layer)` vs optimistic in-sample naive regret).
  - Leave-one-story-out jackknife / 8-story cluster bootstrap uncertainty on `tau-b` and top-model score margins.
  - LH vs RH fROI decomposition (`01_LH_*..06_LH_*` vs `07_RH_*..12_RH_*`) and per-fROI vs per-subject comparison.
- **Fedorenko2016**:
  - Even-vs-odd sentence split plus `R = 10` random `26-vs-26` independent sentence split-halves (within-person vs between-person `tau-b`).
  - 10-fold nested `R_OOS` (model-only, joint, naive).
  - 52-sentence cluster bootstrap CIs on `tau-b` and score margins, plus explicit **Subject-1 dominance audit** (`pooled` vs `equal-person` vs `Subject-1-excluded {2, 3, 4, 5}`).

## 6. Outputs and commit hygiene

- Tracked in repo under `pereira/audit_v2/phase5/`:
  - `PROTOCOL.md` (this frozen file)
  - `run_blank2014.py`, `run_fedorenko2016.py`, `plot_phase5.py`
  - `results/blank2014_results.json`, `results/blank2014_per_subject.csv`
  - `results/fedorenko2016_results.json`, `results/fedorenko2016_per_subject.csv`
  - `blank2014_per_person_ranking.png`, `fedorenko2016_per_person_ranking.png`, `cross_benchmark_summary.png`
  - `RESULTS.md`
- Stored strictly outside the repository (`out_dir`):
  - `phase5_features/blank2014/`, `phase5_features/fedorenko2016/`
  - `exports/blank2014_per_neuroid.csv.gz`, `exports/fedorenko2016_per_neuroid.csv.gz`
  - `logs/`
