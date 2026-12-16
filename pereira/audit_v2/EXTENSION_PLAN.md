# Phase 5 Extension Plan: Cross-Benchmark Per-Person vs Leave-One-Out Ranking Audit

**Branch:** `pereira-audit-v2`
**Prerequisite:** Phases 1 to 4 on `Pereira2018` (`243sentences` and `384sentences`) frozen before executing any Phase 5 scoring script.
**Status:** Design and pre-registration specification only. Zero Phase 5 real-data scores have been computed.

---

## 1. Target Benchmarks and Exact Verified Specifications

All local assembly metadata below was verified directly with `xarray` and `hashlib` against files in `C:\claude_scratch\work\pereira\data\`, and upstream benchmark definitions were verified against `brain-score/language` (`main`) and `epflneuroailab/mirage` (`main`).

### 1.1 Blank2014 (`Blank2014-ridge`)

- **Local assembly:** `C:\claude_scratch\work\pereira\data\assy_Blank2014_fROI.nc`
  - Size: `990,539` bytes
  - SHA-1: `af1e868821b897cb1684e4c8dcd33977121ef552`
  - Shape and dims: `(1317, 60)` over `('presentation', 'neuroid')`, `0` NaNs (`79,020` finite values; range `[-23.4741, 23.6295]`, mean `0.0747`, std `3.0567`).
- **Subjects and neuroid granularity:**
  - `coord subject_id` (`neuroid` dim): `5` subjects (`061`, `085`, `088`, `090`, `098`), balanced at exactly `12` functional ROIs per subject (`60` neuroids total).
  - `coord fROI_area` (`neuroid` dim): `12` bilateral language fROIs (`01_LH_PostTemp`, `02_LH_AntTemp`, `03_LH_IFG`, `04_LH_IFGorb`, `05_LH_MFG`, `06_LH_AngG`, `07_RH_PostTemp`, `08_RH_AntTemp`, `09_RH_IFG`, `10_RH_IFGorb`, `11_RH_MFG`, `12_RH_AngG`).
  - Measured inter-fROI dependence per subject (all `1317` presentations):
    - `061`: `p = 12`, effective rank `5.29`, median off-diagonal `r = 0.226`
    - `085`: `p = 12`, effective rank `6.37`, median off-diagonal `r = 0.208`
    - `088`: `p = 12`, effective rank `5.62`, median off-diagonal `r = 0.263`
    - `090`: `p = 12`, effective rank `4.21`, median off-diagonal `r = 0.386`
    - `098`: `p = 12`, effective rank `4.86`, median off-diagonal `r = 0.303`
- **Stimuli and temporal structure:**
  - `1,317` TR-aligned story-excerpt presentations (`1..12` words per presentation, mean `6.35` words, `4..59` characters) spanning `8` stories:
    - `Aqua`: `143` presentations (`36` sentences)
    - `Boar`: `153` presentations (`55` sentences)
    - `Elvis`: `135` presentations (`44` sentences)
    - `HighSchool`: `157` presentations (`52` sentences)
    - `KingOfBirds`: `181` presentations (`55` sentences)
    - `MatchstickSeller`: `181` presentations (`55` sentences)
    - `MrSticky`: `189` presentations (`78` sentences)
    - `Tulips`: `178` presentations (`48` sentences)
  - Note on assembly row order: rows in `assy_Blank2014_fROI.nc` are interleaved across stories, whereas filtering by `story == st` yields strictly monotonically increasing `timepoint_value` (2-second TR steps starting at `6`) for all `8` stories. Upstream `Blank2014.__call__` iterates `for story in sorted(set(stories))` and calls `candidate.digest_text(story_stimuli.values)` story by story. Because individual presentations are mid-clause fragments (for example `"-confidence had deflated and, in the "`), story-cumulative context is structurally required; isolated-fragment evaluation destroys syntactic coherence and must not be conflated with story-context alignment.
- **Upstream CV and scoring (`Blank2014_ridge`):**
  - Metric: `ridge_pearsonr` (`RidgeGCVTorch(alphas=np.logspace(-3, 3, 7))`, unstandardized features, batched Pearson `r` with `+1e-8` denominator stabilization, `CrossRegressedCorrelation.aggregate = scores.median('neuroid')`, `CrossValidation.aggregate = values.mean('split')`).
  - Splits: `GroupKFold(n_splits=8, shuffle=True, random_state=1234)` on `split_coord="story"`, i.e., exact leave-one-story-out CV (`135..189` test presentations per fold).
- **Critical statistical constraints to foreground:**
  1. Small subject count (`n = 5`): each held-out subject is compared against an LOO group of only `4` others, and there are only `5! = 120` possible subject permutations. Group-level significance cannot be claimed from `n = 5` alone.
  2. Coarse fROI granularity (`p = 12` neuroids/subject, effective rank `4.21..6.37`): the sample median over `12` correlated fROIs has substantially higher sampling variance than the ~`1,330`-voxel medians in `Pereira2018`. Small score differences between similar model scales will frequently flip rank purely from fROI sampling noise.
  3. Only `k = 8` independent narrative units (`story`), constraining story-cluster bootstrap precision and out-of-sample regret degrees of freedom.
  4. Compensating advantage: the `12` named fROIs are anatomically aligned across all `5` subjects (`fROI_area`), enabling an auxiliary check separating LH vs RH and per-fROI vs per-subject consistency.

### 1.2 Fedorenko2016 (`Fedorenko2016-ridge`)

- **Local assembly:** `C:\claude_scratch\work\pereira\data\assy_Fedorenko2016_language.nc`
  - Size: `349,975` bytes
  - SHA-1: `2966b6d78e972a72068aa6907377483f427e8d9a`
  - Shape and dims: `(416, 97)` over `('presentation', 'neuroid')`, `0` NaNs (`40,352` finite values; range `[-1.3272, 7.8518]`, mean `0.1811`, std `0.5833`).
- **Stimuli and CV (`Fedorenko2016_ridge`):**
  - `416` single-word ECoG presentations across `52` sentences (`sentence_id` `0..51`), where every sentence has exact length `8` words (`word_num` `0..7`; `255` unique uppercase words).
  - Upstream `Fedorenko2016.__call__` iterates `for sentence_id in sorted(set(sentences))` and passes each 8-word sequence to `candidate.digest_text(stimuli_values)`.
  - `Fedorenko2016_ridge` specifies `cross_validation_kwargs=dict(split_coord="sentence_id", kfold="group", random_state=1234)` without overriding `splits`, thereby inheriting `Split.Defaults.splits = 10` (`GroupKFold(n_splits=10, shuffle=True, random_state=1234)` over `52` sentences: `8` folds of `5` sentences = `40` words and `2` folds of `6` sentences = `48` words).
- **Severely unequal electrode counts and pooled-median dominance:**
  - `coord subject_UID` (`neuroid` dim) contains `5` subjects with heavily skewed electrode counts:
    - Subject `1`: `47` electrodes (`48.5%` of all `97` neuroids), effective rank `10.19`, median off-diagonal `r = 0.203`
    - Subject `2`: `8` electrodes (`8.2%`), effective rank `6.55`, median off-diagonal `r = 0.041`
    - Subject `3`: `9` electrodes (`9.3%`), effective rank `3.58`, median off-diagonal `r = 0.419`
    - Subject `4`: `15` electrodes (`15.5%`), effective rank `8.38`, median off-diagonal `r = 0.188`
    - Subject `5`: `18` electrodes (`18.6%`), effective rank `12.53`, median off-diagonal `r = 0.095`
  - **Why pooled-neuroid aggregation fails as a "group" metric here:** Brain-Score's `scores.median(dim='neuroid')` treats every electrode as exchangeable. Because Subject `1` owns `47 / 97 = 48.5%` of the pooled neuroids while Subjects `2` and `3` together own `17 / 97 = 17.5%`, the pooled-neuroid median is nearly half determined by Subject `1` alone (and the `pooled_alpha` GCV objective in `RidgeGCVTorch` is likewise weighted 48.5% toward minimizing Subject `1`'s MSE). Any disagreement between Subject `1` and Subjects `2..5` is masked in the Brain-Score leaderboard score, whereas equal-person aggregation shifts Subject `1`'s weight from `48.5%` to `20.0%`.
  - Furthermore, Subject `2` (`8` electrodes) and Subject `3` (`9` electrodes, effective rank `3.58`) have small, correlated electrode subsets, making their per-person medians noisy and increasing the risk of high naive ranking instability unless uncertainty CIs and nested CV regret are explicitly computed.

### 1.3 CNeuroMod / MIRAGE (`epflneuroailab/mirage`)

- **Reference repository and model:** `epflneuroailab/mirage` (Apache 2.0 code), weights at `huggingface.co/epfl-neuroai/mirage` (`model.safetensors`, `config.yaml`; Gokce, AlKhamissi, and Schrimpf, NeurIPS 2026, arXiv:2605.29850).
- **Subjects and neural targets:** `4` CNeuroMod / Algonauts 2025 participants (`sub-01`, `sub-02`, `sub-03`, `sub-05`; `--subject-idx` `0..3`), predicting `1,000` cortical parcels (`n_output_timesteps: 100` windows) whole-brain fMRI BOLD responses to naturalistic movies.
- **Architecture vs Brain-Score language benchmarks:**
  - Brain-Score (`Pereira2018`, `Blank2014`, `Fedorenko2016`) tests **unimodal text** frozen representations via linear/ridge encoding on language-selective ROIs/electrodes (`60` to `~1350` neuroids per subject).
  - MIRAGE is a **learned nonlinear multimodal encoder** (cross-attention over `Qwen3-Omni-30B-A3B` unpooled post-fusion hidden states from `video`, `audio`, and `transcript`, plus an 8-layer `hidden_dim=3072` transformer) feeding a `subject_linear` fMRI readout head (`subject_embedding: false`, `modality_dropout: 0.3`, trained with `AdamW` MSE loss across `15` epochs).
  - Consequently, Brain-Score probes whether frozen language representations linearly align with each person's language network, whereas MIRAGE probes whether multimodal representations + nonlinear cross-subject fusion + per-subject linear heads generalize across participants and out-of-distribution (OOD) movies across all `1,000` cortical parcels (visual, auditory, associative, and language).
- **Data access and DUA governance vs public artifacts (strict boundary):**
  - **Private / DUA-gated:** Raw CNeuroMod / Algonauts 2025 fMRI BOLD time series and Friends / OOD movie audiovisual stimuli require signed CNeuroMod / Algonauts 2025 Data Use Agreement (DUA) approval. They are NOT present in `C:\claude_scratch\work\pereira\data\`, must NEVER be downloaded without verified user DUA authorization, and must NEVER be redistributed or committed. Additionally, Friends `s07` and `OOD` ground-truth BOLD targets are held out on the competition evaluation server; only training/validation splits (such as Friends `s06`) have local ground-truth targets under DUA.
  - **Public (no DUA required):** `epflneuroailab/mirage` code, `configs/experiments/mirage.yaml`, pretrained checkpoint (`epfl-neuroai/mirage`), and published README summary metrics (mean Pearson `r` across the 4 subjects):
    - Single model (`epfl-neuroai/mirage`): Friends `s06` = `0.319`, Friends `s07` = `0.310`, `OOD` = `0.217`.
    - 15-member ensemble: Friends `s06` = `0.335`, Friends `s07` = `0.323`, `OOD` = `0.227`.
    - Public single-model per-subject OOD Pearson `r`: `sub-01 = 0.244`, `sub-02 = 0.210`, `sub-03 = 0.235`, `sub-05 = 0.179` (a `0.065` spread between `sub-01` and `sub-05`, already 30% of the 4-subject mean `0.217`).
- **Two-track execution policy for MIRAGE:**
  - **Track A (Public-only, zero DUA):** Document the public per-subject OOD gap, audit `ensemble_predictions.py` (`global_parcel` vs `subject_parcel` weighting) and `subject_linear` readout architecture, and design the evaluation adapter without touching gated BOLD/video data.
  - **Track B (DUA-gated, conditional):** Only if the user independently provisions DUA-approved Algonauts 2025 data and GPU compute, evaluate per-subject LOO model/ablation rankings (`text` vs `text+audio` vs `text+audio+vision` and cheap audiovisual baselines) on held-out Friends `s06` using parcel-level scores across `sub-01, sub-02, sub-03, sub-05`.

### 1.4 Cross-Benchmark Structural Summary

| Benchmark | Modality / Task | Subjects (`n`) | Neuroids / Subject | CV Grouping Units | Key Structural Risk |
|---|---|---:|---:|---|---|
| `Pereira2018-243` (completed baseline) | Text sentences, fMRI | `6` | `1316..1358` voxels | `24` stories (`5` folds) | Small `n=6`, correlated voxels |
| `Pereira2018-384` (completed baseline) | Text sentences, fMRI | `9` (`5` overlap) | `1323..1358` voxels | `24` stories (`5` folds) | Non-independent from `243` |
| `Blank2014-ridge` | Story excerpts, fMRI | `5` | `12` fROIs (balanced) | `8` stories (`8` folds) | Tiny `n=5`, tiny `p=12`, only `8` stories |
| `Fedorenko2016-ridge` | Word-by-word sentences, ECoG | `5` | `{47, 8, 9, 15, 18}` | `52` sentences (`10` folds) | Subject `1` = `48.5%` of neuroids; `p=8..9` for `2,3` |
| `MIRAGE / CNeuroMod` | Video+Audio+Text movies, fMRI | `4` | `1000` parcels (balanced) | Friends `s06` / `s07` / `OOD` | DUA-gated data; `n=4`; nonlinear readout |

---

## 2. Common Model Panel and Mandatory Baselines

Every benchmark scored in Phase 5 must evaluate a precommitted model panel partitioned cleanly into **trained models** and **mandatory cheap/structural baselines**, cached offline under `HF_HUB_OFFLINE=1` and `HF_HOME=C:\claude_scratch\work\pereira\hf`.

### 2.1 Trained Language Models (Local Brain-Score Panel)

1. **Core PREREG-compatible panel (7 models, CPU-feasible):**
   - Causal: `distilgpt2`, `gpt2`, `gpt2-medium`, `gpt2-large`.
   - Bidirectional: `bert-base-uncased`, `roberta-base`, `roberta-large`.
2. **Optional scale/family expansion (precommit exact list before running, only if already cached under `HF_HOME`):**
   - Causal scale ladder: `EleutherAI/pythia-70m`, `EleutherAI/pythia-160m`, `EleutherAI/pythia-410m`, `EleutherAI/pythia-1b`, `facebook/opt-125m`, `facebook/opt-350m`, `Qwen/Qwen2.5-0.5B`.
   - Decision rule: do NOT mix optional scale-ladder models into the core 7-model cross-benchmark comparison unless all models in the expanded set run on all three Brain-Score benchmarks (`Pereira2018`, `Blank2014`, `Fedorenko2016`).

### 2.2 Context-Windowing Protocol (Critical for `Blank2014` and `Fedorenko2016`)

Unlike `Pereira2018` (isolated single sentences), `Blank2014` and `Fedorenko2016` present sequential segments within a story or words within a sentence:
- **Causal models (`GPT-2` / `Pythia` / `OPT` / `Qwen2.5`):**
  - On `Blank2014`: run cumulatively within each story in monotonic `timepoint_value` order (truncating from the left to `max_context - 1` tokens with at least the current excerpt intact, matching Brain-Score `prepare_context`), extracting the last-token hidden state of each presentation excerpt at every transformer block (pre-final-LayerNorm, matching `PROTOCOL.md` Phase 3).
  - On `Fedorenko2016`: run cumulatively within each 8-word sentence (`word_num = 0..7`), extracting the hidden state at the final subword token of the current word.
- **Bidirectional models (`BERT`, `RoBERTa`):**
  - Bidirectional attention cannot run causally without changing evaluation semantics. Therefore, bidirectional models must be evaluated in **causal-prefix mode** (feeding `[BOS] + story_prefix_up_to_current_presentation + [EOS]` and pooling over the current presentation's tokens) so they have zero future-word leakage, AND optionally logged in a separate sensitivity row if full-sentence lookahead is ever compared. Never rank a future-leaking bidirectional model alongside causal models without explicit separation.

### 2.3 Mandatory Cheap and Structural Baselines

Before attributing any cross-subject rank agreement (or high score) to linguistic representations, every benchmark must score all applicable baselines below:

1. **`word-count` / `word-rate`:**
   - `Blank2014`: `[n_words_in_excerpt, cumulative_words_in_story]`.
   - `Fedorenko2016`: single-word presentations always have `word-count = 1` (constant, yields `r = 0`), so this slot is explicitly mapped to `word-position` (`[word_num, word_num / 7.0]` plus polynomial/one-hot `word_num` `0..7` diagnostic) because ECoG high-gamma amplitude strongly tracks intra-sentence serial position.
2. **`sentence-length` / `structural-timing`:**
   - `Blank2014`: `[timepoint_value, sentence_number_in_story, part_number_in_sentence]` (captures linear hemodynamic drift, story duration, and sentence-wrap effects).
   - `Fedorenko2016`: `[sentence_word_length_chars, word_num]` (`char-count` combined with serial index).
3. **`char-count`:** character length of current presentation string (`len(stimulus.strip())`).
4. **`token-count`:** number of GPT-2 BPE tokens in the current presentation string.
5. **`static-wte`:** mean of uncontextualized GPT-2 input token embeddings (`wte`) for the current presentation (plus a `static-wte-story-mean` or unigram frequency baseline if desired, fixed before running).
6. **`gpt2-untrained`:** randomly initialized `gpt2` (`torch.manual_seed(0)`), passed through the exact same cumulative story/sentence context pipeline. Measures pure positional/architectural recurrence bias.
7. **`shuffled-context` control:** trained `gpt2` evaluated on the same presentations after **within-story** (on `Blank2014`) or **within-sentence** (on `Fedorenko2016`) permutation of preceding context tokens/presentations (seed `0`), keeping the target presentation itself aligned. Isolates true syntactic/discourse context integration from lexical bag-of-words and static embedding geometry.
8. **MIRAGE Track B cheap baselines (only if DUA data is provisioned):** `[tr_audio_rms, tr_video_frame_diff, tr_word_rate, tr_char_rate]` linear ridge baseline, plus single-modality `text`-only and `text+audio` ablations against full `text+audio+vision`.

---

## 3. Evaluation Metrics and Statistical Design

### 3.1 Aggregation Variants (Reported Symmetrically)

On every benchmark, compute and compare four aggregation definitions without post-hoc selection:
1. **Pooled-neuroid median** (Brain-Score default): `median` across all neuroids concatenated across subjects, averaged across CV splits (`pooled_alpha` and `per_subject_alpha`).
2. **Equal-person mean** (PREREG primary): compute each subject's per-split `median('neuroid')`, average across splits, then take the unweighted `mean` over subjects.
3. **Equal-person median**: unweighted `median` over subjects.
4. **Benchmark-specific structural sensitivity:**
   - `Blank2014`: per-fROI equal-weight aggregation and LH-only vs RH-only decomposition.
   - `Fedorenko2016`: Subject-1-excluded (`subjects {2,3,4,5}`) vs all-5-subjects (`{1..5}`), directly quantifying how much Subject `1` (`48.5%` of electrodes) pulls the pooled leaderboard.

### 3.2 Per-Person LOO Kendall `tau-b` (Trained-Only vs Control-Inclusive)

Using `pereira/ranking.py:loo_rankings`:
- For held-out subject `s`, select each model's layer maximizing the unweighted mean over the remaining `n - 1` subjects (`others`).
- Compute `tau_b(person_score[s], group_score[s])` across models separately for:
  1. **Trained-only panel** (primary measure of whether models rank consistently among real neural encoders), and
  2. **Control-inclusive panel** (trained + mandatory cheap/structural controls, testing whether shared ranking is merely driven by "trained beats trivial controls").
- Report: per-subject `tau-b`, median and range across subjects, LOO top-1 trained-model match fraction, pairwise agreement matrix (`pair_agreement`), and fixed-layer sensitivity (Brain-Score committed blocks, e.g., `distilgpt2: 5`, `gpt2: 11`, `gpt2-medium: 22`, `gpt2-large: 33`) alongside LOO layer selection.

### 3.3 Cross-Stimulus and Cross-Dataset Reliability

- **Within-benchmark split reliability:**
  - On `Blank2014` (`8` stories): split stories into two balanced 4-story halves (matched as closely as possible on presentation count) and compute within-subject and group rank correlation (`tau-b`) across the two halves.
  - On `Fedorenko2016` (`52` sentences): split into even vs odd `sentence_id` halves (`26` vs `26` sentences) and compute split-half `tau-b` per subject.
- **Cross-benchmark rank consistency:**
  - For the common model panel evaluated under matched upstream-style context rules across `Pereira2018-243`, `Pereira2018-384`, `Blank2014`, and `Fedorenko2016`, compute the `4 x 4` cross-benchmark Kendall `tau-b` matrix for equal-person rankings vs pooled-neuroid rankings. This tests whether benchmark choice changes model ordering more or less than subject choice does.

### 3.4 Out-of-Sample Model-Selection Regret (Unbiased Nested Stimulus CV)

**Why naive regret is biased upward:** Defining person `s`'s regret naively as `max_m score(s, m) - score(s, m_hat_group(-s))` on the same evaluation set suffers from selection optimism ("winner's curse"): because `score(s, m)` is noisy (especially with `p = 12` fROIs or `p = 8..9` electrodes), `E[max_m score_hat(s, m)] > max_m E[score(s, m)]`. Even if every person has the exact same true model ordering, naive in-sample regret will appear spuriously positive!

**Clean nested stimulus-CV estimator:**
Let `k in {1, ..., K}` index the independent stimulus outer test folds for person `s` (`K = 8` held-out stories on `Blank2014`; `K = 10` held-out sentence folds on `Fedorenko2016`), and let `score_fold(s, m, l; k)` denote person `s`'s median-over-neuroids Pearson `r` on held-out fold `k` for model `m`, layer `l` (where ridge weights and alpha were fit strictly on the `K - 1` training folds excluding `k`).

For each outer fold `k = 1, ..., K` and each held-out subject `s`:
1. **Group LOO selector (`m_hat_group(-s, -k)`):** Using only the `n - 1` other subjects and the `K - 1` folds excluding `k`, pick `(m_g, l_g) = argmax_{m, l} mean_{j != s, f != k} score_fold(j, m, l; f)`. (Note: restricting to trained models vs control-inclusive is reported separately.)
2. **Person-specific selector (`m_hat_own(s, -k)`):** Using only person `s`'s own scores on the `K - 1` folds excluding `k`, pick `(m_s, l_s) = argmax_{m, l} mean_{f != k} score_fold(s, m, l; f)`.
3. **Unbiased held-out evaluation on fold `k`:**
   `R_OOS(s, k) = score_fold(s, m_s, l_s; k) - score_fold(s, m_g, l_g; k)`.
4. **Subject and group summaries:**
   `R_OOS(s) = (1 / K) * sum_k R_OOS(s, k)` and group mean `mean_s R_OOS(s)`.

**Interpretation rule:**
- If `R_OOS(s) > 0` with confidence interval excluding `0`, then selecting a model from person `s`'s own data reliably beats adopting the group's LOO winner (demonstrating genuine, exploitable person-specific model preference).
- If `R_OOS(s) <= 0` (meaning person `s`'s own selector performs no better than or worse than the group's LOO winner on held-out stimuli), then individual-level differences are either smaller than estimation noise or cannot be exploited out-of-sample with `K` folds and `p` neuroids, so the group prior acts as beneficial variance reduction. Report this result honestly without re-labeling noise as personalization.
- Note on fixed-layer vs joint `(model, layer)` regret: also compute the **model-only regret** where layer `l` is fixed to the LOO group-best layer from `-k` for both `m_s` and `m_g`, separating layer-tuning noise from model-family preference.

### 3.5 Block-Exchangeable Null Simulations and Uncertainty CIs (Pre-Interpretation Gate)

Before interpreting ANY real-data score, cross-subject agreement, or regret on a new benchmark, run and pass the following statistical validation gates (matching `pereira/audit_v2/PROTOCOL.md`):

1. **Block-exchangeable permutation null (`B = 100`, seeds `0..99`, all subjects x all `(model, layer)` cells):**
   - `Blank2014`: **Whole-story block permutation** (permute the `8` stories' neural blocks intact within each subject, keeping `timepoint_value` order inside each story intact; `8! = 40,320` permutations). Because story lengths differ (`135..189`), verify that `GroupKFold(n_splits=8)` still assigns one whole story per fold and preserves within-story autocorrelation. Additionally run `B = 20` **within-story sentence-block permutation** (permuting whole sentences within each story) to isolate story-level drift vs local syntactic tracking.
   - `Fedorenko2016`: **Whole-sentence block permutation** (permute the `52` size-8 sentence blocks intact within each subject; `52! > 8e67` permutations). This preserves within-sentence serial-position (`word_num`) and neural autocorrelation structure while breaking stimulus-brain alignment. Also run `B = 20` **within-sentence word permutation** as a diagnostic for word-position (`word_num`) artifacts.
   - **Precommitted Bias Gate (STOP / RE-PLAN criterion):** Across `B = 100` block permutations, if the global null mean OR any `(model, layer)` null mean exceeds `max(3 * MC_SE, 0.005)` in the positive direction, STOP and debug CV/standardization/stimulus alignment before interpreting any real score.
   - Report empirical null SD, `p95`/`p99` of `|r|`, and empirical family-wise `max_{s,m,l} |r|` across the `B = 100` sweeps.
2. **Cluster-bootstrap 95% CIs (`B_boot = 2000`, seed `20261216`):**
   - Resample held-out stimulus clusters with replacement (`8` held-out stories on `Blank2014`, `52` held-out sentences or `10` outer folds on `Fedorenko2016`) to form 95% CIs on per-subject scores, pairwise model differences, `tau-b`, and `R_OOS`.
   - **Calibration check:** Before reporting real CIs, verify empirical coverage on `B = 100` block-null runs (checking that nominal 95% cluster-bootstrap CIs on `r` cover `0` approximately 95% of the time, flagging under-coverage if `K = 8` stories is too small for standard bootstrap and supplementing with exact delete-1 jackknife / `t`-intervals over `8` stories).
3. **Model-label permutation null (`tau_null`, `10,000` permutations, seed `0`):**
   - Computed separately for trained-only and control-inclusive panels. Note explicitly alongside every table that with `n = 5` subjects (`Blank2014`, `Fedorenko2016`) or `n = 4` (`MIRAGE`), `tau_null` tests model-label exchangeability conditional on the observed `5` subjects, NOT population-level generalization across humans.

---

## 4. Reusable Brain-Score Subject-Level Ranking API Sketch

To prevent ad-hoc script divergence across `Pereira2018`, `Blank2014`, and `Fedorenko2016`, Phase 5 should implement one small deep module (for example `pereira/audit_v2/subject_ranking.py`) consuming either a Brain-Score `Score` object (extracting `Score.attrs['raw']`) or a generic per-neuroid `xr.DataArray` (`dims` containing `'neuroid'` and optionally `'split'`, `'model'`, `'layer'`).

### 4.1 Verified Brain-Score `Score.attrs['raw']` Traversal Quirk

Inspection of `brainscore_language/benchmarks/{blank2014,fedorenko2016,pereira2018}/benchmark.py` and `utils/transformations.py` established an important structural detail:
- Inside `CrossRegressedCorrelation` + `CrossValidation`, `raw_score.attrs['raw']` has dims `('split', 'neuroid')` with all original neuroid coordinates (`subject_id` or `subject_UID`, `neuroid_id`, etc.) preserved.
- After `ceiling_normalize(raw_score, self.ceiling)`, `layer_score.attrs['raw']` is `raw_score`, so the per-neuroid tensor sits two levels down at `layer_score.attrs['raw'].attrs['raw']`.
- In `Blank2014.__call__` and `Fedorenko2016.__call__`, the outer `score.attrs['raw'] = Score(np.mean([s.attrs['raw'] for s in layer_scores.values()]))` collapses the `raw` attribute into a scalar! Therefore, any Brain-Score adapter MUST inspect `score.attrs['layer_scores'][layer_name]` (walking `.attrs['raw']` until `'neuroid'` is in `dims`), rather than assuming `score.attrs['raw']` directly contains `'neuroid'`.

### 4.2 Minimal Module Interface

```python
"""Reusable subject-level ranking, aggregation-delta, and nested-CV regret API."""
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence
import numpy as np
import xarray as xr


@dataclass(frozen=True)
class SubjectAuditReport:
    subjects: list[str]
    subject_neuroid_counts: np.ndarray        # [n_subjects]
    models: list[str]
    layers: list[str]
    per_subject_scores: np.ndarray            # [n_subjects, n_models, n_layers], NaN-padded
    per_split_subject_scores: np.ndarray | None  # [n_splits, n_subjects, n_models, n_layers]
    pooled_neuroid_scores: np.ndarray         # [n_models, n_layers]
    equal_person_mean_scores: np.ndarray      # [n_models, n_layers]
    equal_person_median_scores: np.ndarray    # [n_models, n_layers]
    aggregation_delta: dict                   # pooled vs equal-person tau, top-1 match, max rank shift
    loo_all: dict                             # loo_rankings + tau_null + pair_agreement (all models)
    loo_trained: dict | None                  # same restricted to trained_mask
    regret_oos: dict | None                   # nested fold/story OOS regret + CIs if split scores present


def extract_neuroid_scores(
    score_or_da: xr.DataArray,
    subject_coord: str | None = None,
) -> xr.DataArray:
    """Walk Brain-Score Score.attrs['raw'] / layer_scores to return DataArray with 'neuroid' dim.

    Auto-detects subject_coord in ('subject_id', 'subject_UID', 'subject') when None.
    Raises ValueError with explicit available dims/coords if no neuroid-level tensor is found.
    """


def extract_multi_model_panel(
    model_scores: Mapping[str, Mapping[str, xr.DataArray] | xr.DataArray],
    subject_coord: str | None = None,
) -> tuple[xr.DataArray, np.ndarray, list[str], list[str], list[str]]:
    """Normalize {model: {layer: Score} or Score} into aligned per-split and per-neuroid arrays."""


def aggregate_by_subject(
    neuroid_scores: xr.DataArray,
    subject_coord: str,
    min_neuroids: int = 1,
) -> tuple[np.ndarray, np.ndarray | None, list[str], np.ndarray]:
    """Compute per-subject median('neuroid') per split, then mean('split').

    Returns (subject_scores, split_subject_scores, subjects, neuroid_counts).
    """


def compute_aggregation_delta(
    neuroid_scores: xr.DataArray,
    subject_scores: np.ndarray,
    model_names: Sequence[str],
    layer_idx: np.ndarray | None = None,
) -> dict:
    """Compare Brain-Score pooled-neuroid median against equal-person mean and median."""


def compute_nested_oos_regret(
    per_split_subject_scores: np.ndarray,
    trained_mask: np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 20261216,
) -> dict:
    """Estimate out-of-sample model-selection regret R_OOS(s) via leave-one-split-out CV.

    Returns per-subject joint-(model, layer) regret, fixed-layer model-only regret,
    and cluster-bootstrap 95% CIs across the K outer splits.
    """


def audit_subject_rankings(
    model_scores: Mapping[str, Mapping[str, xr.DataArray] | xr.DataArray],
    trained_models: Iterable[str],
    subject_coord: str | None = None,
    n_perm_tau: int = 10000,
    n_boot: int = 2000,
    seed: int = 20261216,
) -> SubjectAuditReport:
    """Single entry point: extract neuroid tensors, aggregate by subject, run LOO, delta, and regret."""
```

Design boundaries:
- **Zero model or dataset loading inside `subject_ranking.py`**: pure `numpy`/`scipy`/`xarray` transformation layer, directly testable with synthetic `Score` / `DataArray` fixtures (including unbalanced subjects like `{47, 8, 9, 15, 18}` and missing `layer_scores` paths).
- **Explicit split-axis preservation**: keeps `'split'` intact through `aggregate_by_subject` so `compute_nested_oos_regret` and bootstrap CIs require zero re-fitting of ridge models.
- **Reuse of `pereira/ranking.py`**: `audit_subject_rankings` delegates LOO ranking, `tau_null`, and `pair_agreement` directly to `pereira/ranking.py` rather than duplicating ranking math.

---

## 5. Pre-Registration Checklist and Resource / Runtime Gates

No Phase 5 benchmark score may be computed or reported until every item below is checked off and committed before running real-data scripts.

### 5.1 Pre-Registration Checklist (Freeze Before Scoring)

- [ ] **Exact assembly hashes verified:** `assy_Blank2014_fROI.nc` (`af1e868821b897cb1684e4c8dcd33977121ef552`) and `assy_Fedorenko2016_language.nc` (`2966b6d78e972a72068aa6907377483f427e8d9a`).
- [ ] **Subject and neuroid inclusion frozen:** all `5` subjects (`60` neuroids) on `Blank2014`; all `5` subjects (`97` neuroids) on `Fedorenko2016`, with `min_neuroids = 1` (do NOT drop small-electrode subjects `2` and `3`, and always report counts `{47, 8, 9, 15, 18}`).
- [ ] **Exact model panel frozen:** 7 trained models + 7 mandatory cheap/structural controls (`word-count`/`word-position`, `sentence-length`/`structural-timing`, `char-count`, `token-count`, `static-wte`, `gpt2-untrained`, `shuffled-context`), plus any offline-verified scale-ladder models (`pythia`/`opt`/`qwen2.5`) locked before first run. Offline env enforced: `HF_HUB_OFFLINE=1 HF_HOME=C:\claude_scratch\work\pereira\hf`.
- [ ] **Context-windowing rule frozen per model family:** cumulative story context on `Blank2014`, cumulative sentence context on `Fedorenko2016`, causal-prefix only for bidirectional models.
- [ ] **CV and Ridge pipeline parity verified:** unit tests for `subject_ranking.py` and `fast_encode.py` / `RidgeGCVTorch` equivalence (`< 1e-12` on synthetic and real-data slices, plus deliberate failure test on synthetic leakage/skewed subjects).
- [ ] **Exchangeable block-null gate (`B = 100`) passed BEFORE viewing real scores:** global and per-`(model, layer)` block-null mean `<= max(3 * MC_SE, 0.005)`.
- [ ] **Bootstrap CI calibration passed on null runs** before interpreting real CIs or `R_OOS`.
- [ ] **Non-retroactivity rule:** no model, layer rule, aggregation, or threshold is altered after seeing real benchmark scores; any post-hoc diagnostic is labeled exploratory in a dated addendum.

### 5.2 Resource, Runtime, and Governance Gates

| Target | Hardware / Environment | Expected Cost & Runtime Gate | Hard Blocker / Stop Condition |
|---|---|---|---|
| `subject_ranking.py` unit & adversarial tests | CPU (`venv-win`), `OPENBLAS_NUM_THREADS=1` | `< 10s` | Any numerical mismatch `>= 1e-12` vs reference `Score` or failure on synthetic skewed-subject test |
| `Blank2014-ridge` feature extraction + `B=100` block null + real + `R_OOS` | CPU (`venv-win`, offline HF cache) | `1,317` forward passes (8 stories), `60` neuroids, `8` folds: ~15 to 45 min total | Missing local HF model weights under `HF_HOME`, or `B=100` block-null bias gate failure (`> max(3*MC_SE, 0.005)`) |
| `Fedorenko2016-ridge` feature extraction + `B=100` block null + real + `R_OOS` | CPU (`venv-win`, offline HF cache) | `416` word steps (52 short sentences), `97` neuroids, `10` folds: ~5 to 15 min total | `word-position` (`word_num`) or `shuffled-context` dominates trained models without explanation, or block-null gate failure |
| `MIRAGE / CNeuroMod` Track A (public audit) | Local repo inspection only | `< 5 min`, zero GPU/DUA needed | None |
| `MIRAGE / CNeuroMod` Track B (Friends `s06` evaluation) | Requires DUA-approved Algonauts 2025 storage + multi-GPU node (`Qwen3-Omni-30B-A3B`) | High (multi-hour GPU feature extraction + terabyte-class cache) | **HARD-BLOCKED by default:** do NOT attempt without explicit user-provisioned DUA data path and GPU allocation |
