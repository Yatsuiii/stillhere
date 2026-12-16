# Follow-Up Audit Protocol: Pereira 2018 Per-Person vs Leave-One-Out Rankings (v2)

**Date committed:** 2026-12-16 (committed before any Phase 2/3 real-data script execution)
**Base commit:** `87efc7492bfb2e66bbf81cde645b550e46fd598a` (`origin/pereira-per-person-ranking`)
**Worktree branch:** `pereira-audit-v2`
**Data source:** `assy_Pereira2018_language.nc` (35,604,141 bytes; SHA-1 `f8434b4022f5b2c862f0ff2854d5b3f5f2a7fb96`; SHA-256 `9e4d695a8446485920a108b3681cdf0d9bf7bb55780d32d367d68542363629f8`). Public benchmark data only.

## 1. Non-Retroactivity Rule
The original Dec 11 `pereira/PREREG.md` and its `+-0.05` C2 threshold remain frozen and untouched. The failed C2 control (`max |median r| = 0.120` in both `243sentences` and `384sentences`, with 28.5% and 16.5% of valid model-layer cells exceeding `+-0.05`) is reported as a failed preregistered control and NEVER modified retroactively.

## 2. Verified Dataset & Block Structure
Inspected directly from `assy_Pereira2018_language.nc`:
- `243sentences`: `N = 243` unique sentences across `24` stories (`passage_label == story == passage_category`). Story sizes are `{9: 1 story, 10: 19 stories, 11: 4 stories}`. Six subjects (`018`, `215`, `288`, `289`, `296`, `426`) have `1316..1358` finite voxels; the remaining 4 subjects have `0` finite voxels (`ok.sum() >= 50` drops zero partial subjects).
- `384sentences`: `N = 384` unique sentences across `24` stories (all 24 stories have exact size `16`) and `96` passages (all 96 passages have exact size `4`). Nine subjects (`018`, `199`, `288`, `289`, `296`, `343`, `366`, `407`, `426`) have `1323..1358` finite voxels; `215` has `0` finite voxels.
- **Overlap:** 5 of the 6 `243sentences` subjects (`018`, `288`, `289`, `296`, `426`) also appear in `384sentences`. `384sentences` is secondary and NOT independent validation.

## 3. Fast SVD-Cached Engine Gate
Before running Phase 2 real-data scripts, `pereira/audit_v2/fast_encode.py` (`build_cv_cache` + `score_from_cache`) MUST pass all 10 unit/adversarial tests in `pereira/audit_v2/test_audit_v2.py` and match `pereira/encode.py:subject_score` to `< 1e-12` on both synthetic and real-data slices.

## 4. Phase 2 C2 Failure Diagnosis & Exchangeable Permutation Design
To distinguish (a) actual data/CV leakage, (b) non-exchangeability under uniform sentence shuffling, and (c) multi-voxel spatial correlation inflating null variance across correlated voxels and 148 correlated model-layer cells, we precommit the following runs on `C:\claude_scratch\work\pereira\out_audit\phase2\`:

1. **Exact C2 reproduction:** Seed `0` (plus Dec 11 seeds `1..3` on `243`, `1..2` on `384`) verified against `pereira/results/`.
2. **Primary `B = 100` Monte Carlo null sweeps (seeds `0..99`, all subjects x 148 valid model-layer cells):**
   - `uniform_row_perm`: original uniform permutation of the `N` sentence rows within each subject.
   - `block_perm`: exact story-size-preserving block permutation within each subject:
     - On `243sentences`: **size-matched story-block permutation** (permute the 19 size-10 stories among themselves and the 4 size-11 stories among themselves, keeping the single size-9 story fixed; `19! * 4! > 2.9e18` permutations). This preserves within-story temporal/semantic autocorrelation AND exact `GroupKFold` story sizes.
     - On `384sentences`: **whole-story block permutation** (permute all 24 size-16 stories as intact blocks; `24! > 6.2e23` permutations). In addition, run `passage_block_perm` (`B = 20` seeds `0..19`, permuting the 96 size-4 passages as intact blocks) as a diagnostic comparison.
3. **Diagnostic mechanism controls (`B = 20` seeds `0..19`, all subjects x 148 model-layer cells):**
   - `indep_voxel_perm`: independently permute the `N` sentence rows for each voxel column `v` within each subject (uniform on `243` and story-block on `384`). Directly tests Hypothesis H1 (whether strong inter-voxel correlation drives the high SD of `median_v r` and `max |r|`).
   - `within_story_perm`: permute sentence rows *only within* each story (preserving story-level means and story membership). Directly separates between-story signal from within-story sentence-level signal.
4. **Precommitted Statistical Bias Gate (Kill / Stop Criterion):**
   - Compute Monte Carlo mean, `MC_SE = std / sqrt(B)`, and 95% CI across `B = 100` seeds globally and per `(model, layer)`.
   - **STOP / RE-PLAN GATE:** If the global exchangeable (`block_perm`) null mean OR any `(model, layer)` mean over `B = 100` seeds exceeds `max(3 * MC_SE, 0.005)` (in positive direction), STOP and investigate unexplained leakage/bias rather than declaring the C2 failure "just noise".
   - Report empirical null SD, p95/p99 of `|r|`, empirical family-wise maximum distribution (`median`, `p95`, `p99` of `max_{s,m,l} |r|` across `B = 100` seeds), and exact share of cells with `|r| > 0.05` (+/- MC SE).

## 5. Uncertainty, Trained-Only vs Control-Inclusive, and Sensitivity Grid
All variants below are precommitted and reported symmetrically without post-hoc selection:
- **Per-fold & per-story uncertainty:** Record the 5 outer-fold voxel medians and per-story (`24` held-out stories) out-of-fold voxel correlations. Compute:
  - Fold-level SE across the 5 outer folds;
  - Within-fold story-cluster / held-out story bootstrap (`B_boot = 2000`, seed `20261216`) 95% CIs on per-subject model scores, pairwise model score differences (`m1 - m2`), per-person Kendall `tau-b`, and top-model win probabilities. Validate the bootstrap CI calibration on null data before reporting.
- **Model panel separation:** Report LOO Kendall `tau-b`, median `tau-b`, `tau_null` (`10,000` label permutations, seed `0`), and pairwise agreement separately for:
  1. All 10 models (PREREG panel: 7 trained + 3 controls), and
  2. Trained-only (7 models: `gpt2`, `gpt2-medium`, `gpt2-large`, `distilgpt2`, `roberta-base`, `roberta-large`, `bert-base-uncased`).
- **Sensitivity grid (all reported):**
  1. Aggregation: Equal-person mean (PREREG) vs Equal-person median vs Pooled-voxel median (Brain-Score).
  2. Layer selection: LOO group-best (PREREG) vs Fixed Brain-Score committed GPT layers (`distilgpt2: block 5`, `gpt2: block 11`, `gpt2-medium: block 22`, `gpt2-large: block 33`) vs Own-best layer (diagnostic upper-bound only).
  3. Pipeline: Dec 11 isolated-sentence 5-fold standardized ridge vs Upstream-faithful Brain-Score passage-context 10-fold GCV ridge.

## 6. Phase 3 Upstream Brain-Score Reproduction & Exports
- Extract cumulative passage-context features on CPU (`prepare_context`, hooking transformer blocks before `ln_f` for GPT-family models; passage-context mean over non-special tokens for BERT/RoBERTa, noting upstream `HuggingfaceSubject` only implements causal LM hooks).
- Run `GroupKFold(n_splits=10, shuffle=True, random_state=1234)` on `story`, unstandardized features, `RidgeCV(alphas=np.logspace(-3, 3, 7), fit_intercept=True)` (verified numerically against `RidgeGCVTorch`), `+1e-8` batched Pearson r, in both `pooled_alpha` (official pooled-voxel median + official S3 ceiling normalization) and `per_subject_alpha` modes, plus a `B = 20` block-permutation null check on the upstream pipeline.
- Export per-neuroid scores (`.csv.gz` in `out_audit/exports/`) and per-subject tables (`pereira/audit_v2/results/upstream_per_subject_{243,384}.{csv,json}`).
