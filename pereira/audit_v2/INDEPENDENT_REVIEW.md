# Independent Phase 4 Review: Pereira 2018 Per-Person vs Leave-One-Out Audit (`pereira-audit-v2`)

**Reviewed target:** `C:\claude_scratch\work\pereira\stillhere-audit` (branch `pereira-audit-v2`, HEAD `33c5dea8bffe7703f4448317366c22eeee72667d`)  
**Independent check script (outside repo):** `C:\claude_scratch\work\pereira\out_audit\independent_check.py`  
**Overall Readiness Verdict:** **CONDITIONAL PASS** (all code, numerical artifacts, statistical diagnostics, and figures verified exact; 3 minor prose inaccuracies found in `pereira/audit_v2/METHODS_AND_RESULTS.md` must be corrected before external sharing).

---

## 1. Git Chronology, Branch Isolation, and Hygiene Check

Verified directly via `git -c safe.directory=* -C C:\claude_scratch\work\pereira\stillhere-audit`:

- **`main` untouched:** `21eb426bd1cb218901f47b98ab838169b1c388bd`
- **`pereira-per-person-ranking` untouched:** `c1ffd3ab995d614388cfdd2548671a4d417f2c78` (`git diff --stat 87efc74 c1ffd3a` is empty; tree matches `origin/pereira-per-person-ranking` at `87efc7492bfb2e66bbf81cde645b550e46fd598a`).
- **Working tree state:** Clean (`## pereira-audit-v2` with zero modified or untracked files).
- **Pre-registration chronology verified:**
  - `a2a8dbd61a19047d92b6d82e6b9f355c4011940d` (`2026-12-16 11:03:39 +0530`) committed `pereira/audit_v2/PROTOCOL.md`, `env_freeze.txt`, `fast_encode.py`, and `test_audit_v2.py` **3 hours 40 minutes before** results commit `33c5dea8bffe7703f4448317366c22eeee72667d` (`2026-12-16 14:44:02 +0530`).
- **Hygiene scan across `pereira/` (including `pereira/audit_v2/*.py`, `*.md`, `*.txt`) and recent commit messages (`a2a8dbd`, `33c5dea`):**
  - Em dashes (`\u2014`): **0** found.
  - AI `Co-Authored-By` footers or AI attribution strings (excluding the local filesystem folder name `claude_scratch`): **0** found.
  - Agent session or transcript links: **0** found. (Note: `main` commit history prior to `21eb426` includes historical merge commit `1d8eeb38` predating this audit branch.)

---

## 2. Pytest Verification

Executed directly from `C:\claude_scratch\work\pereira\stillhere-audit` using `C:\claude_scratch\work\pereira\venv-win\Scripts\python.exe`:

1. **Pereira & Audit v2 test suite** (`-m pytest -q pereira/test_encode.py pereira/test_ranking.py pereira/audit_v2/test_audit_v2.py` and `-m pytest -q pereira`):
   - **Result:** `23 passed` (`0` failed, `0` errors, `0` skipped) in `20.93s` (explicit file list) and `16.78s` (`pereira/` directory).
   - No other Pereira test files exist in the repository.
2. **Full-repository `pytest -q`:**
   - **Result:** `14 failed, 349 passed, 29 skipped, 291 errors in 400.86s (0:06:40)`.
   - All `14` failures and `291` errors occur in unrelated `tests/` outside `pereira/` (primarily Windows `tmp_path` `PermissionError` in `tests/test_web_app.py`, `tests/test_worker.py`, `tests/test_web_serve_fresh.py` and missing non-Pereira StillHere film/planner fixtures). Zero failures or errors occur in `pereira/` or `veq/`.

---

## 3. Independent End-to-End Real-Data Reproduction and Leakage Audit

An independent script (`C:\claude_scratch\work\pereira\out_audit\independent_check.py`) was written from scratch without importing any module from `pereira/` or `pereira/audit_v2/`. It reads `C:\claude_scratch\work\pereira\data\assy_Pereira2018_language.nc`, `C:\claude_scratch\work\pereira\data\ceiling_Pereira2018_243sentences-ridge.nc`, `C:\claude_scratch\work\pereira\out\243sentences\features\`, and `C:\claude_scratch\work\pereira\out_audit\passage_features\243sentences\` directly.

### 3.1 Dec 11 Isolated-Sentence Pipeline (`243sentences`, `N = 243`, `24` stories, `6` subjects)

- **Full `6 x 148` independent numpy SVD sweep** (118.49s across 6 workers):
  - `max |indep_scores - pereira/results/243sentences/scores.npy| = 8.604e-16`.
- **Plain `sklearn` (`StandardScaler` + `Ridge(fit_intercept=True, solver="svd")` + `GroupKFold`) verification across all `6 x 10 = 60` LOO subject-model cells** (105.62s across 6 workers):
  - `max |sklearn_score - uncertainty_sensitivity_243.json person_score| = 7.355e-16`.
- **Independent LOO ranking reproduction vs `uncertainty_sensitivity_243.json`:**
  - **All 10 models:** exact `layer` matrix match; `max |diff| < 1e-12` on `person_score`, `group_score`, and `tau` (`[0.3333, 0.1556, 0.0667, 0.2889, 0.2444, 0.1556]`); `median_tau = 0.200000`.
  - **Trained-only 7 models:** exact `layer` matrix match; `max |diff| < 1e-12`; `tau = [-0.0476, 0.1429, 0.4286, 0.0476, -0.4286, -0.3333]`; `median_tau = 0.000000`.

### 3.2 Upstream Brain-Score `RidgeCV` Reproduction (`243sentences`, committed GPT layers)

Using literal `GroupKFold(n_splits=10, shuffle=True, random_state=1234)` on `story`, unstandardized `X`, `sklearn.linear_model.RidgeCV(alphas=np.logspace(-3, 3, 7), fit_intercept=True)`, `+1e-8` Pearson `r`, and `ceiling = 0.133707`:

- `distilgpt2` (`L5`): `pooled_raw = 0.109795`, `ceiled = 0.821160`
- `gpt2` (`L11`): `pooled_raw = 0.111690`, `ceiled = 0.835329`
- `gpt2-medium` (`L22`): `pooled_raw = 0.087581`, `ceiled = 0.655017`
- `gpt2-large` (`L33`): `pooled_raw = 0.106115`, `ceiled = 0.793635`
- **Comparison vs `pereira/audit_v2/results/upstream_per_subject_243.json`:**
  - `max_pooled_diff` (raw, ceiled, and per-subject medians under `pooled_alpha`) `= 1.288e-14`.
  - `max_per_subj_diff` (per-subject `RidgeCV`) `= 2.748e-15`.
  - `committed4_median_tau = -0.5000` (exact match).

### 3.3 Code Audit for Leakage, Ties, and Confound Handling

- **Zero leakage confirmed** in `pereira/encode.py`, `pereira/ranking.py`, `pereira/audit_v2/fast_encode.py`, `pereira/audit_v2/diagnostics.py`, and `pereira/audit_v2/upstream_repro.py`:
  - Feature standardization (`_standardize`) uses training fold statistics only (`X[tr]` outer, `Xtr[itr]` inner). Zero feature columns have `sd < 1e-6`, so double-standardization cancels algebraically (`max_abs_diff = 0.0` vs single standardization in `phase1_audit.json`, corroborated by `7.355e-16` match to `StandardScaler`).
  - `GroupKFold` strictly isolates whole stories across outer (`5`-fold) and inner (`4`-fold) splits; `ranking.loo_rankings` selects `layer[s, m]` from `others = [j != s]` only.
  - Ties: `0` layer, `person_score`, or `group_score` ties exist in real `243` or `384` outputs; `pair_agreement` treats `person` ties (`p == 0`) as non-agreement; `fast_tau_null` falls back to `ranking.tau_null` whenever ties exist.
- **Failed controls and position confound verified from raw JSONs:**
  - `uniform_row_perm` (`B = 100`) has global mean `-0.00209 +/- 0.00124` (`243`) and `+0.00043 +/- 0.00070` (`384`), with `0 / 148` cells exceeding the bias gate (`max(3 * MC_SE, 0.005)`). Breaking voxel spatial correlation (`indep_voxel_perm`, row-shuffled on `243`) shrinks cell SD from `0.0393` to `0.0030` (`13.2x`) and median family-wise `max |r|` from `0.1132` to `0.0091` (`12.5x`), proving the Dec 11 `+/-0.05` rule failed due to correlated voxels rather than leakage.
  - `block_perm` (`B = 100`) fails the positive bias gate (`+0.00496 +/- 0.00148`, `56 / 148` cells on `243`; `+0.02813 +/- 0.00089`, `143 / 148` cells on `384`; `+0.04435 +/- 0.00037` under upstream cumulative context on `243`). `position_diagnostic.json` verifies that explicit `within_story_rel_pos` scores `+0.07110` (`243`), explicit `within_passage_pos` (`0..3`) scores `+0.10122` (`384`), and `block_perm_shuffled_within` eliminates the bias (`+0.00087 +/- 0.00123`, `z = +0.71` on `243`; `+0.00054 +/- 0.00084`, `z = +0.64` on `384`).
- **Additional exports checked:** `C:\claude_scratch\work\pereira\out_audit\exports\pereira_243_per_neuroid.csv.gz` has `8,031` data rows (`8,032` lines with header) and `pereira_384_per_neuroid.csv.gz` has `12,155` data rows (`12,156` lines with header).

---

## 4. Visual and Programmatic Figure-to-Data Consistency

All three PNGs in `pereira/audit_v2/results/` were inspected directly and cross-checked against `uncertainty_sensitivity_{243,384}.json`, `phase2_diagnostics_{243,384}.json`, `position_diagnostic.json`, and `upstream_per_subject_{243,384}.json`:

1. **`243sentences_ranking_verified.png`:**
   - Subtitle (`n = 6`, `All 10 models median tau-b = 0.200 (null p95 = 0.200, p = 0.0540)`, `7 trained LMs median tau-b = 0.000 (null p95 = 0.238, p = 0.5561)`, `Upstream passage-context RidgeGCV check: tau_10 = +0.489, tau_7 = +0.381`) matches JSONs exactly.
   - All 6 subplot titles (`018: +0.333/-0.048`, `215: +0.156/+0.143`, `288: +0.067/+0.429`, `289: +0.289/+0.048`, `296: +0.244/-0.429`, `426: +0.156/-0.333`), plotted markers, 95% bootstrap CIs, and `#k` rank labels match `uncertainty_sensitivity_243.json`.
2. **`384sentences_ranking_verified.png`:**
   - Subtitle (`n = 9`, `5/6 subjects from 243 overlap`, `All 10 models median tau-b = 0.556 (null p95 = 0.156, p = 0.0000)`, `7 trained LMs median tau-b = 0.429 (null p95 = 0.238, p = 0.0001)`, `Upstream ... tau_10 = +0.511, tau_7 = +0.429`) and all 9 subplot titles match JSONs exactly.
3. **`c2_null_diagnostics.png`:**
   - Top panels match `phase2_diagnostics_{243,384}.json`: `Dec 11 max |r|` lines at `0.129` (`243` seed_3 `0.129191`) and `0.130` (`384` seed_1 `0.129910`), plus exact empirical SDs and family-wise max `|r|` medians and `[min, p95]` whiskers.
   - Bottom panels match `position_diagnostic.json` across all 4 permutation conditions (`global`, `word-count_L0`, `gpt2_L11`) and the `+0.005` bias gate line.

### Discrepancies Found in `pereira/audit_v2/METHODS_AND_RESULTS.md`

Cross-checking narrative text against the raw JSONs uncovered **3 minor text inaccuracies** in `METHODS_AND_RESULTS.md` (none affect the code, JSONs, CSVs, or figures):

1. **Line 103 (factual overstatement on upstream `243sentences` ceiling):** States *"peak pooled raw scores exceed ceiling (`0.1337`, clipped to `1.0`) for all 7 trained models AND `word-count` (`0.1381`)"*. In `upstream_per_subject_243.json`, only **5 of the 7** trained models exceed `0.133707` (`gpt2 = 0.1649`, `gpt2-medium = 0.1779`, `gpt2-large = 0.1908`, `distilgpt2 = 0.1590`, `roberta-large = 0.1380`) plus `word-count` (`0.1381`). Both `roberta-base` (`0.1326`, ceiled `0.9917`) and `bert-base-uncased` (`0.1311`, ceiled `0.9804`) stay slightly below `0.133707`.
2. **Lines 13-14 (unlabeled switch between bootstrap CI modes):** Line 13 cites `[-0.022, +0.444]` for `all_10_models` (`reselected_loo_layers` in `uncertainty_sensitivity_243.json`, whereas `fixed_loo_layers` is `[-0.044, +0.422]`), while Line 14 cites `[-0.381, +0.381]` for `trained_only_7` (`fixed_loo_layers`, whereas `reselected_loo_layers` is `[-0.333, +0.429]`). Both intervals should be labeled consistently (or `fixed_loo_layers` / `reselected_loo_layers` stated explicitly).
3. **Line 15 (variant count wording):** States *"Across `4` sensitivity variants using LOO or own-best layer selection on trained LMs, median `tau-b` stays between `-0.095` and `+0.095`."* In `uncertainty_sensitivity_243.json`, there are **6** such variants (`3` aggregations x `2` layer rules: `0.000`, `+0.095`, `0.000`, `0.000`, `-0.095`, `-0.048`), all within `[-0.095, +0.095]`.

---

## 5. Entry Gates for Sharing and Reproducibility Limitations

| Gate | Requirement | Score | Evidence |
| --- | --- | --- | --- |
| **1** | Clear methods & reproducibility (pinned commands, SHA/env/limitations documented) | **CONDITIONAL** | `PROTOCOL.md`, `env_freeze.txt`, dataset SHA-1/SHA-256, HF snapshot SHAs, and pinned commands are complete, and `independent_check.py` reproduced numbers to `<= 1.29e-14`. Conditional only on fixing the 3 text discrepancies in `METHODS_AND_RESULTS.md` and noting absolute path coupling (below). |
| **2** | Explicit handling of every failed control (Dec 11 C2 `+/-0.05` AND Phase 2 `block_perm` position confound) | **PASS** | Original `PREREG.md` and `PROTOCOL.md` remain frozen; both C2 (`max |r| = 0.129/0.130`) and `block_perm` (`FAIL_STOP` on `56/148` and `143/148` cells) are reported prominently, diagnosed via `indep_voxel_perm` and `position_diagnostic.py`, and used to constrain claims. |
| **3** | Zero leakage verified by independent implementation & adversarial tests | **PASS** | `23/23` `pereira/` tests pass (including 3 deliberate leakage detectors); independent plain `sklearn` (`StandardScaler` + `Ridge` + `GroupKFold` and `RidgeCV`) matches saved `scores.npy` (`8.604e-16`), `6x10` LOO (`7.355e-16`), and upstream `RidgeCV` (`1.288e-14`). |
| **4** | Figures verified programmatically and visually against saved data | **PASS** | Visual inspection of `243sentences_ranking_verified.png`, `384sentences_ranking_verified.png`, and `c2_null_diagnostics.png` matches `uncertainty_sensitivity_{243,384}.json`, `phase2_diagnostics_{243,384}.json`, `position_diagnostic.json`, and `upstream_per_subject_{243,384}.json`. |
| **5** | No unsupported, cherry-picked, clinical/diagnostic, or inflated claims | **CONDITIONAL** | Overall framing is honest (`tau_7 = 0.000` null result, `5/6` overlap caveat, zero clinical claims), but `METHODS_AND_RESULTS.md` line 103 overstates `7/7` (actual `5/7`) trained models exceeding ceiling `0.1337` on `243sentences`. Patching lines 13-15 and 103 clears this gate cleanly. |

### Documented Reproducibility Limitations

1. **Windows HF `IntxLNK\x01` symlink cache:** `C:\claude_scratch\work\pereira\hf\hub\` was populated under Linux `ntfs-3g`, leaving `IntxLNK\x01` stubs rather than native Windows symlinks. Offline re-extraction on Windows requires read-only hardlink/stub resolution (`upstream_repro.py:resolve_intxlnk`).
2. **Hardcoded absolute paths:** `diagnostics.py`, `position_diagnostic.py`, and `upstream_repro.py` hardcode `C:\claude_scratch\work\pereira\...` paths (`NC_PATH`, `FEAT_BASE`, `HF_HOME`), requiring path overrides or matching directory layout on another machine.
3. **Anti-conservative CV bootstrap CIs:** As verified in `uncertainty_sensitivity_243.json`, 24-story OOF bootstrap 95% CIs cover `0` on `84.5%` (`uniform_row_perm`) and `83.9%` (`block_perm`) of null cells due to overlapping outer CV training folds, and fold-SE normal CIs cover `69.2-72.0%`.
4. **Non-independence of `384sentences`:** `5` of `6` subjects in `243sentences` (`018`, `288`, `289`, `296`, `426`) overlap with `384sentences`, and `384sentences` shows stronger `within_passage_pos` alignment (`+0.1012`), so `384sentences` cannot be treated as independent validation.

---

## 6. Post-Patch Addendum (`METHODS_AND_RESULTS.md` Verification)

Re-read `C:\claude_scratch\work\pereira\stillhere-audit\pereira\audit_v2\METHODS_AND_RESULTS.md` (lines 12-16, 103, and 144) directly against `uncertainty_sensitivity_243.json` and `upstream_per_subject_243.json`:

1. **Bootstrap CI labels (lines 13-14): RESOLVED.** Both `fixed_loo_layers` (`[-0.044, +0.422]` for all-10; `[-0.381, +0.381]` for trained-7) and `reselected_loo_layers` (`[-0.022, +0.444]` for all-10; `[-0.333, +0.429]` for trained-7) are now explicitly labeled and match `uncertainty_sensitivity_243.json` exactly.
2. **Sensitivity variant count (line 15): RESOLVED.** Updated to `6` variants (`3` aggregations x `2` layer rules: `loo_group_best` and `own_best`), matching `uncertainty_sensitivity_243.json` (`0.000, +0.095, 0.000, 0.000, -0.095, -0.048`, all within `[-0.095, +0.095]`).
3. **Upstream `243sentences` ceiling count (line 103): RESOLVED.** Corrected to `5` of the `7` trained models exceeding `0.133707` (`gpt2 = 0.1649`, `gpt2-medium = 0.1779`, `gpt2-large = 0.1908`, `distilgpt2 = 0.1590`, `roberta-large = 0.1380`) plus `word-count` (`0.1381`), with `roberta-base` (`0.1326`, ceiled `0.9917`) and `bert-base-uncased` (`0.1311`, ceiled `0.9804`) explicitly listed below `0.133707`, matching `upstream_per_subject_243.json` exactly.
4. **Reproducibility notes & hygiene (line 144): VERIFIED.** Local `C:\claude_scratch\work\pereira\...` path defaults and read-only `IntxLNK\x01` resolution are documented; `0` em dashes, `0` AI attribution strings, and `0` session links present.

### Updated Gate Scores & Overall Verdict

- **Gate 1 (Clear methods & reproducibility):** **PASS** (upgraded from CONDITIONAL)
- **Gate 2 (Explicit handling of failed controls):** **PASS**
- **Gate 3 (Zero leakage verified):** **PASS**
- **Gate 4 (Figures verified against saved data):** **PASS**
- **Gate 5 (No unsupported or inflated claims):** **PASS** (upgraded from CONDITIONAL)
- **Overall Verdict:** **PASS** (all 5 Entry Gates for Sharing cleared).
