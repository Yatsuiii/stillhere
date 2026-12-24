# Repository workflow and research rules

These instructions apply to all code, analysis, and documentation changes in this repository.

## Branch and PR workflow

- Never commit directly to `main`.
- Never merge any pull request, enable auto-merge, or deploy without explicit per-change approval from the repository owner.
- Make every code, protocol, analysis, and documentation change on a dedicated feature branch.
- Before pushing a feature branch:
  1. Inspect the full diff for secrets, API keys, credentials, private user data, local absolute user paths, session/transcript links, AI attribution footers, em dashes (`\u2014`), and oversized files (`> 10 MB`).
  2. Never commit raw neural datasets (`.nc`), cached feature matrices (`.npy` outside existing small committed result arrays), or bulky per-neuroid exports (`.csv.gz`).
  3. Run the relevant test suite locally (for Pereira/Brain-Score ranking work: `pytest -q pereira`, including a check that pure-numpy core tests pass without `xarray` installed to match CI).
- Push only the feature branch and open a **draft** pull request for review.

## Research and methodological standards

- Freeze protocols (scoring metric, CV splits, layer-selection rules, model panel, control definitions, and null gates) in a dated `PROTOCOL.md` commit before inspecting new real-data results.
- Keep pooled Brain-Score scores distinct from equal-person aggregates and leave-one-person-out (LOO) per-person rankings. Never select the favorable variant after viewing results.
- Preserve and report every failed control, null bias, negative result, missingness rate, and participant overlap. Do not drop or rationalize failed controls without empirical evidence.
- Verify custom ridge/GCV implementations numerically against `sklearn.linear_model.RidgeCV` (`< 1e-10`) on synthetic and real-data slices.
- Do not make clinical, diagnostic, or comprehension claims from Brain-Score encoding correlations.
- Do not run paid compute, download massive datasets, or send external correspondence without explicit approval.

## Code and CI hygiene

- Core ranking and auditing modules tested by `.github/workflows/tests.yml` must work with `requirements-dev.txt` and `requirements-score.txt` only (no hard top-level imports of `xarray`, `torch`, or `transformers`). Guard optional `xarray` tests with `pytest.importorskip("xarray")`.
- Do not add AI attribution (co-author trailers, credits, footers), agent session links, or em dashes (`\u2014`) in code, comments, docs, or commit messages.
