"""Generate Phase 5 figures strictly from saved Blank2014, Fedorenko2016, and Dec 16 Pereira JSONs."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

PHASE5_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PHASE5_DIR / "results"
AUDIT_RESULTS_DIR = PHASE5_DIR.parent / "results"

TRAINED_SET = {
    "gpt2",
    "gpt2-medium",
    "gpt2-large",
    "distilgpt2",
    "roberta-base",
    "roberta-large",
    "bert-base-uncased",
}

SHORT = {
    "gpt2": "gpt2",
    "gpt2-medium": "gpt2-med",
    "gpt2-large": "gpt2-lrg",
    "distilgpt2": "distilgpt2",
    "roberta-base": "roberta-b",
    "roberta-large": "roberta-l",
    "bert-base-uncased": "bert-base",
    "gpt2-untrained": "gpt2-untr",
    "static-wte": "static-wte",
    "word-count": "word-cnt",
    "word-position": "word-pos",
    "structural-timing": "struct-tim",
    "char-count": "char-cnt",
    "token-count": "tok-cnt",
    "shuffled-context": "shuf-ctx",
}


def _plot_person_panel(ax, subj_label, models, ps, gs, tau_all, tau_tr, xmin, xmax):
    order = np.argsort(gs, kind="mergesort")
    y = np.arange(len(models))
    ax.axvline(0.0, color="#9ca3af", lw=0.8, ls=":", zorder=1)
    ax.grid(axis="x", color="#e5e7eb", lw=0.6, zorder=0)
    for idx_y, mi in enumerate(order):
        ax.plot([gs[mi], ps[mi]], [idx_y, idx_y], color="#cbd5e1", lw=1.1, zorder=2)

    for idx_y, mi in enumerate(order):
        is_tr = models[mi] in TRAINED_SET
        col = "#1d4ed8" if is_tr else "#d97706"
        mk = "o" if is_tr else "s"
        ax.scatter([gs[mi]], [idx_y], s=26, facecolors="white", edgecolors="#4b5563", linewidths=1.0, zorder=3)
        ax.scatter([ps[mi]], [idx_y], s=32, color=col, marker=mk, zorder=4)

    ax.set_yticks(y)
    ax.set_yticklabels([SHORT.get(models[mi], models[mi]) for mi in order], fontsize=7.0)
    ax.set_xlim(xmin, xmax)
    ax.set_title(f"{subj_label}  |  tau14={tau_all:+.2f}, tau7={tau_tr:+.2f}", fontsize=8.8, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelsize=7.5)


def plot_blank2014() -> Path:
    data = json.loads((RESULTS_DIR / "blank2014_results.json").read_text(encoding="utf-8"))
    subjects = data["subjects"]
    models = data["model_names"] if "model_names" in data else data["per_subject_alpha_audit"]["model_names"]
    a14 = data["per_subject_alpha_audit"]["all_models_loo"]
    t7 = data["per_subject_alpha_audit"]["trained_only_loo"]

    all_x = [v for row in a14["person_score"] for v in row] + [v for row in a14["group_score"] for v in row]
    xmin = min(-0.05, float(min(all_x)) - 0.025)
    xmax = float(max(all_x)) + 0.03

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 9.2), dpi=220)
    axes_flat = axes.ravel()
    for si, s in enumerate(subjects):
        _plot_person_panel(
            axes_flat[si],
            f"Subject {s} (12 fROIs)",
            models,
            np.asarray(a14["person_score"][si]),
            np.asarray(a14["group_score"][si]),
            float(a14["per_subject_tau"][si]),
            float(t7["per_subject_tau"][si]),
            xmin,
            xmax,
        )
        if si >= 2:
            axes_flat[si].set_xlabel("Median voxel Pearson r (8-fold story CV)", fontsize=8.0)

    # Panel 6: Summary bars (LOO tau7, split-half within/between, LH/RH, prefix-only)
    ax = axes_flat[5]
    sh7 = data["split_half_4v4_independent"]["trained_only"]["independent_half_loo_layers"]
    jk7 = data["story_jackknife"]["trained_only"]
    labels = [
        "LOO full\n(tr7)",
        "Prefix <=1024\n(tr7)",
        "LH fROIs\n(tr7)",
        "RH fROIs\n(tr7)",
        "4v4 within\n(tr7)",
        "4v4 between\n(tr7)",
    ]
    vals = [
        float(data["per_subject_alpha_audit"]["trained_only_tau_null"]["observed_median_tau"]),
        float(data["prefix_only_1024_audit"]["trained_only_tau_null"]["observed_median_tau"]),
        float(data["lh_froi_audit"]["trained_only_tau_null"]["observed_median_tau"]),
        float(data["rh_froi_audit"]["trained_only_tau_null"]["observed_median_tau"]),
        float(sh7["overall_median_of_subject_within_tau"]),
        float(sh7["overall_median_of_subject_between_tau"]),
    ]
    cols = ["#1d4ed8", "#3b82f6", "#0f766e", "#14b8a6", "#7c3aed", "#6b7280"]
    xp = np.arange(len(labels))
    ax.bar(xp, vals, color=cols, width=0.62, edgecolor="#1f2937", linewidth=0.5, zorder=3)
    ax.errorbar([0], [vals[0]], yerr=[jk7["jk_se_median_tau"]], fmt="none", ecolor="#111827", capsize=4, zorder=4)
    ax.axhline(0.0, color="#6b7280", lw=0.8)
    ax.axhline(float(data["per_subject_alpha_audit"]["trained_only_tau_null"]["null_p95"]), color="#dc2626", ls="--", lw=1.0, label="tau7 null p95")
    for i, v in enumerate(vals):
        if i == 5:
            ax.text(i, v - 0.02, f"{v:+.2f}", ha="center", va="top", fontsize=7.2, color="white", fontweight="bold")
        else:
            off = 0.03 if v >= 0 else -0.07
            ax.text(i, v + off, f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.2)
    ax.set_xticks(xp)
    ax.set_xticklabels(labels, fontsize=6.9)
    ax.set_ylim(min(-0.45, min(vals) - 0.18), max(0.85, max(vals) + 0.22))
    ax.set_ylabel("Median Kendall tau-b", fontsize=8.0)
    ax.set_title("Trained-7 consistency & sensitivity", fontsize=8.8, fontweight="bold")
    ax.legend(fontsize=7.0, loc="upper right", frameon=True, facecolor="white")
    ax.grid(axis="y", color="#e5e7eb", lw=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Subject (7 trained LMs)", markerfacecolor="#1d4ed8", markersize=7),
        Line2D([0], [0], marker="s", color="w", label="Subject (7 controls)", markerfacecolor="#d97706", markersize=7),
        Line2D([0], [0], marker="o", color="w", label="Other-4 LOO group mean (same layer)", markerfacecolor="white", markeredgecolor="#4b5563", markersize=6.5),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=3, frameon=False, fontsize=8.2)
    med14 = float(data["per_subject_alpha_audit"]["all_models_tau_null"]["observed_median_tau"])
    med7 = float(data["per_subject_alpha_audit"]["trained_only_tau_null"]["observed_median_tau"])
    fig.suptitle(
        f"Blank2014.fROI (n=5, 8 stories, 12 fROIs/person): Per-Person vs Other-4 LOO  |  med tau14={med14:+.2f}, med tau7={med7:+.2f}",
        fontsize=11.6,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.012,
        "Raw Pearson r (no local ExtrapolationCeiling file); unstandardized RidgeCV per_subject_alpha, 8-fold story GroupKFold (seed=1234). Error bar on LOO full = 8-story jackknife SE.",
        ha="center",
        fontsize=7.5,
        color="#4b5563",
    )
    plt.tight_layout(rect=[0.01, 0.03, 0.99, 0.92])
    out = PHASE5_DIR / "blank2014_per_person_ranking.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_fedorenko2016() -> Path:
    data = json.loads((RESULTS_DIR / "fedorenko2016_results.json").read_text(encoding="utf-8"))
    subjects = data["subjects"]
    counts = data["electrode_counts"]
    models = data["per_subject_alpha_audit"]["model_names"]
    a14 = data["per_subject_alpha_audit"]["all_models_loo"]
    t7 = data["per_subject_alpha_audit"]["trained_only_loo"]

    all_x = [v for row in a14["person_score"] for v in row] + [v for row in a14["group_score"] for v in row]
    xmin = min(-0.08, float(min(all_x)) - 0.025)
    xmax = float(max(all_x)) + 0.03

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 9.2), dpi=220)
    axes_flat = axes.ravel()
    for si, s in enumerate(subjects):
        _plot_person_panel(
            axes_flat[si],
            f"Subj {s} (V={counts[s]}, {100.0 * counts[s] / 97:.1f}%)",
            models,
            np.asarray(a14["person_score"][si]),
            np.asarray(a14["group_score"][si]),
            float(a14["per_subject_tau"][si]),
            float(t7["per_subject_tau"][si]),
            xmin,
            xmax,
        )
        if si >= 2:
            axes_flat[si].set_xlabel("Median electrode Pearson r (10-fold sentence CV)", fontsize=8.0)

    # Panel 6: Subject-1 dominance audit (electrode share + pooled vs equal-person vs no-S1 for top trained models)
    ax = axes_flat[5]
    dom = data["subject1_dominance_by_model"]
    trained_m = data["per_subject_alpha_audit"]["trained_models"]
    ym = np.arange(len(trained_m))
    p_vals = [dom[m]["pooled_raw"] for m in trained_m]
    eq_vals = [dom[m]["equal_person_mean"] for m in trained_m]
    nos1_vals = [dom[m]["pooled_without_subject1_refit"] for m in trained_m]
    ax.axvline(0.0, color="#9ca3af", lw=0.8, ls=":")
    ax.scatter(p_vals, ym + 0.16, color="#dc2626", s=34, label="Pooled (S1=48.5%)", zorder=4)
    ax.scatter(eq_vals, ym, color="#1d4ed8", s=34, label="Equal-person mean (20% ea)", zorder=4)
    ax.scatter(nos1_vals, ym - 0.16, color="#0f766e", marker="^", s=36, label="Excl. Subj 1 ({2,3,4,5})", zorder=4)
    for i in range(len(trained_m)):
        ax.plot([min(p_vals[i], eq_vals[i], nos1_vals[i]), max(p_vals[i], eq_vals[i], nos1_vals[i])], [i, i], color="#cbd5e1", lw=1.0, zorder=2)
    ax.set_yticks(ym)
    ax.set_yticklabels([SHORT.get(m, m) for m in trained_m], fontsize=7.6)
    ax.set_xlabel("Raw Pearson r at best pooled layer", fontsize=8.0)
    ax.set_title("Subject-1 (47/97 = 48.5%) aggregation shift", fontsize=8.8, fontweight="bold")
    ax.legend(fontsize=6.9, loc="best", frameon=True, facecolor="white")
    ax.grid(axis="x", color="#e5e7eb", lw=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Subject (7 trained LMs)", markerfacecolor="#1d4ed8", markersize=7),
        Line2D([0], [0], marker="s", color="w", label="Subject (7 controls)", markerfacecolor="#d97706", markersize=7),
        Line2D([0], [0], marker="o", color="w", label="Other-4 LOO group mean (same layer)", markerfacecolor="white", markeredgecolor="#4b5563", markersize=6.5),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=3, frameon=False, fontsize=8.2)
    med14 = float(data["per_subject_alpha_audit"]["all_models_tau_null"]["observed_median_tau"])
    med7 = float(data["per_subject_alpha_audit"]["trained_only_tau_null"]["observed_median_tau"])
    no1_7 = float(data["subject1_excluded_audit"]["trained_only_tau_null"]["observed_median_tau"])
    fig.suptitle(
        f"Fedorenko2016.language (n=5 ECoG, 52 sentences): Per-Person vs Other-4 LOO  |  med tau14={med14:+.2f}, tau7={med7:+.2f} (no-S1={no1_7:+.2f})",
        fontsize=11.3,
        fontweight="bold",
        y=0.98,
    )
    oh = data["word_position_onehot_diagnostic"]
    fig.text(
        0.5,
        0.012,
        f"Raw Pearson r (no local ceiling file); 10-fold sentence GroupKFold (seed=1234), max 18 tokens (0 truncated). One-hot word_num diag: pooled={oh['pooled_raw']:+.3f}, eq_mean={oh['equal_person_mean_own_alpha']:+.3f}.",
        ha="center",
        fontsize=7.5,
        color="#4b5563",
    )
    plt.tight_layout(rect=[0.01, 0.03, 0.99, 0.92])
    out = PHASE5_DIR / "fedorenko2016_per_person_ranking.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_cross_benchmark() -> Path:
    b2014 = json.loads((RESULTS_DIR / "blank2014_results.json").read_text(encoding="utf-8"))
    f2016 = json.loads((RESULTS_DIR / "fedorenko2016_results.json").read_text(encoding="utf-8"))
    rr = json.loads((AUDIT_RESULTS_DIR / "reliability_regret.json").read_text(encoding="utf-8"))
    u243 = json.loads((AUDIT_RESULTS_DIR / "upstream_per_subject_243.json").read_text(encoding="utf-8"))
    u384 = json.loads((AUDIT_RESULTS_DIR / "upstream_per_subject_384.json").read_text(encoding="utf-8"))

    # Helper to pull Pereira trained-7 LOO median tau from upstream json if available, else uncertainty json
    def _p_loo_med(u_js: dict, fallback_name: str) -> float:
        for k in ("per_subject_alpha", "loo_rankings"):
            if k in u_js and isinstance(u_js[k], dict):
                tr = u_js[k].get("trained_only_7") or u_js[k].get("trained_only")
                if isinstance(tr, dict) and "median_tau" in tr:
                    return float(tr["median_tau"])
        fb = json.loads((AUDIT_RESULTS_DIR / fallback_name).read_text(encoding="utf-8"))
        return float(np.median(fb["panel_comparison"]["trained_only_7"]["tau"]))

    benches = [
        "Pereira2018\n243 (Dec 16*)",
        "Pereira2018\n384 (Dec 16*)",
        "Blank2014\nfROI (n=5)",
        "Fedorenko2016\nECoG (n=5)",
    ]
    loo_tr7 = [
        _p_loo_med(u243, "uncertainty_sensitivity_243.json"),
        _p_loo_med(u384, "uncertainty_sensitivity_384.json"),
        float(b2014["per_subject_alpha_audit"]["trained_only_tau_null"]["observed_median_tau"]),
        float(f2016["per_subject_alpha_audit"]["trained_only_tau_null"]["observed_median_tau"]),
    ]
    sh_within = [
        float(rr["243sentences"]["independent_split_half_12vs12"]["trained_only"]["independent_half_loo_layers"]["overall_median_of_subject_within_tau"]),
        float(rr["384sentences"]["independent_split_half_12vs12"]["trained_only"]["independent_half_loo_layers"]["overall_median_of_subject_within_tau"]),
        float(b2014["split_half_4v4_independent"]["trained_only"]["independent_half_loo_layers"]["overall_median_of_subject_within_tau"]),
        float(f2016["random_26v26_split_half"]["trained_only"]["independent_half_loo_layers"]["overall_median_of_subject_within_tau"]),
    ]
    sh_between = [
        float(rr["243sentences"]["independent_split_half_12vs12"]["trained_only"]["independent_half_loo_layers"]["overall_median_of_subject_between_tau"]),
        float(rr["384sentences"]["independent_split_half_12vs12"]["trained_only"]["independent_half_loo_layers"]["overall_median_of_subject_between_tau"]),
        float(b2014["split_half_4v4_independent"]["trained_only"]["independent_half_loo_layers"]["overall_median_of_subject_between_tau"]),
        float(f2016["random_26v26_split_half"]["trained_only"]["independent_half_loo_layers"]["overall_median_of_subject_between_tau"]),
    ]

    reg_model = [
        float(rr["243sentences"]["nested_5fold_oos_regret"]["trained_only"]["group_mean_regret_model_only"]),
        float(rr["384sentences"]["nested_5fold_oos_regret"]["trained_only"]["group_mean_regret_model_only"]),
        float(b2014["per_subject_alpha_audit"]["nested_oos_regret"]["trained_only"]["group_mean_regret_model_only"]),
        float(f2016["per_subject_alpha_audit"]["nested_oos_regret"]["trained_only"]["group_mean_regret_model_only"]),
    ]
    reg_naive = [
        float(rr["243sentences"]["nested_5fold_oos_regret"]["trained_only"]["group_mean_naive_model"]),
        float(rr["384sentences"]["nested_5fold_oos_regret"]["trained_only"]["group_mean_naive_model"]),
        float(b2014["per_subject_alpha_audit"]["nested_oos_regret"]["trained_only"]["group_mean_naive_model"]),
        float(f2016["per_subject_alpha_audit"]["nested_oos_regret"]["trained_only"]["group_mean_naive_model"]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.2), dpi=220)
    x = np.arange(len(benches))
    w = 0.25

    # Panel A: LOO tau vs split-half within & between (trained-only 7 LMs)
    ax = axes[0]
    ax.bar(x - w, loo_tr7, width=w, color="#1d4ed8", label="LOO vs others (full)", zorder=3)
    ax.bar(x, sh_within, width=w, color="#7c3aed", label="Split-half within", zorder=3)
    ax.bar(x + w, sh_between, width=w, color="#6b7280", label="Split-half between", zorder=3)
    ax.axhline(0.0, color="#374151", lw=0.8)
    for idx in range(len(benches)):
        for off, val in ((-w, loo_tr7[idx]), (0.0, sh_within[idx]), (w, sh_between[idx])):
            dy = 0.014 if val >= 0 else -0.03
            ax.text(idx + off, val + dy, f"{val:+.2f}", ha="center", va="bottom" if val >= 0 else "top", fontsize=6.0, rotation=90)
    ax.set_ylim(-0.04, 0.78)
    ax.set_xticks(x)
    ax.set_xticklabels(benches, fontsize=7.6)
    ax.set_ylabel("Median Kendall tau-b (trained 7 LMs)", fontsize=8.4)
    ax.set_title("A. Group vs Within-Person Reliability", fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=7.2, loc="upper left", frameon=True, facecolor="white")
    ax.grid(axis="y", color="#e5e7eb", lw=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Nested OOS regret vs naive in-sample regret (trained-only 7 LMs)
    ax = axes[1]
    w2 = 0.34
    ax.bar(x - w2 / 2, reg_model, width=w2, color="#0f766e", label="Nested OOS R_OOS (model-only)", zorder=3)
    ax.bar(x + w2 / 2, reg_naive, width=w2, color="#f59e0b", label="Naive in-sample regret", zorder=3)
    ax.axhline(0.0, color="#374151", lw=0.8)
    for idx in range(len(benches)):
        ax.text(idx - w2 / 2, reg_model[idx] + (0.0005 if reg_model[idx] >= 0 else -0.0012), f"{reg_model[idx]:+.4f}", ha="center", va="bottom" if reg_model[idx] >= 0 else "top", fontsize=6.0, rotation=90)
        ax.text(idx + w2 / 2, reg_naive[idx] + 0.0005, f"{reg_naive[idx]:+.4f}", ha="center", va="bottom", fontsize=6.0, rotation=90)
    ymax_b = max(max(reg_naive), max(reg_model)) * 1.45 + 0.004
    ymin_b = min(min(reg_model) * 1.55 - 0.008, -0.015)
    ax.set_ylim(ymin_b, ymax_b)
    ax.set_xticks(x)
    ax.set_xticklabels(benches, fontsize=7.6)
    ax.set_ylabel("Mean Pearson r delta (own minus group winner)", fontsize=8.4)
    ax.set_title("B. Nested OOS vs Naive Regret", fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=7.2, loc="upper left", frameon=True, facecolor="white")
    ax.grid(axis="y", color="#e5e7eb", lw=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: Phase 5 null control bias check (|mean null| vs gate threshold)
    ax = axes[2]
    null_entries = [
        ("B14\ncirc-shift*", b2014["null_controls"]["circular_shift_within_story"]),
        ("B14\nuniform", b2014["null_controls"]["uniform_row_perm"]),
        ("B14\nblk-135", b2014["null_controls"]["block_perm_fixed_prefix_135"]),
        ("B14\nblk-shuf", b2014["null_controls"]["block_perm_shuffled_within_135"]),
        ("F16\nuniform", f2016["null_controls"]["uniform_row_perm"]),
        ("F16\nsent-blk", f2016["null_controls"]["sentence_block_perm"]),
        ("F16\nsent-shuf", f2016["null_controls"]["sentence_block_shuffled_within"]),
    ]
    xn = np.arange(len(null_entries))
    means = [e[1]["overall_mean"] for e in null_entries]
    gates = [e[1]["gate_threshold"] for e in null_entries]
    p_cols = ["#0f766e" if e[1]["passes_bias_gate"] else "#dc2626" for e in null_entries]
    ax.bar(xn, means, color=p_cols, width=0.58, edgecolor="#1f2937", linewidth=0.5, zorder=3)
    ax.plot(xn, gates, "k--", lw=0.9, label="+/- bias gate")
    ax.plot(xn, [-g for g in gates], "k--", lw=0.9)
    ax.axhline(0.0, color="#6b7280", lw=0.8)
    ax.set_xticks(xn)
    ax.set_xticklabels([e[0] for e in null_entries], fontsize=6.5)
    ax.set_ylabel("Overall mean null Pearson r", fontsize=8.4)
    ax.set_title("C. Phase 5 Null Bias Audit (Green=Pass, Red=Fail)", fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=7.2, loc="upper left", frameon=True, facecolor="white")
    ax.set_ylim(-0.012, 0.125)
    ax.text(2, means[2] + 0.003, f"{means[2]:+.3f}", ha="center", va="bottom", fontsize=6.4, color="#991b1b", fontweight="bold")
    ax.text(5, means[5] + 0.003, f"{means[5]:+.3f}", ha="center", va="bottom", fontsize=6.4, color="#991b1b", fontweight="bold")
    ax.grid(axis="y", color="#e5e7eb", lw=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle("Cross-Benchmark Summary: Completed Pereira2018 (Dec 16) vs Phase 5 Blank2014 & Fedorenko2016", fontsize=11.8, fontweight="bold", y=0.98)
    fig.text(
        0.5,
        0.015,
        "*Pereira2018 bars show previously completed isolated-sentence results from pereira/audit_v2/results/ (Dec 16); Phase 5 uses cumulative context and upstream RidgeCV. Zero participant overlap across cohorts.",
        ha="center",
        fontsize=7.4,
        color="#4b5563",
    )
    plt.tight_layout(rect=[0.01, 0.04, 0.99, 0.93])
    out = PHASE5_DIR / "cross_benchmark_summary.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def main():
    p1 = plot_blank2014()
    print(f"Wrote {p1}")
    p2 = plot_fedorenko2016()
    print(f"Wrote {p2}")
    p3 = plot_cross_benchmark()
    print(f"Wrote {p3}")


if __name__ == "__main__":
    main()
