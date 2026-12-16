"""Generate verified Phase 3 figures directly from saved Phase 2 / Audit v2 JSONs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent / "results"

TRAINED_SET = {
    "gpt2",
    "gpt2-medium",
    "gpt2-large",
    "distilgpt2",
    "roberta-base",
    "roberta-large",
    "bert-base-uncased",
}

SHORT_NAME = {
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
}


def plot_ranking_figure(exp_short: str, ncols: int, nrows: int, figsize: tuple[float, float], out_name: str) -> Path:
    data = json.loads((RESULTS_DIR / f"uncertainty_sensitivity_{exp_short}.json").read_text(encoding="utf-8"))
    upstream_path = RESULTS_DIR / f"upstream_per_subject_{exp_short}.json"
    upstream = json.loads(upstream_path.read_text(encoding="utf-8")) if upstream_path.exists() else None

    subjects = data["subjects"]
    models = data["models"]
    all10 = data["panel_comparison"]["all_10_models"]
    tr7 = data["panel_comparison"]["trained_only_7"]
    per_sm = data["real_uncertainty"]["per_subject_model"]

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, dpi=300, sharex=True)
    axes_flat = np.asarray(axes).ravel()

    # Determine unified x-limits from all scores + CIs
    all_x = []
    for si, s in enumerate(subjects):
        all_x.extend(all10["group_score"][si])
        for m in models:
            ci = per_sm[s][m]["story_boot_ci95"]
            all_x.extend([ci[0], ci[1], per_sm[s][m]["score"]])
    xmin = min(-0.04, float(min(all_x)) - 0.02)
    xmax = float(max(all_x)) + 0.045

    for si, s in enumerate(subjects):
        ax = axes_flat[si]
        ps = np.asarray(all10["person_score"][si], dtype=np.float64)
        gs = np.asarray(all10["group_score"][si], dtype=np.float64)
        pr = np.asarray(all10["person_rank"][si], dtype=np.float64)
        tau10 = float(all10["tau"][si])
        tau7 = float(tr7["tau"][si])

        # Sort bottom-to-top by group reference score ascending (so group rank #1 is at top)
        order = np.argsort(gs, kind="mergesort")
        y_pos = np.arange(len(models))

        ax.axvline(0.0, color="#9ca3af", lw=0.8, ls=":", zorder=1)
        ax.grid(axis="x", color="#e5e7eb", lw=0.6, zorder=0)

        # Plot subtle connecting segments between group and person score per model
        for idx_y, mi in enumerate(order):
            ax.plot([gs[mi], ps[mi]], [idx_y, idx_y], color="#cbd5e1", lw=1.1, zorder=2)

        # Plot LOO reference group markers
        ax.scatter(
            gs[order],
            y_pos,
            marker="s",
            s=30,
            facecolors="#ffffff",
            edgecolors="#374151",
            linewidths=1.2,
            zorder=3,
        )

        # Plot person scores with 24-story OOF bootstrap 95% CIs
        for idx_y, mi in enumerate(order):
            m = models[mi]
            ci = per_sm[s][m]["story_boot_ci95"]
            lo_err = max(0.0, ps[mi] - ci[0])
            hi_err = max(0.0, ci[1] - ps[mi])
            is_tr = m in TRAINED_SET
            color = "#1d4ed8" if is_tr else "#d97706"
            marker = "o" if is_tr else "^"
            ax.errorbar(
                ps[mi],
                idx_y,
                xerr=[[lo_err], [hi_err]],
                fmt=marker,
                color=color,
                ecolor=color,
                elinewidth=1.0,
                capsize=2.0,
                markersize=5.0,
                zorder=4,
            )
            # Small rank number of person on right edge
            ax.text(
                xmax - 0.004,
                idx_y,
                f"#{int(round(pr[mi]))}",
                va="center",
                ha="right",
                fontsize=6.8,
                color="#4b5563",
            )

        ax.set_yticks(y_pos)
        ax.set_yticklabels([SHORT_NAME[models[mi]] for mi in order], fontsize=7.6)
        ax.set_ylim(-0.6, len(models) - 0.4)
        ax.set_xlim(xmin, xmax)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="x", labelsize=7.5)
        if si // ncols == nrows - 1:
            ax.set_xlabel("Outer 5-fold median voxel r", fontsize=8.5)
        ax.set_title(
            f"Subject {s} | tau_10 = {tau10:+.3f}, tau_7 = {tau7:+.3f}",
            fontsize=9.2,
            fontweight="bold",
            pad=5,
        )

    for k in range(len(subjects), len(axes_flat)):
        axes_flat[k].axis("off")

    exp_label = "Pereira2018 243-sentence benchmark" if exp_short == "243" else "Pereira2018 384-sentence benchmark (secondary)"
    n_subj = len(subjects)
    overlap_note = (
        f"n = {n_subj} (held-out subject vs {n_subj - 1} others; independent benchmark)"
        if exp_short == "243"
        else f"n = {n_subj} (held-out subject vs {n_subj - 1} others; 5/6 subjects from 243 overlap: 018, 288, 289, 296, 426)"
    )
    med10 = float(all10["median_tau"])
    p95_10 = float(all10["null_median_tau_p95"])
    pval10 = float(all10["null_p_value"])
    med7 = float(tr7["median_tau"])
    p95_7 = float(tr7["null_median_tau_p95"])
    pval7 = float(tr7["null_p_value"])

    upstream_line = ""
    if upstream is not None:
        up10 = float(upstream["per_subject_alpha_loo_all10"]["median_tau"])
        up7 = float(upstream["per_subject_alpha_loo_trained7"]["median_tau"])
        upstream_line = f" | Upstream passage-context RidgeGCV check: tau_10 = {up10:+.3f}, tau_7 = {up7:+.3f}"

    fig.suptitle(
        f"{exp_label}: Per-person vs leave-one-out group model rankings",
        fontsize=12.5,
        fontweight="bold",
        y=0.975,
    )
    fig.text(
        0.5,
        0.942,
        f"{overlap_note}\n"
        f"All 10 models median tau-b = {med10:.3f} (null p95 = {p95_10:.3f}, p = {pval10:.4f}) | "
        f"7 trained LMs median tau-b = {med7:.3f} (null p95 = {p95_7:.3f}, p = {pval7:.4f}){upstream_line}",
        ha="center",
        va="top",
        fontsize=8.6,
        color="#1f2937",
    )

    legend_handles = [
        Line2D([0], [0], marker="o", color="#1d4ed8", linestyle="-", markersize=5.5, lw=1.0,
               label="Held-out person (7 trained LMs, 95% story-OOF bootstrap CI)"),
        Line2D([0], [0], marker="^", color="#d97706", linestyle="-", markersize=5.5, lw=1.0,
               label="Held-out person (3 controls, 95% story-OOF bootstrap CI)"),
        Line2D([0], [0], marker="s", color="#374151", markerfacecolor="#ffffff", linestyle="None",
               markersize=5.5, label=f"Other {n_subj - 1} people mean (LOO reference, sorted top=#1 to bottom=#10)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.038),
        ncol=2,
        frameon=False,
        fontsize=8.1,
    )
    fig.text(
        0.5,
        0.012,
        "Rows sorted per panel by the other participants' LOO score; #k on right = held-out person's rank (1 = highest). "
        "Layer selected from other participants only (zero own-layer leakage). 24-story bootstrap CIs have ~85% empirical null coverage (CV fold overlap).",
        ha="center",
        va="bottom",
        fontsize=7.4,
        color="#4b5563",
    )

    plt.tight_layout(rect=[0.01, 0.075, 0.99, 0.895])
    out_path = RESULTS_DIR / out_name
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_c2_diagnostics() -> Path:
    p2_243 = json.loads((RESULTS_DIR / "phase2_diagnostics_243.json").read_text(encoding="utf-8"))
    p2_384_path = RESULTS_DIR / "phase2_diagnostics_384.json"
    p2_384 = json.loads(p2_384_path.read_text(encoding="utf-8")) if p2_384_path.exists() else None
    pos_path = RESULTS_DIR / "position_diagnostic.json"
    pos = json.loads(pos_path.read_text(encoding="utf-8")) if pos_path.exists() else None

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8), dpi=300)

    # Panel A & B: Null spread (empirical SD & family-wise max |r| across cells)
    for col_idx, (exp_name, p2) in enumerate([("243sentences", p2_243), ("384sentences", p2_384)]):
        ax = axes[0, col_idx]
        if p2 is None:
            ax.text(0.5, 0.5, f"{exp_name} pending", ha="center", va="center")
            continue
        conds = p2["conditions"]
        names = ["indep_voxel_perm", "uniform_row_perm", "block_perm", "within_story_perm"]
        indep_lbl = "Indep voxel\n(row, B=20)" if exp_name == "243sentences" else "Indep voxel\n(block, B=20)"
        labels = [indep_lbl, "Uniform row\n(C2, B=100)", "Story block\n(B=100)", "Within-story\n(B=20)"]
        x = np.arange(len(names))
        emp_sds = [conds[n]["empirical_sd_all_cells"] for n in names]
        fw_meds = [conds[n]["family_wise_max_abs"]["median"] for n in names]
        fw_p95s = [conds[n]["family_wise_max_abs"]["p95"] for n in names]
        fw_mins = [conds[n]["family_wise_max_abs"]["min"] for n in names]

        ax.bar(x - 0.16, emp_sds, width=0.30, color="#64748b", label="Empirical cell SD")
        ax.bar(x + 0.16, fw_meds, width=0.30, color="#2563eb", label="Family-wise max |r| (median)")
        ax.errorbar(
            x + 0.16,
            fw_meds,
            yerr=[np.array(fw_meds) - np.array(fw_mins), np.array(fw_p95s) - np.array(fw_meds)],
            fmt="none",
            ecolor="#1e3a8a",
            elinewidth=1.1,
            capsize=3,
        )
        ax.axhline(0.05, color="#dc2626", ls="--", lw=1.1, label="Dec 11 C2 rule (+/-0.05)")
        c2_max = max(v["max_abs_r"] for k, v in p2["c2_reproduction"].items() if isinstance(v, dict) and "max_abs_r" in v)
        ax.axhline(c2_max, color="#d97706", ls=":", lw=1.2, label=f"Dec 11 max |r| ({c2_max:.3f})")

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.0)
        ax.set_ylabel("Pearson r scale", fontsize=8.5)
        ax.set_ylim(0, max(0.20, max(fw_p95s) + 0.03))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#e5e7eb", lw=0.6)
        n_s = p2["n_subjects"]
        ax.set_title(
            f"{exp_name} (n={n_s}): Correlated voxels inflate max |r| > 0.05",
            fontsize=9.1,
            fontweight="bold",
        )
        ax.legend(fontsize=7.1, loc="upper left", frameon=True, facecolor="white", framealpha=0.92)

    # Panel C & D: Bias test (global & model-cell means across permutation schemes)
    for col_idx, exp_name in enumerate(["243sentences", "384sentences"]):
        ax = axes[1, col_idx]
        if pos is None or exp_name not in pos:
            ax.text(0.5, 0.5, f"{exp_name} position diagnostic pending", ha="center", va="center")
            continue
        pcomp = pos[exp_name]["permutation_comparison"]
        rules = [
            "uniform_row_perm",
            "block_perm",
            "block_perm_reversed_within",
            "block_perm_shuffled_within",
        ]
        r_labels = [
            "Uniform row\n(pos broken)",
            "Story block\n(pos kept)",
            "Story block +\nrev within",
            "Story block +\nshuf within",
        ]
        xr_pos = np.arange(len(rules))
        targets = [
            ("global", "10-cell global mean", "#374151", -0.22),
            ("word-count_L0", "word-count L0", "#d97706", 0.0),
            ("gpt2_L11", "gpt2 L11", "#1d4ed8", 0.22),
        ]
        ax.axhline(0.0, color="#6b7280", lw=0.9)
        ax.axhline(0.005, color="#dc2626", ls="--", lw=1.0, label="Positive bias gate (+0.005)")
        for key, lbl, col, offset in targets:
            means = []
            errs = []
            for r in rules:
                src = pcomp[r] if key == "global" else pcomp[r]["per_cell"][key]
                means.append(src["mean"] if key != "global" else src["global_mean"])
                errs.append(2.0 * src["mc_se"])
            ax.errorbar(
                xr_pos + offset,
                means,
                yerr=errs,
                fmt="o",
                color=col,
                ecolor=col,
                capsize=2.5,
                markersize=5.0,
                label=lbl if col_idx == 0 else None,
            )
        ax.set_xticks(xr_pos)
        ax.set_xticklabels(r_labels, fontsize=8.0)
        ax.set_ylabel("Mean null Pearson r (+/- 2 MC SE)", fontsize=8.5)
        if col_idx == 0:
            ax.set_ylim(-0.0085, 0.0195)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#e5e7eb", lw=0.6)
        ax.set_title(
            f"{exp_name}: Shuffling within-story order removes block bias",
            fontsize=9.1,
            fontweight="bold",
        )
        if col_idx == 0:
            ax.legend(fontsize=7.1, loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(
        "C2 Shuffled-Brain Control Audit: Correlated Voxels and Within-Story Position Structure",
        fontsize=12.0,
        fontweight="bold",
        y=0.975,
    )
    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.94])
    out_path = RESULTS_DIR / "c2_null_diagnostics.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main():
    p243 = plot_ranking_figure("243", ncols=3, nrows=2, figsize=(13.8, 8.8), out_name="243sentences_ranking_verified.png")
    print(f"Wrote {p243}")
    p384 = plot_ranking_figure("384", ncols=3, nrows=3, figsize=(14.2, 11.4), out_name="384sentences_ranking_verified.png")
    print(f"Wrote {p384}")
    pc2 = plot_c2_diagnostics()
    print(f"Wrote {pc2}")


if __name__ == "__main__":
    main()
