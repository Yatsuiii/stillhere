"""The one figure promised to Martin Schrimpf: each person's model ranking next to the ranking from everyone else with that person
left out. Usage: python plot.py RESULT_JSON OUT_PNG"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

r = json.load(open(sys.argv[1]))
S, M = r["subjects"], r["models"]
pr, gr, tau = np.array(r["person_rank"]), np.array(r["group_rank"]), np.array(r["tau"])
trained = {"gpt2", "gpt2-medium", "gpt2-large", "distilgpt2", "roberta-base", "roberta-large", "bert-base-uncased"}
cols = {m: plt.cm.tab10(i) for i, m in enumerate(M)}
n = len(S); ncol = 4; nrow = int(np.ceil((n + 2) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(4.1 * ncol, 3.9 * nrow)); axes = axes.ravel()
for i, s in enumerate(S):
    ax = axes[i]
    for j, m in enumerate(M):
        ax.plot([0, 1], [gr[i, j], pr[i, j]], "-" if m in trained else "--", color=cols[m], lw=1.8, marker="o", ms=4)
    ax.set_xlim(-0.65, 1.65); ax.set_ylim(len(M) + 0.6, 0.4); ax.set_yticks(range(1, len(M) + 1))
    ax.set_xticks([0, 1]); ax.set_xticklabels(["everyone else\n(leave this person out)", f"person {s}"], fontsize=8)
    ax.set_title(f"person {s}   tau = {tau[i]:.2f}", fontsize=10); ax.grid(axis="y", alpha=0.2)
    if i % ncol == 0: ax.set_ylabel("rank (1 = best)")
ax = axes[n]
ax.axvspan(-1, r["null_median_tau_p95"], color="0.9", label="chance (95th pct of the median)")
ax.scatter(tau, np.arange(n), color="k", zorder=3); ax.axvline(r["median_tau"], color="C3", lw=1.5, label=f"median {r['median_tau']:.2f}")
ax.set_yticks(range(n)); ax.set_yticklabels(S, fontsize=8); ax.set_xlim(-1, 1); ax.set_xlabel("Kendall tau, person vs everyone else")
ax.legend(fontsize=7, loc="lower left"); ax.set_title("agreement per person", fontsize=10)
ax = axes[n + 1]; ax.axis("off")
handles = [plt.Line2D([0], [0], color=cols[m], lw=2, ls="-" if m in trained else "--", label=m) for m in M]
ax.legend(handles=handles, loc="center", fontsize=8, title="solid trained, dashed control", title_fontsize=8, frameon=False)
for k in range(n + 2, len(axes)): axes[k].axis("off")
fig.suptitle(f"Pereira 2018, {r['experiment']}: {n} people. Model ranking per person vs the ranking from the other {n-1}", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(sys.argv[2], dpi=170)
print("saved", sys.argv[2])
