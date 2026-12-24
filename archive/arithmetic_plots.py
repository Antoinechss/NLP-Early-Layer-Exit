"""Analysis plots for the arithmetic family (logit-lens results)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------- paths & columns (adjust if needed) ----------------
ROOT = Path("/Users/antoinechosson/NLP-early-exit/NLP-Early-Layer-Exit")
RESULTS = ROOT / "data/results/arithmetic_results.csv"
PROBLEMS = ROOT / "data/problem_sets/arithmetic_problems.csv"     # columns: id, level, instructions, answer
LEVEL_COL = "level"
OUT = ROOT / "plots/1_arithmetic"
OUT.mkdir(parents=True, exist_ok=True)

K_MAX = 5            # same 1-5 scale as the other families
MIN_N = 20           # exit-depth points based on fewer solved problems are drawn hollow

# ---------------- data ----------------
analysis = pd.read_csv(RESULTS)
problems = pd.read_csv(PROBLEMS)
full = analysis.merge(problems[["id", LEVEL_COL]], left_on="pb_id", right_on="id")
full["rel_depth"] = full["layer"] / full.groupby("model")["layer"].transform("max")
full = full[full[LEVEL_COL] <= K_MAX]

MODELS = list(full["model"].unique())
SHORT = {m: m.split("/")[-1] for m in MODELS}
LEVELS = sorted(full[LEVEL_COL].unique())

# ---------------- style ----------------
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
MODEL_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]                 # categorical, fixed order
LEVEL_COLORS = ["#84b9f3", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"]      # sequential blue, light -> dark

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "legend.frameon": False, "lines.linewidth": 2,
})


# ============ Plot 1: accuracy vs relative depth, one curve per k ============
acc = full.groupby(["model", LEVEL_COL, "rel_depth"])["correct"].mean().mul(100).reset_index()

fig, axes = plt.subplots(1, len(MODELS), figsize=(12, 3), sharey=True, squeeze=False)
for ax, m in zip(axes[0], MODELS):
    for lvl, color in zip(LEVELS, LEVEL_COLORS):
        d = acc[(acc["model"] == m) & (acc[LEVEL_COL] == lvl)]
        ax.plot(d["rel_depth"], d["correct"], color=color, label=f"k={lvl}")
    ax.set_title(SHORT[m], color=INK, fontsize=9)
    ax.set_xlabel("Relative depth (layer / L)")
axes[0][0].set_ylabel("Accuracy (%)")
axes[0][-1].legend(title="Steps", loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "arith_plot1_accuracy_vs_depth.png", dpi=200)


# ============ Plot 2: exit depth vs k (problems solved at the last layer) ============
def exit_depth(g):
    """First relative depth from which the answer stays correct until the end; NaN if wrong at the end."""
    g = g.sort_values("layer")
    ok = g["correct"].to_numpy()
    if not ok[-1]:
        return np.nan
    wrong = np.where(~ok)[0]
    first = 0 if len(wrong) == 0 else wrong[-1] + 1
    return g["rel_depth"].iloc[first]

exits = (full.groupby(["model", "pb_id", LEVEL_COL])
         .apply(exit_depth, include_groups=False).rename("exit").reset_index().dropna())
summary = exits.groupby(["model", LEVEL_COL])["exit"].agg(["mean", "sem", "count"]).reset_index()

fig, ax = plt.subplots(figsize=(5, 3.6))
offsets = np.linspace(-0.09, 0.09, len(MODELS))
for off, m, color in zip(offsets, MODELS, MODEL_COLORS):
    d = summary[summary["model"] == m]
    x = d[LEVEL_COL] + off
    solid = d["count"] >= MIN_N
    ax.plot(x, d["mean"], color=color, label=SHORT[m])                         # line through all points
    ax.errorbar(x[solid], d["mean"][solid], yerr=1.96 * d["sem"][solid],        # error bars only where n >= MIN_N
                color=color, fmt="o", markersize=6, capsize=3, zorder=3)
    ax.scatter(x[~solid], d["mean"][~solid], facecolor="white", edgecolor=color,
               linewidth=1.5, s=36, zorder=3)                                   # low-n points: hollow, no error bar
ax.scatter([], [], facecolor="white", edgecolor=INK2, linewidth=1.5, s=36,
           label=f"fewer than {MIN_N} solved problems")
ax.set_xticks(LEVELS)
ax.set_ylim(top=1.02)
ax.set_xlabel("Number of steps k")
ax.set_ylabel("Exit depth (layer / L)")
ax.legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))
fig.tight_layout()
fig.savefig(OUT / "arith_plot2_exit_vs_k.png", dpi=200, bbox_inches="tight")
print("Problems per point (solved at last layer):")
print(summary.pivot(index="model", columns=LEVEL_COL, values="count").to_string())


# ============ Plot 3: confidence-threshold early exit trade-off ============
THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
XMIN = 85                                                                    # zoom: x-axis starts here (%)

cand = full[full["layer"] > 0].copy()                                       # layer 0 = embeddings, not an exit point
cand["is_number"] = cand["top1"].astype(str).str.strip().str.isdigit()      # only exit on a numeric prediction
last = full.loc[full.groupby(["model", "pb_id"])["layer"].idxmax()].set_index(["model", "pb_id"])

def tradeoff(tau):
    hit = cand[(cand["top1_prob"] >= tau) & cand["is_number"]]
    first = hit.loc[hit.groupby(["model", "pb_id"])["layer"].idxmin()].set_index(["model", "pb_id"])
    chosen = last.copy()
    chosen.loc[first.index, ["correct", "rel_depth"]] = first[["correct", "rel_depth"]]   # no exit -> full depth
    out = chosen.groupby("model").agg(acc=("correct", "mean"), depth=("rel_depth", "mean"))
    out["tau"] = tau
    return out.reset_index()

curve = pd.concat([tradeoff(t) for t in THRESHOLDS])
full_depth = last.groupby("model")["correct"].mean()

fig, ax = plt.subplots(figsize=(5, 3.2))
for m, color in zip(MODELS, MODEL_COLORS):
    d = curve[curve["model"] == m].sort_values("depth")
    ax.plot(d["depth"] * 100, d["acc"] * 100, color=color, marker="o", markersize=5, label=SHORT[m])
    ax.scatter([100], [full_depth[m] * 100], color=color, marker="*", s=90, zorder=3,
               edgecolor="white", linewidth=1)
ax.set_xlim(XMIN, 100.8)
notes = []
for m in MODELS:
    off = curve[(curve["model"] == m) & (curve["depth"] * 100 < XMIN)]
    if len(off):
        low = off.sort_values("depth").iloc[0]
        notes.append(f"{SHORT[m]}: {len(off)} threshold(s) off-axis, lowest at "
                     f"{low['depth']*100:.0f}% depth / {low['acc']*100:.0f}% acc")
if notes:
    ax.text(0, -0.32, "\n".join(["← " + n for n in notes]), transform=ax.transAxes,
            fontsize=7, color=INK2, va="top")
ax.set_xlabel("Average depth used (% of layers)")
ax.set_ylabel("Accuracy (%)")
ax.set_title("Each dot = one threshold; star = full depth (chance ≈ 0%)", color=INK2, fontsize=8)
ax.legend(fontsize=8, loc="best")
fig.tight_layout()
fig.savefig(OUT / "arith_plot3_tradeoff.png", dpi=200, bbox_inches="tight")

print(f"Plots saved in {OUT}/")