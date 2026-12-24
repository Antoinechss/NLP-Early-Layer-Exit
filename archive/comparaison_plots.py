"""Analysis plots for the comparison family (logit-lens results)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------- paths & columns (adjust if needed) ----------------
ROOT = Path("/Users/antoinechosson/NLP-early-exit/NLP-Early-Layer-Exit")
RESULTS = ROOT / "data/results/comparaison_results.csv"
PROBLEMS = ROOT / "data/problem_sets/comparaison_problems.csv"   # columns: id, level, question, answer, ...
LEVEL_COL = "level"                                               # name of the difficulty column in PROBLEMS
OUT = ROOT / "plots/3_comparaison"
OUT.mkdir(parents=True, exist_ok=True)

CHANCE = 50                                        # two numbers in the prompt -> 50% by guessing
DIST = {1: "50-89", 2: "20-49", 3: "10-19", 4: "2-9", 5: "1"}   # distance between the two numbers per level

def level_name(lvl):
    return f"L{lvl} (d={DIST.get(lvl, '?')})"

# ---------------- data ----------------
analysis = pd.read_csv(RESULTS)
problems = pd.read_csv(PROBLEMS)
problems["level"] = 6 - problems["level"]  
full = analysis.merge(problems[["id", LEVEL_COL]], left_on="pb_id", right_on="id")
full["rel_depth"] = full["layer"] / full.groupby("model")["layer"].transform("max")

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


def chance_line(ax):
    ax.axhline(CHANCE, color=INK2, linewidth=1, linestyle="--")
    ax.text(0.01, CHANCE + 1.5, "chance", color=INK2, fontsize=7, transform=ax.get_yaxis_transform())


# ============ Plot 1: accuracy vs relative depth, one curve per level ============
acc = full.groupby(["model", LEVEL_COL, "rel_depth"])["correct"].mean().mul(100).reset_index()

fig, axes = plt.subplots(1, len(MODELS), figsize=(12, 3), sharey=True, squeeze=False)
for ax, m in zip(axes[0], MODELS):
    for lvl, color in zip(LEVELS, LEVEL_COLORS):
        d = acc[(acc["model"] == m) & (acc[LEVEL_COL] == lvl)]
        ax.plot(d["rel_depth"], d["correct"], color=color, label=level_name(lvl))
    chance_line(ax)
    ax.set_title(SHORT[m], color=INK, fontsize=9)
    ax.set_xlabel("Relative depth (layer / L)")
axes[0][0].set_ylabel("Accuracy (%)")
axes[0][-1].legend(title="Level (distance)", loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "comp_plot1_accuracy_vs_depth.png", dpi=200)


# ============ Plot 2: exit depth vs level (problems solved at the last layer) ============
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

fig, ax = plt.subplots(figsize=(5, 3.2))
offsets = np.linspace(-0.09, 0.09, len(MODELS))
for off, m, color in zip(offsets, MODELS, MODEL_COLORS):
    d = summary[summary["model"] == m]
    ax.errorbar(d[LEVEL_COL] + off, d["mean"], yerr=1.96 * d["sem"], color=color, marker="o",
                markersize=6, capsize=3, label=SHORT[m])
ax.set_xticks(LEVELS, [level_name(l) for l in LEVELS], fontsize=7)
ax.set_xlabel("Level (distance between the two numbers)")
ax.set_ylabel("Exit depth (layer / L)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "comp_plot2_exit_vs_level.png", dpi=200)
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
chance_line(ax)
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
ax.set_title("Each dot = one threshold; star = full depth", color=INK2, fontsize=8)
ax.legend(fontsize=8, loc="best")
fig.tight_layout()
fig.savefig(OUT / "comp_plot3_tradeoff.png", dpi=200, bbox_inches="tight")


# ============ Plot 4: p(target) vs p(distractor) across depth (only if p_distractor was stored) ============
if "p_distractor" in full.columns:
    probs = (full.groupby(["model", LEVEL_COL, "rel_depth"])[["p_correct", "p_distractor"]]
             .mean().reset_index())
    fig, axes = plt.subplots(len(MODELS), len(LEVELS), figsize=(2.3 * len(LEVELS), 1.9 * len(MODELS)),
                             sharex=True, sharey=True, squeeze=False)
    for i, m in enumerate(MODELS):
        for j, lvl in enumerate(LEVELS):
            ax = axes[i][j]
            d = probs[(probs["model"] == m) & (probs[LEVEL_COL] == lvl)]
            ax.plot(d["rel_depth"], d["p_correct"], color="#257de0", label="larger (correct)")
            ax.plot(d["rel_depth"], d["p_distractor"], color="#f47230", label="smaller (distractor)")
            if i == 0:
                ax.set_title(level_name(lvl), color=INK, fontsize=9)
            if j == 0:
                ax.set_ylabel(SHORT[m], fontsize=7)
            if i == len(MODELS) - 1:
                ax.set_xlabel("Relative depth")
    axes[0][-1].legend(fontsize=7, loc="upper left")
    fig.suptitle("Mean probability of the larger vs smaller number", color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "comp_plot4_larger_vs_smaller.png", dpi=200)
else:
    print("No 'p_distractor' column: plot 4 skipped.")

print(f"Plots saved in {OUT}/")