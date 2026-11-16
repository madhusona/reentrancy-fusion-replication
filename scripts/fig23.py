"""Figures 2 and 3 for EMSE from cv_folds.csv: 174 mm wide, 8-pt lettering, vector output."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

CV, OUTDIR = sys.argv[1], sys.argv[2]
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "ps.fonttype": 42, "pdf.fonttype": 42})
W = 174 / 25.4
cv = pd.read_csv(CV)

LABELS = {
    "Flag_only": "Flag only",
    "GCN_CodeBERT": "GCN CodeBERT", "GCN_Base": "GCN Base", "GCN_Combined": "GCN Combined",
    "GCN_Combined_flag": "GCN Combined + flag", "GCN_Full": "GCN Full",
    "GCN_Full_noFlag": "GCN Full w/o flag", "GCN_Full_shuffledFlag": "GCN Full, permuted flag",
    "GAT_CodeBERT": "GAT CodeBERT", "GAT_Base": "GAT Base", "GAT_Combined": "GAT Combined",
    "GAT_Combined_flag": "GAT Combined + flag", "GAT_Full": "GAT Full", "GAT_Full_noFlag": "GAT Full w/o flag",
    "MLP_Full": "MLP Full", "MLP_Full_noFlag": "MLP Full w/o flag",
}
ORDER = [m for m in LABELS if m in set(cv["model"])]
COMPARISONS = [  # same order as Table 3 (groups separated by a rule)
    ("GCN_Combined", "GCN_Base"), ("GAT_Combined", "GAT_Base"),
    ("GCN_Full_noFlag", "GCN_Base"), ("GAT_Full_noFlag", "GAT_Base"), None,
    ("GCN_Base", "GCN_CodeBERT"), ("GAT_Base", "GAT_CodeBERT"), None,
    ("GCN_Full", "GCN_Combined"), ("GCN_Full", "GCN_Base"), ("GAT_Full", "GAT_Combined"), ("GAT_Full", "GAT_Base"),
    ("GCN_Full", "GCN_Combined_flag"), ("GAT_Full", "GAT_Combined_flag"), None,
    ("GCN_Full", "GCN_Full_noFlag"), ("GAT_Full", "GAT_Full_noFlag"), ("GCN_Full", "GCN_Full_shuffledFlag"),
    ("GCN_Full", "Flag_only"), ("GAT_Full", "Flag_only"), None,
    ("GCN_Full", "MLP_Full"), ("GAT_Full", "MLP_Full"),
    ("GCN_Full_noFlag", "MLP_Full_noFlag"), ("GAT_Full_noFlag", "MLP_Full_noFlag"),
]
RATIO = (1 / 5) / (1 - 1 / 5)
MARGIN = 0.02


def save(fig, name):
    for ext, kw in (("eps", {}), ("pdf", {}), ("png", {"dpi": 1200})):
        fig.savefig(f"{OUTDIR}/{name}.{ext}", **kw)


# ---- Figure 2
fig, ax = plt.subplots(figsize=(W, 3.4), layout="constrained")
data = [cv.loc[cv["model"] == m, "auroc"].values for m in ORDER]
ax.boxplot(data, widths=0.55, showmeans=True,
           boxprops=dict(lw=0.6), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6),
           medianprops=dict(color="black", lw=1.0),
           flierprops=dict(marker="o", markersize=2.5, markerfacecolor="none", markeredgewidth=0.5),
           meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="black", markersize=3.5,
                          markeredgewidth=0.6))
ax.set_xticks(range(1, len(ORDER) + 1))
ax.set_xticklabels([LABELS[m] for m in ORDER], rotation=35, ha="right")
ax.set_ylabel("Test AUROC per fold")
flag_mean = cv.loc[cv["model"] == "Flag_only", "auroc"].mean()
ax.axhline(flag_mean, color="grey", ls=":", lw=0.8, label=f"Flag-only mean ({flag_mean:.3f})")
ax.legend(loc="lower left", frameon=False)
ax.set_axisbelow(True)
ax.grid(axis="y", lw=0.4, color="#cccccc")
save(fig, "Fig2")

# ---- Figure 3
wide = cv.pivot_table(index=["repeat", "fold"], columns="model", values="auroc")
rows = []
for item in COMPARISONS:
    if item is None:
        rows.append(None)
        continue
    a, b = item
    pair = wide[[a, b]].dropna()
    d = (pair[a] - pair[b]).to_numpy()
    n = len(d)
    se = np.sqrt((1 / n + RATIO) * d.var(ddof=1))
    half = stats.t.ppf(0.975, df=n - 1) * se
    rows.append((f"{LABELS[a]} vs. {LABELS[b]}", d.mean(), d.mean() - half, d.mean() + half))

fig, ax = plt.subplots(figsize=(W, 6.0), layout="constrained")
ticks, names = [], []
for k, row in enumerate(reversed(rows)):
    if row is None:
        ax.axhline(k, color="#999999", lw=0.5)
        continue
    name, delta, lo, hi = row
    ax.plot([lo, hi], [k, k], color="black", lw=0.8)
    ax.plot(delta, k, "o", color="black", markersize=3.5)
    ticks.append(k)
    names.append(name)
ax.set_yticks(ticks)
ax.set_yticklabels(names)
ax.axvline(0, color="black", lw=0.6)
for x in (-MARGIN, MARGIN):
    ax.axvline(x, color="grey", ls="--", lw=0.6)
ax.set_xlabel("AUROC difference (A − B) with Nadeau–Bengio 95% confidence interval")
ax.grid(axis="x", lw=0.4, color="#cccccc")
ax.set_ylim(-0.6, len(rows) - 0.4)
ax.set_axisbelow(True)
save(fig, "Fig3")

# sanity: means used in the paper
print(cv.groupby("model")["auroc"].mean().round(3).to_dict())
print([(r[0], round(r[1], 3)) for r in rows if r])
