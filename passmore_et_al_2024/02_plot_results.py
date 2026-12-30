"""
02_plot_results.py - Plots the Topological Stability Index (TSI) audit results
for Passmore et al. (2024).
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

cat_df = pd.read_csv("results/categorical_tsi_audit.csv")
phylo_df = pd.read_csv("results/phylo_tsi_audit.csv")

plt.rcParams.update({
    "font.sans-serif": "DejaVu Sans",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
})

fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.5), dpi=300)
fig.patch.set_facecolor("white")

# ---------------------------------------------------------------------------
# Panel A: Categorical Language Family TSI Across Corpus & Matched Subsets
# ---------------------------------------------------------------------------
ax = axes[0, 0]
cat_core_labels = [
    "All GJB Societies (500 km)",
    "2+ Songs Sample (n=719, 500 km)",
    "10+ Songs Sample (n=222, 500 km)",
    "Matched Global 2+ Songs (n=117, 500 km)",
    "Matched Global 2+ Songs (n=117, 1000 km)",
    "Matched Direct Glottocode Only (500 km)",
    "Matched Proxy Glottocode Only (500 km)",
    "Matched 10+ Songs (n=44, 500 km)",
    "Matched SCCS Sample (n=21, 500 km)",
]
cat_short_names = [
    "Full GJB Corpus (n=949, 500 km)",
    "2+ Songs Corpus (n=718, 500 km)",
    "10+ Songs Corpus (n=222, 500 km)",
    "Matched Global 2+ (n=117, 500 km)",
    "Matched Global 2+ (n=117, 1000 km)",
    "Matched Direct Glottocodes (n=50)",
    "Matched Proxy Glottocodes (n=67)",
    "Matched 10+ Songs (n=40)",
    "Matched SCCS Sample (n=20)",
]

sub_a = cat_df.set_index("Dataset / Subset").loc[cat_core_labels].reset_index()
y_a = np.arange(len(sub_a))
colors_a = ["#d95f02" if s == "ALERT" else "#1b9e77" for s in sub_a["Status"]]

ax.barh(y_a, sub_a["TSI"], color=colors_a, alpha=0.88, height=0.58, label="TSI Score")
ax.scatter(sub_a["Gamma"], y_a, color="#111111", marker="|", s=240, linewidths=2.4, zorder=5, label="Danger Horizon (Γ)")

for i, row in sub_a.iterrows():
    x_txt = max(row["TSI"], row["Gamma"]) + 0.0008
    ax.text(
        x_txt, i, f"{row['TSI']:.4f} ({row['Status']})", va="center", fontsize=8.3,
        color="#b2182b" if row["Status"] == "ALERT" else "#1b7837", fontweight="bold"
    )

ax.set_yticks(y_a)
ax.set_yticklabels(cat_short_names, fontsize=8.8)
ax.invert_yaxis()
ax.set_xlim(0, 0.043)
ax.set_xlabel("Topological Stability Index (TSI)", fontsize=9.5)
ax.set_title("A. Categorical Language Family Subgraphs (Corpus vs. Matched)", fontsize=10.8, fontweight="bold", loc="left")
ax.legend(loc="lower right", frameon=True, fontsize=8.5)
ax.grid(axis="x", linestyle="--", alpha=0.35)

# ---------------------------------------------------------------------------
# Panel B: Categorical Language Family TSI Across Matched Regions (n = 117)
# ---------------------------------------------------------------------------
ax = axes[0, 1]
reg_cat = cat_df[cat_df["Dataset / Subset"].str.startswith("Matched Region:")].copy()
reg_cat["Reg_Name"] = (
    reg_cat["Dataset / Subset"]
    .str.replace("Matched Region: ", "", regex=False)
    .str.replace(" (500 km)", "", regex=False)
)
reg_cat = reg_cat.sort_values("TSI", ascending=True).reset_index(drop=True)

y_b = np.arange(len(reg_cat))
colors_b = ["#d95f02" if s == "ALERT" else "#377eb8" for s in reg_cat["Status"]]

ax.barh(y_b, reg_cat["TSI"], color=colors_b, alpha=0.88, height=0.6)
ax.scatter(reg_cat["Gamma"], y_b, color="#111111", marker="|", s=220, linewidths=2.2, zorder=5, label="Danger Horizon (Γ)")

for i, row in reg_cat.iterrows():
    x_txt = max(row["TSI"], row["Gamma"]) + 0.006
    ax.text(
        x_txt, i, f"{row['TSI']:.3f} ({row['TSI_to_Gamma']:.1f}× Γ)", va="center", fontsize=8.3,
        color="#222222", fontweight="bold" if row["Status"] == "ALERT" else "normal"
    )

ax.set_yticks(y_b)
ax.set_yticklabels([f"{r['Reg_Name']} (n={r['n']})" for _, r in reg_cat.iterrows()], fontsize=8.8)
ax.set_xlim(0, 0.38)
ax.set_xlabel("Topological Stability Index (TSI)", fontsize=9.5)
ax.set_title("B. Regional Categorical Stability Inside Matched Sample", fontsize=10.8, fontweight="bold", loc="left")
ax.legend(loc="lower right", frameon=True, fontsize=8.5)
ax.grid(axis="x", linestyle="--", alpha=0.35)

# ---------------------------------------------------------------------------
# Panel C: Global EDGE6635 Phylogeny TSI Across Global Subsets
# ---------------------------------------------------------------------------
ax = axes[1, 0]
phylo_core_labels = [
    "Phylo: All GJB Societies on Tree (500 km)",
    "Phylo: 2+ Songs on Tree (500 km)",
    "Phylo: Matched Global 2+ Songs (500 km)",
    "Phylo: Matched Global 2+ Songs (1000 km)",
    "Phylo: Matched Direct Glottocodes Only (500 km)",
    "Phylo: Matched 10+ Songs (500 km)",
    "Phylo: Matched SCCS Sample (500 km)",
]
phylo_short_names = [
    "Full GJB on Tree (n=616, 500 km)",
    "2+ Songs on Tree (n=478, 500 km)",
    "Matched Global 2+ (n=117, 500 km)",
    "Matched Global 2+ (n=117, 1000 km)",
    "Matched Direct Tips Only (n=50)",
    "Matched 10+ Songs (n=40)",
    "Matched SCCS Sample (n=20)",
]

sub_c = phylo_df.set_index("Dataset / Subset").loc[phylo_core_labels].reset_index()
y_c = np.arange(len(sub_c))
colors_c = ["#d95f02" if s == "ALERT" else "#1b9e77" for s in sub_c["Status"]]

ax.barh(y_c, sub_c["TSI"], color=colors_c, alpha=0.88, height=0.55, label="Phylo TSI Score")
ax.scatter(sub_c["Gamma"], y_c, color="#111111", marker="|", s=240, linewidths=2.4, zorder=5, label="Danger Horizon (Γ)")

for i, row in sub_c.iterrows():
    x_txt = max(row["TSI"], row["Gamma"]) + 0.0006
    ax.text(
        x_txt, i, f"TSI={row['TSI']:.4f} vs Γ={row['Gamma']:.4f} ({row['Status']})",
        va="center", fontsize=8.0, color="#b2182b", fontweight="bold"
    )

ax.set_yticks(y_c)
ax.set_yticklabels(phylo_short_names, fontsize=8.8)
ax.invert_yaxis()
ax.set_xlim(0, 0.032)
ax.set_xlabel("Topological Stability Index (TSI)", fontsize=9.5)
ax.set_title("C. EDGE6635 Global Language Phylogeny (All Global Subsets ALERT)", fontsize=10.8, fontweight="bold", loc="left")
ax.legend(loc="lower right", frameon=True, fontsize=8.5)
ax.grid(axis="x", linestyle="--", alpha=0.35)

# ---------------------------------------------------------------------------
# Panel D: EDGE6635 Phylogeny TSI Across Matched World Regions
# ---------------------------------------------------------------------------
ax = axes[1, 1]
reg_phylo = phylo_df[phylo_df["Dataset / Subset"].str.startswith("Phylo Matched Region:")].copy()
reg_phylo["Reg_Name"] = (
    reg_phylo["Dataset / Subset"]
    .str.replace("Phylo Matched Region: ", "", regex=False)
    .str.replace(" (500 km)", "", regex=False)
)
reg_phylo = reg_phylo.sort_values("TSI", ascending=True).reset_index(drop=True)

y_d = np.arange(len(reg_phylo))
colors_d = ["#d95f02" if s == "ALERT" else "#1b9e77" for s in reg_phylo["Status"]]

ax.barh(y_d, reg_phylo["TSI"], color=colors_d, alpha=0.88, height=0.6)
ax.scatter(reg_phylo["Gamma"], y_d, color="#111111", marker="|", s=220, linewidths=2.2, zorder=5, label="Danger Horizon (Γ)")

for i, row in reg_phylo.iterrows():
    x_txt = max(row["TSI"], row["Gamma"]) + 0.0008
    ax.text(
        x_txt, i, f"{row['TSI']:.4f} ({row['Status']})", va="center", fontsize=8.3,
        color="#b2182b" if row["Status"] == "ALERT" else "#1b7837", fontweight="bold"
    )

ax.set_yticks(y_d)
ax.set_yticklabels([f"{r['Reg_Name']} (n={r['n_soc']})" for _, r in reg_phylo.iterrows()], fontsize=8.8)
ax.set_xlim(0, 0.044)
ax.set_xlabel("Topological Stability Index (TSI)", fontsize=9.5)
ax.set_title("D. Regional Phylogeny (Asia/Oceania PASS vs. Africa/Europe ALERT)", fontsize=10.8, fontweight="bold", loc="left")
ax.legend(loc="lower right", frameon=True, fontsize=8.5)
ax.grid(axis="x", linestyle="--", alpha=0.35)

plt.suptitle(
    "Topological Stability Audit: Passmore et al. (2024) Global Musical, Linguistic & Genetic Diversity",
    fontsize=13, fontweight="bold", y=0.98
)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("figures/tsi_audit_summary.png", dpi=300)
print("Saved figures/tsi_audit_summary.png")
