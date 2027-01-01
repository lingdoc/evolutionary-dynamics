"""
02_plot_results.py - Plots the 4-panel Topological Stability Index (TSI) audit
summary comparing Glottolog v4.4 vs. v5.4 and EDGE6635 vs. Bouckaert (2026).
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

fig, axes = plt.subplots(2, 2, figsize=(15.8, 11.2), dpi=300)
fig.patch.set_facecolor("white")

# Panel A: Categorical Families (Glottolog v4.4 vs v5.4)
ax = axes[0, 0]
sub_a = cat_df[~cat_df["Dataset / Subset"].str.startswith("Macroarea")].reset_index(drop=True)
y_a = np.arange(len(sub_a))
colors_a = ["#d95f02" if s == "ALERT" else "#1b9e77" for s in sub_a["Status"]]
ax.barh(y_a, sub_a["TSI"], color=colors_a, alpha=0.88, height=0.55, label="TSI Score")
ax.scatter(sub_a["Gamma"], y_a, color="#111111", marker="|", s=240, linewidths=2.4, zorder=5, label="Danger Horizon (Γ)")
for i, r in sub_a.iterrows():
    ax.text(max(r["TSI"], r["Gamma"]) + 0.0006, i, f"{r['TSI']:.4f} ({r['TSI_to_Gamma']:.2f}× Γ)", va="center", fontsize=8.2,
            color="#b2182b" if r["Status"] == "ALERT" else "#1b7837", fontweight="bold")
ax.set_yticks(y_a)
ax.set_yticklabels(sub_a["Dataset / Subset"], fontsize=8.6)
ax.invert_yaxis()
ax.set_xlim(0, 0.043)
ax.set_xlabel("Topological Stability Index (TSI)")
ax.set_title("A. Categorical Language Families (Glottolog v4.4 vs. v5.4)", fontsize=10.5, fontweight="bold", loc="left")
ax.legend(loc="lower right", fontsize=8.5)
ax.grid(axis="x", linestyle="--", alpha=0.35)

# Panel B: Glottolog v5.4 Macroareas
ax = axes[0, 1]
reg_a = cat_df[cat_df["Dataset / Subset"].str.startswith("Macroarea")].copy()
reg_a["Name"] = reg_a["Dataset / Subset"].str.replace("Macroarea v5.4: ", "", regex=False).str.replace(" (500 km)", "", regex=False)
reg_a = reg_a.sort_values("TSI", ascending=True).reset_index(drop=True)
y_b = np.arange(len(reg_a))
colors_b = ["#d95f02" if s == "ALERT" else "#377eb8" for s in reg_a["Status"]]
ax.barh(y_b, reg_a["TSI"], color=colors_b, alpha=0.88, height=0.58)
ax.scatter(reg_a["Gamma"], y_b, color="#111111", marker="|", s=220, linewidths=2.2, zorder=5, label="Danger Horizon (Γ)")
for i, r in reg_a.iterrows():
    ax.text(max(r["TSI"], r["Gamma"]) + 0.004, i, f"{r['TSI']:.3f} ({r['TSI_to_Gamma']:.1f}× Γ)", va="center", fontsize=8.3,
            color="#b2182b" if r["Status"] == "ALERT" else "#222222", fontweight="bold" if r["Status"] == "ALERT" else "normal")
ax.set_yticks(y_b)
ax.set_yticklabels([f"{r['Name']} (n={r['n']})" for _, r in reg_a.iterrows()], fontsize=8.8)
ax.set_xlim(0, 0.21)
ax.set_xlabel("Topological Stability Index (TSI)")
ax.set_title("B. Glottolog v5.4 Language Families Across World Macroareas", fontsize=10.5, fontweight="bold", loc="left")
ax.legend(loc="lower right", fontsize=8.5)
ax.grid(axis="x", linestyle="--", alpha=0.35)

# Panel C: Continuous Global Phylogenies (EDGE6635 vs Bouckaert 2026)
ax = axes[1, 0]
sub_c = phylo_df[~phylo_df["Dataset / Subset"].str.contains("Macroarea")].reset_index(drop=True)
y_c = np.arange(len(sub_c))
colors_c = ["#d95f02" if s == "ALERT" else "#1b9e77" for s in sub_c["Status"]]
ax.barh(y_c, sub_c["TSI"], color=colors_c, alpha=0.88, height=0.52, label="Phylo TSI Score")
ax.scatter(sub_c["Gamma"], y_c, color="#111111", marker="|", s=240, linewidths=2.4, zorder=5, label="Danger Horizon (Γ)")
for i, r in sub_c.iterrows():
    ax.text(max(r["TSI"], r["Gamma"]) + 0.0005, i, f"TSI={r['TSI']:.4f} vs Γ={r['Gamma']:.4f} ({r['Status']})", va="center", fontsize=8.0,
            color="#b2182b" if r["Status"] == "ALERT" else "#1b7837", fontweight="bold")
ax.set_yticks(y_c)
ax.set_yticklabels(sub_c["Dataset / Subset"], fontsize=8.6)
ax.invert_yaxis()
ax.set_xlim(0, 0.025)
ax.set_xlabel("Topological Stability Index (TSI)")
ax.set_title("C. EDGE6635 vs. Bouckaert (2026) Global Language Phylogenies", fontsize=10.5, fontweight="bold", loc="left")
ax.legend(loc="lower right", fontsize=8.5)
ax.grid(axis="x", linestyle="--", alpha=0.35)

# Panel D: Bouckaert (2026) Macroareas
ax = axes[1, 1]
reg_d = phylo_df[phylo_df["Dataset / Subset"].str.contains("Macroarea")].copy()
reg_d["Name"] = reg_d["Dataset / Subset"].str.replace("Bouckaert (2026) Macroarea: ", "", regex=False).str.replace(" (500 km)", "", regex=False)
reg_d = reg_d.sort_values("TSI", ascending=True).reset_index(drop=True)
y_d = np.arange(len(reg_d))
colors_d = ["#d95f02" if s == "ALERT" else "#1b9e77" for s in reg_d["Status"]]
ax.barh(y_d, reg_d["TSI"], color=colors_d, alpha=0.88, height=0.58)
ax.scatter(reg_d["Gamma"], y_d, color="#111111", marker="|", s=220, linewidths=2.2, zorder=5, label="Danger Horizon (Γ)")
for i, r in reg_d.iterrows():
    ax.text(max(r["TSI"], r["Gamma"]) + 0.0015, i, f"{r['TSI']:.4f} ({r['Status']})", va="center", fontsize=8.3,
            color="#b2182b" if r["Status"] == "ALERT" else "#1b7837", fontweight="bold")
ax.set_yticks(y_d)
ax.set_yticklabels([f"{r['Name']} (n={r['n']})" for _, r in reg_d.iterrows()], fontsize=8.8)
ax.set_xlim(0, 0.072)
ax.set_xlabel("Topological Stability Index (TSI)")
ax.set_title("D. Time-Calibrated Bouckaert (2026) Phylogeny by Macroarea", fontsize=10.5, fontweight="bold", loc="left")
ax.legend(loc="lower right", fontsize=8.5)
ax.grid(axis="x", linestyle="--", alpha=0.35)

plt.suptitle("Topological Stability Audit: Skirgård et al. (2023) Grambank (Glottolog v5.4 & Bouckaert 2026)", fontsize=13, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("figures/tsi_audit_summary.png", dpi=300)
print("Saved figures/tsi_audit_summary.png")
