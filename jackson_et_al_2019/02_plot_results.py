"""
jackson_et_al_2019/02_plot_results.py - plots the TSI audit results across global, regional, and clade subsets.
"""
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.makedirs("figures", exist_ok=True)

df = pd.read_csv("results/jackson_2019_tsi_audit_summary.csv")

# Select the primary multi-family & regional/clade contrasts for clean visual comparison
keep = [
    "Global CLICS3 (All Languages)",
    "South America Macroarea",
    "Eurasia Macroarea",
    "20 Modular Families Pool",
    "Indo-European (Bayesian Tree)",
    "Indo-European (Glottolog)",
    "Austronesian (Glottolog)",
]
sub = df[df["Dataset"].isin(keep)].copy()
sub["Order"] = sub["Dataset"].apply(lambda x: keep.index(x))
sub = sub.sort_values("Order").reset_index(drop=True)

short_labels = [
    "Global CLICS3\n(All 202 Fams)",
    "South America\n(50 Fams)",
    "Eurasia\n(29 Fams)",
    "20 Modular\nFamilies Pool",
    "Indo-European\n(Bayesian Tree)",
    "Indo-European\n(Glottolog)",
    "Austronesian\n(Glottolog)",
]

tsi_vals = sub["TSI"].values
gamma_vals = sub["Danger_Horizon"].values
colors = ["#e74c3c" if s == "ALERT" else "#27ae60" for s in sub["Status"]]

x = np.arange(len(short_labels))
fig, ax = plt.subplots(figsize=(10.5, 5.4))
bars = ax.bar(x, tsi_vals, width=0.55, color=colors, edgecolor="black", alpha=0.88, label="TSI Score")
ax.plot(x, gamma_vals, color="#1f2d3d", marker="o", linestyle="--", linewidth=2, label="Danger Horizon (Γ)")

ax.set_yscale("log")
ax.set_ylim(0.003, 3.5)

for bar, v, g in zip(bars, tsi_vals, gamma_vals):
    y_pos = max(v, g) * 1.18
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        y_pos,
        f"{v:.4f}",
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
    )

ax.set_xticks(x)
ax.set_xticklabels(short_labels, fontsize=9)
ax.set_ylabel("Topological Stability Index (TSI, log scale)", fontsize=10)
ax.set_title("Topological Stability Across Global CLICS3, Regional Macroareas & Clades", fontsize=11, fontweight="bold")
ax.legend(frameon=True, loc="upper left")
ax.grid(axis="y", linestyle=":", alpha=0.5)
plt.tight_layout()
plt.savefig("figures/tsi_jackson_2019_comparison.png", dpi=300)
print("Saved figures/tsi_jackson_2019_comparison.png")
