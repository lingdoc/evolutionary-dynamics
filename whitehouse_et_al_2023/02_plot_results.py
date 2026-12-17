"""
whitehouse_et_al_2023/02_plot_results.py - plots the TSI audit results.
"""
import os
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("figures", exist_ok=True)

labels = [
    "Whitehouse 2019\n(Seshat Cat.)",
    "Beheim 2021\n(Direct MHG)",
    "Whitehouse 2023\n(1Anlz_MHG)",
    "Whitehouse 2023\n(Glottolog Tree)",
    "Beheim 2021\n(Glottolog Tree)",
    "IE Clade Subset\n(Bayesian Tree)",
]
tsi_vals = [0.0277, 0.0782, 0.0277, 0.0030, 0.0030, 0.0288]
gamma_vals = [0.0141, 0.0140, 0.0131, 0.0174, 0.0178, 0.0104]
colors = ["#f39c12", "#2ecc71", "#f39c12", "#e74c3c", "#e74c3c", "#27ae60"]

x = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(10, 5.2))
bars = ax.bar(x, tsi_vals, width=0.55, color=colors, edgecolor="black", alpha=0.88, label="TSI Score")
ax.plot(x, gamma_vals, color="#1f2d3d", marker="o", linestyle="--", linewidth=2, label="Danger Horizon (Γ)")

for bar, v in zip(bars, tsi_vals):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        v + 0.002,
        f"{v:.4f}",
        ha="center",
        va="bottom",
        fontsize=9,
        fontweight="bold",
    )

ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("Topological Stability Index (TSI)", fontsize=10)
ax.set_title("Topological Stability Across Seshat Categorical vs. Glottolog & Bayesian Trees", fontsize=11, fontweight="bold")
ax.set_ylim(0, 0.092)
ax.legend(frameon=True)
ax.grid(axis="y", linestyle=":", alpha=0.5)
plt.tight_layout()
plt.savefig("figures/tsi_exact_2023_retake_comparison.png", dpi=300)
print("Saved figures/tsi_exact_2023_retake_comparison.png")
