"""
passmore_jordan_2020/02_plot_results.py - plots the TSI audit results.
"""
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.makedirs("figures", exist_ok=True)

df = pd.read_csv("results/passmore_tsi_audit_summary.csv")
labels = [
    f"Austronesian\n(n = {int(df.loc[0, 'N_Societies'])})",
    f"Bantu\n(n = {int(df.loc[1, 'N_Societies'])})",
    f"Uto-Aztecan\n(n = {int(df.loc[2, 'N_Societies'])})",
    f"3-Family Forest\n(n = {int(df.loc[3, 'N_Societies'])})",
]
tsi_vals = df["TSI"].values
gamma_vals = df["Danger_Horizon"].values
colors = ["#27ae60", "#2ecc71", "#f39c12", "#3498db"]

x = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(9, 5.0))
bars = ax.bar(x, tsi_vals, width=0.52, color=colors, edgecolor="black", alpha=0.88, label="TSI Score")
ax.plot(x, gamma_vals, color="#1f2d3d", marker="o", linestyle="--", linewidth=2, label="Danger Horizon (Γ)")

for bar, v, r in zip(bars, tsi_vals, df["Ratio_TSI_Gamma"].values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        v + 0.018,
        f"{v:.4f}\n({r:.1f}× Γ)",
        ha="center",
        va="bottom",
        fontsize=9,
        fontweight="bold",
    )

ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9.5)
ax.set_ylabel("Topological Stability Index (TSI)", fontsize=10)
ax.set_title("Topological Stability Across Passmore & Jordan (2020) Macro-Families", fontsize=11, fontweight="bold")
ax.set_ylim(0, 0.95)
ax.legend(frameon=True)
ax.grid(axis="y", linestyle=":", alpha=0.5)
plt.tight_layout()
plt.savefig("figures/tsi_passmore_jordan_2020.png", dpi=300)
print("Saved figures/tsi_passmore_jordan_2020.png")
