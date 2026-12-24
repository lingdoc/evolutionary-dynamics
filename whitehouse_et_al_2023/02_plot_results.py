import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

os.makedirs("figures", exist_ok=True)

glob_df = pd.read_csv("results/global_tree_audit_summary.csv")

rows = []
for _, r in glob_df.iterrows():
    lbl = str(r["Dataset"]).strip()
    if "Glottolog" in lbl or "Indo-European" in lbl:
        rows.append({
            "Label": lbl.replace(" (Global Glottolog Tree)", "\n(Global Glottolog)")
                        .replace(" (Global Glottolog)", "\n(Global Glottolog)")
                        .replace(" (Bayesian Tree)", "\n(Bayesian Tree)"),
            "Category": "Clade (Pass)" if r["TSI"] > r["Danger_Horizon"] else "Global (Alert)",
            "TSI": float(r["TSI"]),
            "Gamma": float(r["Danger_Horizon"]),
            "Ratio": float(r["TSI"]) / float(r["Danger_Horizon"]),
            "Struct_Comp": int(r["Struct_Comp"]),
        })

if os.path.exists("results/turchin_2022_tsi_audit.csv"):
    clade_df = pd.read_csv("results/turchin_2022_tsi_audit.csv")
    for _, r in clade_df.iterrows():
        sub = str(r["Subset"]).strip()
        lbl = "Turchin 2022\n(Global 35 NGAs)" if sub == "Global_35_NGAs" else f"{sub}\n(n={int(r['N_Polities'])})"
        rows.append({
            "Label": lbl,
            "Category": "Clade (Pass)" if bool(r["Pass_TSI"]) else "Global (Alert)",
            "TSI": float(r["TSI"]),
            "Gamma": float(r["Danger_Horizon"]),
            "Ratio": float(r["TSI"]) / float(r["Danger_Horizon"]),
            "Struct_Comp": int(r["Struct_Comp"]),
        })
elif os.path.exists("results/multiclade_tsi_audit.csv"):
    clade_df = pd.read_csv("results/multiclade_tsi_audit.csv")
    for _, r in clade_df.iterrows():
        fam = str(r["Language_Family"]).strip()
        rows.append({
            "Label": f"{fam}\n(n={int(r['N_Polities'])})",
            "Category": "Clade (Pass)" if bool(r["Pass_TSI"]) else "Global (Alert)",
            "TSI": float(r["TSI"]),
            "Gamma": float(r["Danger_Horizon"]),
            "Ratio": float(r["TSI"]) / float(r["Danger_Horizon"]),
            "Struct_Comp": int(r["Struct_Comp"]),
        })

plot_df = pd.DataFrame(rows).drop_duplicates(subset=["Label"])
plot_df = plot_df.sort_values(["Category", "Ratio"], ascending=[False, True]).reset_index(drop=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(14.2, 6.4), gridspec_kw={"width_ratios": [1.35, 1.05]}
)

# Panel A
colors = ["#d95f02" if c == "Global (Alert)" else "#1b9e77" for c in plot_df["Category"]]
y_pos = np.arange(len(plot_df))

bars = ax1.barh(y_pos, plot_df["Ratio"], color=colors, height=0.66, edgecolor="none", alpha=0.92)
ax1.axvline(1.0, color="#222222", linestyle="--", linewidth=1.3, zorder=1)
ax1.set_xscale("log")
ax1.set_xlim(0.08, 1200)
ax1.set_yticks(y_pos)
ax1.set_yticklabels(plot_df["Label"], fontsize=9)
ax1.set_xlabel("Topological Stability Ratio (TSI / Γ, log scale)", fontsize=10, fontweight="bold")
ax1.set_title("A. Global Tree Fragmentation vs. Connected Clades", fontsize=11.5, fontweight="bold", loc="left", pad=10)

for bar, (_, r) in zip(bars, plot_df.iterrows()):
    val = r["Ratio"]
    status = "ALERT" if r["Category"] == "Global (Alert)" else "PASS"
    ax1.text(
        val * 1.18,
        bar.get_y() + bar.get_height() / 2,
        f"{val:.2f}× Γ ({status})",
        va="center",
        ha="left",
        fontsize=8.4,
        color="#222222",
        fontweight="bold" if status == "ALERT" else "normal",
        zorder=4,
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85) if status == "ALERT" else None,
    )

legend_handles = [
    Patch(facecolor="#d95f02", label="Global Sample (TSI < Γ: Fractured)"),
    Patch(facecolor="#1b9e77", label="Connected Clade (TSI > Γ: Valid Routing)"),
    plt.Line2D([0], [0], color="#222222", linestyle="--", linewidth=1.3, label="Dynamic Danger Horizon (Γ)"),
]
ax1.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.4)

# Panel B
metrics = [
    "2023 Retake\nPhylo Zeros\n(1Anlz_MHG)",
    "2022 Paper\nPhylo Zeros\n(fRegrDat)",
    "Global Graph\nDisconnected\nComponents",
    "Routed Clades\nMean Struct.\nComponents",
]
values = [69.2, 75.3, 89.0, 4.5]
bar_colors_b = ["#7570b3", "#7570b3", "#d95f02", "#1b9e77"]
x_pos = np.arange(len(metrics))

bars_b = ax2.bar(x_pos, values, color=bar_colors_b, width=0.52, alpha=0.92)
ax2.set_ylim(0, 105)
ax2.set_xticks(x_pos)
ax2.set_xticklabels(metrics, fontsize=8.5)
ax2.set_ylabel("Percentage (%) / Component Count", fontsize=10, fontweight="bold")
ax2.set_title("B. Single-Century Zero-Inflation & Fragmentation", fontsize=11.5, fontweight="bold", loc="left", pad=10)

labels_b = ["69.2%\n(454/656)", "75.3%\n(494/656)", "89\ncomponents", "4.5\n(range 1–17)"]
for bar, txt in zip(bars_b, labels_b):
    ax2.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 2.2,
        txt,
        ha="center",
        va="bottom",
        fontsize=8.6,
        fontweight="bold",
        color="#222222",
    )

plt.tight_layout(pad=2.2)
out_path = "figures/tsi_2022_2023_clade_comparison.png"
plt.savefig(out_path, dpi=300, bbox_inches="tight")
print(f"Saved polished figure to {out_path}")
