"""
blasi_et_al_2019/02_plot_results.py - plots the TSI audit results.
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

global_df = pd.read_csv("results/global_tsi_audit.csv")
ie_post = pd.read_csv("results/ie_posterior_tsi_audit.csv")
ie_sub = pd.read_csv("results/ie_subgraph_tsi_audit.csv")

plt.rcParams.update({
    "font.sans-serif": "DejaVu Sans",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8
})

fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=300)
fig.patch.set_facecolor("white")

# Panel A
ax = axes[0, 0]
core_labels = [
    "Global Unique Languages (500 km)",
    "TOM: Agriculturalists / Food Producers (AGR)",
    "TOM: Hunter-Gatherers (HG)",
    "AUTOTYP: Agriculturalists (AGR)",
    "AUTOTYP: Hunter-Gatherers (HG)",
    "Labiodentals Present (TRUE)",
    "Labiodentals Absent (FALSE)"
]
short_names = [
    "Global Full (n=2,002)",
    "TOM: AGR (n=1,535)",
    "TOM: HG (n=467)",
    "AUTOTYP: AGR (n=149)",
    "AUTOTYP: HG (n=256)",
    "Labiodentals: TRUE (n=985)",
    "Labiodentals: FALSE (n=1,017)"
]

sub_a = global_df.set_index("Dataset / Subset").loc[core_labels].reset_index()
y_pos = np.arange(len(sub_a))
colors_a = ["#d95f02" if s == "ALERT" else "#1b9e77" for s in sub_a["Status"]]

ax.barh(y_pos, sub_a["TSI"], color=colors_a, alpha=0.88, height=0.58, label="TSI Score")
ax.scatter(sub_a["Gamma"], y_pos, color="#111111", marker="|", s=260, linewidths=2.5, zorder=5, label="Danger Horizon (Γ)")

for i, row in sub_a.iterrows():
    x_txt = max(row["TSI"], row["Gamma"]) + 0.0012
    ax.text(x_txt, i, f"{row['TSI']:.4f} ({row['Status']})", va="center", fontsize=8.5,
            color="#b2182b" if row["Status"] == "ALERT" else "#1b7837", fontweight="bold")

ax.set_yticks(y_pos)
ax.set_yticklabels(short_names, fontsize=9)
ax.invert_yaxis()
ax.set_xlim(0, 0.052)
ax.set_xlabel("Topological Stability Index (TSI)", fontsize=9.5)
ax.set_title("A. Global Sample, Subsistence & Trait Subgraphs", fontsize=11, fontweight="bold", loc="left")
ax.legend(loc="lower right", frameon=True, fontsize=8.5)
ax.grid(axis="x", linestyle="--", alpha=0.35)

# Panel B
ax = axes[0, 1]
area_df = global_df[global_df["Dataset / Subset"].str.startswith("Area:")].copy()
area_df["Area_Name"] = area_df["Dataset / Subset"].str.replace("Area: ", "", regex=False)
area_df = area_df.sort_values("TSI", ascending=True).reset_index(drop=True)

y_area = np.arange(len(area_df))
colors_b = ["#d95f02" if s == "ALERT" else "#377eb8" for s in area_df["Status"]]

ax.barh(y_area, area_df["TSI"], color=colors_b, alpha=0.88, height=0.6)
ax.scatter(area_df["Gamma"], y_area, color="#111111", marker="|", s=220, linewidths=2.2, zorder=5, label="Danger Horizon (Γ)")

for i, row in area_df.iterrows():
    x_txt = max(row["TSI"], row["Gamma"]) + 0.005
    ax.text(x_txt, i, f"{row['TSI']:.3f} [{row['Labiodental_%']:.0f}% f/v]", va="center", fontsize=8.5,
            color="#b2182b" if row["Status"] == "ALERT" else "#222222",
            fontweight="bold" if row["Status"] == "ALERT" else "normal")

ax.set_yticks(y_area)
ax.set_yticklabels([f"{r['Area_Name']} (n={r['n']})" for _, r in area_df.iterrows()], fontsize=9)
ax.set_xlim(0, 0.35)
ax.set_xlabel("Topological Stability Index (TSI)", fontsize=9.5)
ax.set_title("B. Macroarea Stability & Labiodental Prevalence", fontsize=11, fontweight="bold", loc="left")
ax.legend(loc="lower right", frameon=True, fontsize=8.5)
ax.grid(axis="x", linestyle="--", alpha=0.35)

# Panel C
ax = axes[1, 0]
tb = ie_post[ie_post["Tree_Set"] == "Tree_B"]["TSI"]
tc = ie_post[ie_post["Tree_Set"] == "Tree_C"]["TSI"]

bins = np.linspace(0.03, 0.27, 22)
ax.hist(tb, bins=bins, alpha=0.65, color="#4daf4a", edgecolor="black", linewidth=0.5,
        label=f"Tree B: Bouckaert et al. (Mean = {tb.mean():.3f})")
ax.hist(tc, bins=bins, alpha=0.60, color="#984ea3", edgecolor="black", linewidth=0.5,
        label=f"Tree C: Chang et al. (Mean = {tc.mean():.3f})")

mean_gamma_ie = ie_post["Gamma"].mean()
ax.axvline(mean_gamma_ie, color="#d95f02", linestyle="--", linewidth=2.0,
           label=f"Mean Danger Horizon Γ = {mean_gamma_ie:.4f} (0/200 Alerts)")

ax.set_xlabel("Topological Stability Index (TSI)", fontsize=9.5)
ax.set_ylabel("Posterior Tree Count (100 trees each)", fontsize=9.5)
ax.set_title("C. Indo-European Diachronic Posterior Trees (n = 52)", fontsize=11, fontweight="bold", loc="left")
ax.legend(loc="upper right", frameon=True, fontsize=8.5)
ax.grid(axis="y", linestyle="--", alpha=0.35)

# Panel D
ax = axes[1, 1]
ie_labels = [
    "Full IE (Joint 1000 km, n=52)",
    "Full IE (Tree Only, n=52)",
    "Alive Languages (n=33)",
    "Extinct / Historical (n=19)",
    "Labiodental Present (n=35)",
    "Labiodental Absent (n=17)"
]
y_ie = np.arange(len(ie_sub))
ax.barh(y_ie, ie_sub["TSI"], color="#1b9e77", alpha=0.88, height=0.55, label="TSI Score (All PASS)")
ax.scatter(ie_sub["Gamma"], y_ie, color="#111111", marker="|", s=240, linewidths=2.3, zorder=5, label="Danger Horizon (Γ)")

for i, row in ie_sub.iterrows():
    ax.text(row["TSI"] + 0.005, i, f"{row['TSI']:.4f}", va="center", fontsize=8.5, fontweight="bold", color="#1b7837")

ax.set_yticks(y_ie)
ax.set_yticklabels(ie_labels, fontsize=9)
ax.invert_yaxis()
ax.set_xlim(0, 0.31)
ax.set_xlabel("Topological Stability Index (TSI)", fontsize=9.5)
ax.set_title("D. Indo-European Attestation & Trait Subgraphs", fontsize=11, fontweight="bold", loc="left")
ax.legend(loc="lower right", frameon=True, fontsize=8.5)
ax.grid(axis="x", linestyle="--", alpha=0.35)

plt.suptitle("Topological Stability Audit: Blasi et al. (2019) Global & Indo-European Labiodental Datasets",
             fontsize=13, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("figures/tsi_audit_summary.png", dpi=300)
print("Saved figures/tsi_audit_summary.png")
