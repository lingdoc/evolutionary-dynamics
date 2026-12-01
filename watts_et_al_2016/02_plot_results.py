import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load saved posterior sweep results from Audit 5
post_df = pd.read_csv("results/posterior_tsi_audit.csv")

# Audit 2: Spatial Sweep Data
spatial_df = pd.DataFrame({
    "km": [500.0, 750.0, 1000.0, 1500.0, 2000.0, 2500.0],
    "TSI": [0.037436, 0.037436, 0.125769, 0.125769, 0.125769, 0.125769],
    "Gamma": [0.012194, 0.008975, 0.004518, 0.004518, 0.004518, 0.004518],
    "S_giant": [0.2151, 0.3333, 0.8602, 0.9355, 0.9462, 0.9570]
})

# Audit 3: Trait-Stratified Subgraphs Data
subset_df = pd.DataFrame({
    "Label": [
        "Full Sample\n(n=93)",
        "Strat: Level 1-2\n(n=65)",
        "Sacrifice: Absent\n(n=53)",
        "Strat: Level 1\n(n=20)",
        "Sacrifice: Present\n(n=40)",
        "Strat: High (Lvl 3)\n(n=28)"
    ],
    "TSI": [0.125769, 0.119739, 0.095645, 0.051260, 0.038886, 0.028012],
    "Gamma": [0.004518, 0.006835, 0.006389, 0.007530, 0.009461, 0.009144],
    "P_iso": [0.0430, 0.0615, 0.0943, 0.2000, 0.2250, 0.2500]
})

# Audit 4: 50% Random Sub-Sampling Data (n = 46, 20 Replicates)
sub46_df = pd.DataFrame({
    "Seed": list(range(20)),
    "TSI": [
        0.122041, 0.045976, 0.103097, 0.125652, 0.096067,
        0.120376, 0.141766, 0.093121, 0.118094, 0.036391,
        0.159148, 0.142388, 0.128926, 0.090281, 0.134053,
        0.116239, 0.092308, 0.122549, 0.142323, 0.113649
    ],
    "Struct_Comp": [6, 14, 7, 7, 8, 7, 5, 7, 6, 16, 5, 5, 6, 9, 6, 8, 9, 5, 5, 7]
})

# Styling
plt.rcParams.update({
    "font.sans-serif": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--"
})

fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=300)
fig.suptitle(
    "Topological Stability Index (TSI) Replication Audit: Watts et al. (2016, Nature)",
    fontsize=14, fontweight="bold", y=0.98
)

# ------------------------------------------------------------------------------
# Panel A: Posterior Tree Uncertainty (100 Sampled Trees)
# ------------------------------------------------------------------------------
ax = axes[0, 0]
ax.hist(post_df["TSI"], bins=16, color="#2b5c8f", edgecolor="white", alpha=0.88, label="Posterior Trees (n=100)")
ci_low, ci_high = np.percentile(post_df["TSI"], [2.5, 97.5])
ax.axvspan(ci_low, ci_high, color="#2b5c8f", alpha=0.14, label=f"95% CI [{ci_low:.3f}, {ci_high:.3f}]")
ax.axvline(0.125769, color="#1b9e77", linestyle="-", linewidth=2, label="Summary Tree TSI (0.1258)")
ax.axvline(post_df["Gamma"].mean(), color="#d95f02", linestyle="--", linewidth=2, label=f"Mean Danger Horizon Γ ({post_df['Gamma'].mean():.4f})")
ax.set_title("A. Posterior Phylogenetic Uncertainty (100 Trees)", fontweight="bold", loc="left")
ax.set_xlabel("Topological Stability Index (TSI)")
ax.set_ylabel("Tree Count")
ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)

# ------------------------------------------------------------------------------
# Panel B: Spatial Percolation Sweep (500 km - 2,500 km)
# ------------------------------------------------------------------------------
ax = axes[0, 1]
ax2 = ax.twinx()
ax2.spines["top"].set_visible(False)

l1 = ax.plot(spatial_df["km"], spatial_df["TSI"], marker="o", linewidth=2.3, color="#2b5c8f", label="TSI Score")
l2 = ax.plot(spatial_df["km"], spatial_df["Gamma"], marker="s", linestyle="--", linewidth=1.8, color="#d95f02", label="Danger Horizon (Γ)")
l3 = ax2.plot(spatial_df["km"], spatial_df["S_giant"], marker="^", linestyle=":", linewidth=2.0, color="#1b9e77", label="Giant Component (S_giant)")

ax.axvspan(750, 1000, color="#f0e442", alpha=0.25)
ax.annotate("Percolation Jump\n(750 → 1,000 km)", xy=(875, 0.082), xytext=(1180, 0.065),
            arrowprops=dict(arrowstyle="->", color="#444444", lw=1.2), fontsize=8.5, fontweight="bold")

ax.set_title("B. Spatial Radius Sensitivity & Percolation Threshold", fontweight="bold", loc="left")
ax.set_xlabel("Spatial Connection Threshold (km)")
ax.set_ylabel("TSI / Danger Horizon (Γ)", color="#2b5c8f")
ax2.set_ylabel("Spatial Giant Component Share (S_giant)", color="#1b9e77")
ax.set_ylim(0, 0.15)
ax2.set_ylim(0, 1.05)

lines = l1 + l2 + l3
labels = [l.get_label() for l in lines]
ax.legend(lines, labels, loc="center right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)

# ------------------------------------------------------------------------------
# Panel C: Trait-Stratified Subgraph Stability
# ------------------------------------------------------------------------------
ax = axes[1, 0]
y_pos = np.arange(len(subset_df))
colors = ["#2b5c8f", "#4a7bb0", "#4a7bb0", "#7fa8d4", "#d95f02", "#b2182b"]

bars = ax.barh(y_pos, subset_df["TSI"], color=colors, height=0.6, alpha=0.9, label="Subgraph TSI")
ax.scatter(subset_df["Gamma"], y_pos, color="black", marker="D", s=38, zorder=5, label="Subgraph Γ Threshold")

for i, (tsi, piso) in enumerate(zip(subset_df["TSI"], subset_df["P_iso"])):
    ax.text(tsi + 0.003, i, f"{tsi:.4f} (P_iso={piso:.0%})", va="center", fontsize=8.2)

ax.set_yticks(y_pos)
ax.set_yticklabels(subset_df["Label"], fontsize=8.8)
ax.invert_yaxis()
ax.set_xlim(0, 0.175)
ax.set_xlabel("Topological Stability Index (TSI)")
ax.set_title("C. Trait-Stratified Subgraphs (Sparsity in High Stratification)", fontweight="bold", loc="left")
ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)

# ------------------------------------------------------------------------------
# Panel D: 50% Sub-Sampling Stress Test (n = 46, 20 Replicates)
# ------------------------------------------------------------------------------
ax = axes[1, 1]
sc = ax.scatter(
    sub46_df["Struct_Comp"], sub46_df["TSI"],
    c=sub46_df["TSI"], cmap="viridis", s=70, edgecolor="black", linewidth=0.7, zorder=4
)
ax.axhline(0.112222, color="#2b5c8f", linestyle="-.", linewidth=1.6, label="Mean 50% Sub-Sample TSI (0.1122)")
ax.axhline(0.007108, color="#d95f02", linestyle="--", linewidth=1.8, label="Mean Danger Horizon Γ (0.0071)")

for seed_id in list(range(20)):
    row = sub46_df[sub46_df["Seed"] == seed_id].iloc[0]
    offset_x = -2.3 if seed_id in [1, 9] else 0.4
    offset_y = 0.006 if seed_id != 10 else -0.010
    ax.annotate(
        f"Seed {seed_id}\n(TSI={row['TSI']:.3f})",
        xy=(row["Struct_Comp"], row["TSI"]),
        xytext=(row["Struct_Comp"] + offset_x, row["TSI"] + offset_y),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0),
        fontsize=8
    )

ax.set_title("D. 50% Random Sub-Sampling (n=46) vs. Clade Fragmentation", fontweight="bold", loc="left")
ax.set_xlabel("Structural Components (Clades at Optimal Depth)")
ax.set_ylabel("Topological Stability Index (TSI)")
ax.set_ylim(0, 0.18)
ax.set_xlim(3.5, 17.5)
ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("figures/tsi_audit_summary.png", dpi=300)
print("Saved 'figures/tsi_audit_summary.png'.")
