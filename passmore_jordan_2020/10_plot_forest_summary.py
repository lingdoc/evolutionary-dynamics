"""
10_plot_forest_summary.py - generates publication-ready forest plot comparing
Descent Rules vs. Post-Marital Residence effects across Bouckaert (2026) and GLED (2022)
hierarchical Bayesian GP-GLMMs.
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

GLOBAL_CSV = "results/pymc_gpglmm_global_summary.csv"
RES_GLED_CSV = "results/pymc_gpglmm_residence_and_gled.csv"
OUT_PNG = "figures/descent_vs_residence_forest.png"


def main():
    g = pd.read_csv(GLOBAL_CSV)
    r = pd.read_csv(RES_GLED_CSV)

    # Select rows in top-to-bottom display order
    rows_spec = [
        (g, None, "para_neq_cross ~ Norm_Unilineal", "Unilineal Descent\n(single-side lineage, Bouckaert 2026)", "Descent"),
        (r, "GLED_2022", "para_neq_cross ~ Norm_Unilineal", "Unilineal Descent\n(single-side lineage, GLED 2022)", "Descent"),
        (g, None, "para_neq_cross ~ Norm_Patrilineal", "Patrilineal Descent\n(father's side lineage, Bouckaert 2026)", "Descent"),
        (r, "GLED_2022", "para_neq_cross ~ Norm_Patrilineal", "Patrilineal Descent\n(father's side lineage, GLED 2022)", "Descent"),
        (r, "Bouckaert2026", "para_neq_cross ~ Norm_Matrilocal", "Matrilocal Residence\n(live with wife's family, Bouckaert 2026)", "Residence"),
        (r, "Bouckaert2026", "sib_eq_cross ~ Norm_Ambilocal_Bilocal", "Ambilocal / Bilocal Residence\n(live with either family, Bouckaert 2026)", "Residence"),
        (r, "Bouckaert2026", "para_neq_cross ~ Norm_Patrilocal", "Patrilocal Residence\n(live with husband's family, Bouckaert 2026)", "Residence"),
        (r, "GLED_2022", "sib_eq_cross ~ Norm_Neolocal", "Neolocal Residence\n(independent household, GLED 2022)", "Residence"),
    ]

    records = []
    for df_src, tree_val, mod_name, label, group in rows_spec:
        sub = df_src[df_src["Model"] == mod_name]
        if tree_val is not None:
            sub = sub[sub["Tree"] == tree_val]
        row = sub.iloc[0]
        records.append({
            "Label": f"{label}, N={int(row['N_Glottocodes'])}",
            "Group": group,
            "Mean": float(row["Beta_Mean"]),
            "Low": float(row["HDI_3%"]),
            "High": float(row["HDI_97%"]),
            "P_gt_0": float(row["P_Beta_Gt_0"]),
        })

    plot_df = pd.DataFrame(records).iloc[::-1].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=180)
    y_pos = np.arange(len(plot_df))

    # Shaded background band for Residence (bottom 4 rows: y = 0..3)
    ax.axhspan(-0.55, 3.55, color="#F3F4F6", zorder=0)
    ax.axhline(3.55, color="#CBD5E1", linestyle="--", linewidth=0.9, zorder=1)
    ax.axvline(0.0, color="#111827", linestyle="--", linewidth=1.3, zorder=2)

    for i, row in plot_df.iterrows():
        is_descent = row["Group"] == "Descent"
        color = "#1D4ED8" if is_descent else "#6B7280"
        weight = "bold" if is_descent else "normal"
        ax.errorbar(
            row["Mean"],
            i,
            xerr=[[row["Mean"] - row["Low"]], [row["High"] - row["Mean"]]],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=2.2,
            capsize=4,
            capthick=1.6,
            markersize=7.5,
            zorder=4,
        )
        txt = f"β = {row['Mean']:+.2f}  (P(>0) = {row['P_gt_0'] * 100:.1f}%)"
        ax.text(
            row["High"] + 0.22,
            i,
            txt,
            va="center",
            ha="left",
            fontsize=8.8,
            color="#1E3A8A" if is_descent else "#374151",
            fontweight=weight,
            zorder=5,
        )

    # Section headers with clean background boxes so x=0 dashed line does not cut through text
    ax.text(
        -4.65,
        7.38,
        "DESCENT RULES (Strong Effect — Counters Passmore & Jordan 2020)",
        fontsize=8.6,
        fontweight="bold",
        color="#1D4ED8",
        va="center",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.95),
        zorder=6,
    )
    ax.text(
        -4.65,
        3.32,
        "POST-MARITAL RESIDENCE (No Clear Effect — Matches Passmore & Jordan 2020)",
        fontsize=8.6,
        fontweight="bold",
        color="#4B5563",
        va="center",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F3F4F6", edgecolor="none", alpha=0.98),
        zorder=6,
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["Label"], fontsize=9.2, color="#111827")
    ax.set_xlim(-4.9, 10.6)
    ax.set_ylim(-0.6, 7.8)
    ax.set_xlabel(
        "Effect Size on Kinship Terminology (Log-Odds β ± 94% Credible Interval)\n"
        "← Less Likely to Distinguish Cross/Parallel Kin   |   More Likely to Distinguish Cross/Parallel Kin →",
        fontsize=9.3,
        labelpad=8,
    )
    ax.set_title(
        "What Shapes Kinship Vocabulary? Lineage Rules vs. Living Arrangements\n"
        "Hierarchical Bayesian GP-GLMM Estimates Across Bouckaert (2026) and GLED (2022)",
        fontsize=10.2,
        fontweight="bold",
        pad=12,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#9CA3AF")
    ax.spines["bottom"].set_color("#9CA3AF")
    ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)

    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=220)
    plt.close()
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
