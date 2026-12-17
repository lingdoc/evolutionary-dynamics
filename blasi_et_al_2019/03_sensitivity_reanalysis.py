"""
blasi_et_al_2019/03_sensitivity_reanalysis.py - reruns the original study with sensitivity analysis.
"""
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
from scipy.stats import norm, fisher_exact
from pytstability import calculate_densities

warnings.filterwarnings("ignore")

# get the data
df_raw = pd.read_csv("data/data_labiodentals_worldwide.csv", sep=";")
df = (
    df_raw.dropna(subset=["Glottocode", "Latitude", "Longitude"])
    .sort_values(by=["Subsistence.TOM", "Subsistence.AUTOTYP", "Labiodentals"], ascending=[True, True, False])
    .drop_duplicates(subset=["Glottocode"], keep="first")
    .copy()
)

df["Family_Clean"] = df["Family"].fillna("Isolate").astype(str).str.strip()
df["y"] = df["has.labiodentals"].astype(int)

fam_counts = df["Family_Clean"].value_counts()
df["Family_Size"] = df["Family_Clean"].map(fam_counts)

def fit_glmm_sensitivity(sub_df, sub_col, label):
    """
    Fits the GLMM on the data for replication.
    `sub_df`            : the subset of data to check
    `sub_col`           : the column for regression
    `label`             : display name for the model/subset scenario
    """
    sub = sub_df.dropna(subset=[sub_col, "Family_Clean", "Area", "y"]).copy()
    sub["is_agr"] = (sub[sub_col] == "AGR").astype(int)

    # Check TSI on this exact analytic subset
    tsi_res = calculate_densities(
        data=sub,
        id_col="Glottocode",
        coord_cols=["Latitude", "Longitude"],
        spatial_cats="Area",
        spatial_km=500.0,
        struct_cats="Family_Clean",
        verbose=False
    )
    tsi = tsi_res["topological_stability_index"]
    gamma = tsi_res["critical_horizon"]

    # Crossed random-effects logistic regression: y ~ is_agr + (1 | Family) + (1 | Area)
    vc = {
        "Family": "0 + C(Family_Clean)",
        "Area": "0 + C(Area)"
    }
    model = BinomialBayesMixedGLM.from_formula("y ~ is_agr", vc, sub)
    fit = model.fit_vb()

    beta_agr = float(fit.fe_mean[1])
    se_agr = float(fit.fe_sd[1])
    z_val = beta_agr / se_agr if se_agr > 0 else np.nan
    p_val = float(2 * (1 - norm.cdf(abs(z_val))))
    odds_ratio = float(np.exp(beta_agr))

    # Random-effect standard deviations (vcp_mean are log-SDs in BinomialBayesMixedGLM)
    sd_family = float(np.exp(fit.vcp_mean[0]))
    sd_area = float(np.exp(fit.vcp_mean[1]))

    agr_rate = 100.0 * sub[sub["is_agr"] == 1]["y"].mean()
    hg_rate = 100.0 * sub[sub["is_agr"] == 0]["y"].mean()

    return {
        "Model / Subset": label,
        "n": len(sub),
        "Families": sub["Family_Clean"].nunique(),
        "TSI_Status": "PASS" if tsi >= gamma else "ALERT",
        "TSI/Gamma": round(tsi / gamma, 2),
        "AGR_f/v_%": round(agr_rate, 1),
        "HG_f/v_%": round(hg_rate, 1),
        "Beta_AGR": round(beta_agr, 3),
        "SE": round(se_agr, 3),
        "Odds_Ratio": round(odds_ratio, 2),
        "p_value": f"{p_val:.2e}" if p_val < 0.001 else f"{p_val:.4f}",
        "SD_Family": round(sd_family, 3),
        "SD_Area": round(sd_area, 3),
    }

scenarios = [
    (df, "Subsistence.TOM", "1. Full Global Sample (TOM Coding)"),
    (df, "Subsistence.AUTOTYP", "2. Sparse Primary Sample (AUTOTYP Coding)"),
    (df[df["Family_Size"] >= 5], "Subsistence.TOM", "3. Topologically Connected Families (Size >= 5)"),
    (df[df["Family_Size"] >= 10], "Subsistence.TOM", "4. Major Macro-Families Only (Size >= 10)"),
    (df[df["Area"] != "S America"], "Subsistence.TOM", "5. Exclude S America (ALERT Macroarea)"),
    (df[~df["Area"].isin(["S America", "N America"])], "Subsistence.TOM", "6. Exclude Both Americas (Old World + Pacific)"),
    (df[df["Area"] == "S America"], "Subsistence.TOM", "7. South America Only (ALERT Macroarea)"),
    (df[df["Area"] == "Africa"], "Subsistence.TOM", "8. Africa Only (High-TSI Macroarea)"),
]

results = [fit_glmm_sensitivity(sub, col, lbl) for sub, col, lbl in scenarios]
res_df = pd.DataFrame(results)
res_df.to_csv("results/sensitivity_glmm_reanalysis.csv", index=False)

print()
print("Sensitivity Reanalysis: Crossed Random-Effects GLMM [y ~ AGR + (1 | Family) + (1 | Area)]")
print("-" * 110)
print(res_df.to_string(index=False))

# Part 2: Strict Within-Family Paired Test (Eliminates Cross-Family Smoothing)
print()
print("Within-Family Stratified Check (Families with >= 2 AGR and >= 2 HG languages)")
print("-" * 110)

mixed_rows = []
for fam, grp in df.groupby("Family_Clean"):
    agr = grp[grp["Subsistence.TOM"] == "AGR"]
    hg = grp[grp["Subsistence.TOM"] == "HG"]
    if len(agr) >= 2 and len(hg) >= 2:
        mixed_rows.append({
            "Family": fam,
            "n_AGR": len(agr),
            "n_HG": len(hg),
            "AGR_f/v_%": round(100.0 * agr["y"].mean(), 1),
            "HG_f/v_%": round(100.0 * hg["y"].mean(), 1),
            "Diff_%": round(100.0 * (agr["y"].mean() - hg["y"].mean()), 1)
        })

# save results
mixed_df = pd.DataFrame(mixed_rows).sort_values("Diff_%", ascending=False)
mixed_df.to_csv("results/within_family_matched_subsistence.csv", index=False)
print(mixed_df.to_string(index=False))
