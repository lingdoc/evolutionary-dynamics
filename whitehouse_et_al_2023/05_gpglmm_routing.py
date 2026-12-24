"""
05_gpglmm_routing.py
Adapts the GPBoost GP-GLMM architecture from lingdoc/constraints-endure-linguistics
to Seshat (Whitehouse et al. 2023 & Turchin et al. 2022), preserving all singleton
lineages (N=656) by assigning each micro-family/isolate its own insulated random-effect
track alongside NGA random effects and a continuous space-time exponential GP kernel.
"""
import os
import re
import warnings
import numpy as np
import pandas as pd
import pyreadr
from scipy import stats
import gpboost as gpb

warnings.simplefilter("ignore")
os.makedirs("results", exist_ok=True)


def map_glottolog_families(glotto_csv, pol_df):
    gdf = pd.read_csv(glotto_csv, low_memory=False)
    id_to_row = gdf.set_index("ID").to_dict("index")
    level_rank = {"language": 0, "dialect": 1, "family": 2}
    gdf["rank"] = gdf["Level"].map(level_rank).fillna(3)
    name_to_id = {}
    for _, r in gdf.sort_values("rank").iterrows():
        nm = str(r["Name"]).strip().lower()
        if nm and nm not in name_to_id:
            name_to_id[nm] = str(r["ID"]).strip()

    bridge = {
        "latin": "lati1261", "ancient greek": "anci1242", "greek": "mode1248",
        "sanskrit": "sans1269", "vedic sanskrit": "sans1269", "old persian": "oldp1254",
        "middle persian": "pahl1241", "persian": "west2369", "avestan": "aves1237",
        "hittite": "hitt1242", "luwian": "hier1240", "old norse": "oldn1244",
        "old french": "oldf1239", "akkadian": "akka1240", "sumerian": "sume1241",
        "egyptian": "egyp1246", "ancient egyptian": "egyp1246", "coptic": "copt1239",
        "classical chinese": "lite1248", "old chinese": "oldc1244", "middle chinese": "midd1344",
        "mandarin": "mand1415", "classical nahuatl": "clas1250", "nahuatl": "cent2132",
        "classical quechua": "clas1251", "quechua": "cusc1236", "yucatec maya": "yuca1254",
        "maya": "yuca1254", "old japanese": "oldj1239", "japanese": "nucl1643",
        "arabic": "stan1318", "classical arabic": "stan1318", "hebrew": "anci1244",
        "biblical hebrew": "anci1244", "aramaic": "impe1235", "phoenician": "phoe1239",
        "punic": "puni1241", "etruscan": "etru1241", "elamite": "elam1244",
        "hurrian": "hurr1240", "urartian": "urar1245", "turkish": "nucl1301",
        "ottoman turkish": "otto1234", "mongolian": "halh1238", "khalkha mongolian": "halh1238",
    }

    fam_ids = []
    for _, r in pol_df.iterrows():
        lang_low = str(r.get("Language", "")).strip().lower()
        fam_low = str(r.get("Family", "")).strip().lower()
        gid = (
            bridge.get(lang_low)
            or name_to_id.get(lang_low)
            or (name_to_id.get(fam_low) if fam_low in name_to_id else None)
        )
        if gid and gid in id_to_row:
            info = id_to_row[gid]
            fid = str(info.get("Family_ID", "")).strip()
            if not fid or fid == "nan":
                fid = gid
        else:
            fid = f"Singleton_{r['PolID_clean']}"
        fam_ids.append(fid)

    out = pol_df.copy()
    out["Glotto_Family_ID"] = fam_ids
    return out


def summarize_gpboost(gp_model, feature_names, model_label):
    coefs = gp_model.get_coef(std_err=True, format_pandas=True)
    rows = []
    for idx, fname in enumerate(feature_names):
        col = f"Covariate_{idx + 1}"
        param = float(coefs.loc["Param.", col])
        se = float(coefs.loc["Std. err.", col])
        z = param / se if se > 0 else np.nan
        p = float(2 * stats.norm.cdf(-np.abs(z))) if np.isfinite(z) else np.nan
        rows.append({
            "Model": model_label,
            "Variable": fname,
            "Coef": param,
            "SE": se,
            "z": z,
            "p_value": p,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    # Load 2022/2023 Seshat data
    msp = pyreadr.read_r("data/turchin_2022/MSP_TableData.Rdata")
    pv = pyreadr.read_r("data/turchin_2022/PolsVars.Rdata")
    aggr = msp["AggrDat"].copy()
    polities = pv["polities"].copy()
    ngas = pv["NGAs"].copy()

    polities["PolID_clean"] = polities["PolID"].astype(str).str.strip()
    polities["NGA_clean"] = polities["NGA"].astype(str).str.strip()
    ngas["NGA_clean"] = ngas["NGA"].astype(str).str.strip()

    cols = ["NGA", "PolID", "Time", "MSP", "SPC1", "MilTech", "Cavalry", "Agri", "Pastor"]
    aggr_sub = aggr[aggr["MSP_approv"] == 1][cols].dropna().copy()
    aggr_sub["MHG"] = (aggr_sub["MSP"] >= 0.5).astype(float)
    aggr_sub["logMSP"] = np.log10(aggr_sub["MSP"])
    aggr_sub["logMSP_sq"] = aggr_sub["logMSP"] ** 2

    # Merge coordinates & Glottolog families
    pol_meta = polities.drop_duplicates(subset=["PolID_clean"]).copy()
    pol_meta["World_Region"] = pol_meta["World.Region"].fillna("Unknown").astype(str).str.strip()
    pol_meta = pd.merge(pol_meta, ngas[["NGA_clean", "Latitude", "Longitude"]], on="NGA_clean", how="left")
    pol_meta = map_glottolog_families("data/Glottolog_Languages.csv", pol_meta)

    # Insulate singleton/micro-families (N < 5 polities) onto independent random-effect tracks
    fam_counts = pol_meta["Glotto_Family_ID"].value_counts()
    small_fams = set(fam_counts[fam_counts < 5].index)
    pol_meta["Insulated_Family"] = pol_meta.apply(
        lambda r: f"Isolate_{r['NGA_clean']}_{r['Glotto_Family_ID']}"
        if r["Glotto_Family_ID"] in small_fams else r["Glotto_Family_ID"],
        axis=1,
    )
    meta_map = pol_meta.set_index("PolID_clean")[["Insulated_Family", "World_Region", "Latitude", "Longitude"]]

    # Construct all N=656 transitions + 300-year rolling exposure
    aggr_sub = aggr_sub.sort_values(["NGA", "Time"]).reset_index(drop=True)
    roll_cols = ["SPC1", "MilTech", "Cavalry", "Agri", "Pastor"]
    regr_list = []

    for nga, dat in aggr_sub.groupby("NGA", sort=False):
        dat = dat.reset_index(drop=True)
        if len(dat) > 1:
            times = dat["Time"].values
            roll_dict = {f"{c}_roll300": [] for c in roll_cols}
            for idx in range(len(dat) - 1):
                t_curr = times[idx]
                wmask = (times <= t_curr) & (times >= t_curr - 200)
                for c in roll_cols:
                    roll_dict[f"{c}_roll300"].append(np.mean(dat[c].values[wmask]))

            p1 = dat.iloc[1:][["NGA", "PolID", "Time", "MHG", "logMSP", "SPC1"]].reset_index(drop=True)
            p1.columns = ["NGA", "PolID", "Time_next", "MHG_next", "logMSP_next", "SPC1_next"]
            p0 = dat.iloc[:-1][["Time", "MHG", "logMSP", "logMSP_sq", "SPC1"]].reset_index(drop=True)
            block = pd.concat([p1, p0, pd.DataFrame(roll_dict)], axis=1)
            block["Agri_roll300_sq"] = block["Agri_roll300"] ** 2
            block["Delta_T"] = block["Time_next"] - block["Time"]
            regr_list.append(block)

    df = pd.concat(regr_list, ignore_index=True)
    df["PolID_clean"] = df["PolID"].astype(str).str.strip()
    df = df.join(meta_map, on="PolID_clean").dropna(subset=["Latitude", "Longitude"]).reset_index(drop=True)

    df["Time_z"] = (df["Time"] - df["Time"].mean()) / df["Time"].std()
    df["Delta_T_z"] = (df["Delta_T"] - df["Delta_T"].mean()) / df["Delta_T"].std()

    # 3D Space-Time GP coordinates (scaled so 1 unit ≈ 1000 km or 500 years)
    gp_coords = np.column_stack([
        df["Latitude"].values / 10.0,
        df["Longitude"].values / 10.0,
        df["Time"].values / 500.0,
    ]).astype(float)

    # Multi-level random-effects grouping matrix (Insulated Family, NGA, World Region)
    fam_codes = df["Insulated_Family"].astype("category").cat.codes.to_numpy()
    nga_codes = df["NGA"].astype("category").cat.codes.to_numpy()
    reg_codes = df["World_Region"].astype("category").cat.codes.to_numpy()
    group_data = np.column_stack([fam_codes, nga_codes, reg_codes]).astype(float)

    all_summaries = []

    # -------------------------------------------------------------------------
    # Model A: Whitehouse et al. (2023) Binary MHG(t+1) GP-GLMM (All N=656)
    # -------------------------------------------------------------------------
    feat_a = ["Intercept", "MHG", "SPC1_roll300", "Delta_T_z", "Time_z"]
    X_a = np.column_stack([
        np.ones(len(df)),
        df["MHG"].values,
        df["SPC1_roll300"].values,
        df["Delta_T_z"].values,
        df["Time_z"].values,
    ]).astype(float)

    gpm_a = gpb.GPModel(
        group_data=group_data,
        gp_coords=gp_coords,
        cov_function="exponential",
        likelihood="bernoulli_logit",
        )
    gpm_a.set_optim_params(params={"optimizer_cov": "lbfgs", "maxit": 100})
    gpm_a.fit(y=df["MHG_next"].values, X=X_a)
    res_a = summarize_gpboost(gpm_a, feat_a, "GPBoost_2023_MHG_All_Singletons")
    all_summaries.append(res_a)
    print(f"\n=== GPBOOST SINGLETON-INSULATED LOGIT: 2023 MHG(t+1) (N={len(df)}) ===")
    print(res_a.to_string(index=False))

    # -------------------------------------------------------------------------
    # Model B: Turchin et al. (2022) Continuous logMSP(t+1) GP-LMM (All N=656)
    # -------------------------------------------------------------------------
    feat_b = [
        "Intercept", "logMSP", "logMSP_sq", "SPC1_roll300", "MilTech_roll300",
        "Cavalry_roll300", "Agri_roll300", "Agri_roll300_sq", "Pastor_roll300",
        "Delta_T_z", "Time_z"
    ]
    X_b = np.column_stack([
        np.ones(len(df)),
        df["logMSP"].values,
        df["logMSP_sq"].values,
        df["SPC1_roll300"].values,
        df["MilTech_roll300"].values,
        df["Cavalry_roll300"].values,
        df["Agri_roll300"].values,
        df["Agri_roll300_sq"].values,
        df["Pastor_roll300"].values,
        df["Delta_T_z"].values,
        df["Time_z"].values,
    ]).astype(float)

    gpm_b = gpb.GPModel(
        group_data=group_data,
        gp_coords=gp_coords,
        cov_function="exponential",
        likelihood="gaussian",
    )
    gpm_b.set_optim_params(params={"optimizer_cov": "lbfgs", "maxit": 100})
    gpm_b.fit(y=df["logMSP_next"].values, X=X_b)
    res_b = summarize_gpboost(gpm_b, feat_b, "GPBoost_2022_MSP_All_Singletons")
    all_summaries.append(res_b)
    print(f"\n=== GPBOOST SINGLETON-INSULATED GP-LMM: 2022 logMSP(t+1) (N={len(df)}) ===")
    print(res_b.to_string(index=False))

    # -------------------------------------------------------------------------
    # Model C: Reverse Causality SPC1(t+1) GP-LMM (All N=656)
    # -------------------------------------------------------------------------
    feat_c = [
        "Intercept", "SPC1", "logMSP", "MilTech_roll300",
        "Cavalry_roll300", "Agri_roll300", "Delta_T_z", "Time_z"
    ]
    X_c = np.column_stack([
        np.ones(len(df)),
        df["SPC1"].values,
        df["logMSP"].values,
        df["MilTech_roll300"].values,
        df["Cavalry_roll300"].values,
        df["Agri_roll300"].values,
        df["Delta_T_z"].values,
        df["Time_z"].values,
    ]).astype(float)

    gpm_c = gpb.GPModel(
        group_data=group_data,
        gp_coords=gp_coords,
        cov_function="exponential",
        likelihood="gaussian",
    )
    gpm_c.set_optim_params(params={"optimizer_cov": "lbfgs", "maxit": 100})
    gpm_c.fit(y=df["SPC1_next"].values, X=X_c)
    res_c = summarize_gpboost(gpm_c, feat_c, "GPBoost_Reverse_SPC1_All_Singletons")
    all_summaries.append(res_c)
    print(f"\n=== GPBOOST SINGLETON-INSULATED GP-LMM: REVERSE SPC1(t+1) (N={len(df)}) ===")
    print(res_c.to_string(index=False))

    pd.concat(all_summaries, ignore_index=True).to_csv("results/gpboost_singleton_reanalysis.csv", index=False)
    print("\nSaved GPBoost results to results/gpboost_singleton_reanalysis.csv")
