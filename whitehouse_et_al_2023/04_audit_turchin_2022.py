"""
04_audit_turchin_2022.py
Audits Turchin et al. (2022, RBB) "Explaining the rise of moralizing religions"
using data in rrbb_a_2065345_sm7268/:
1. Reconstructs their exact fRegrDat.R Phylogeny term to verify zero-inflation.
2. Runs pytstability on the 35-NGA MSP polity sample (global vs. clades).
3. Re-estimates their core MSP(t+1) and SPC1(t+1) multi-driver regressions
   with NGA-clustered SEs, continuous spatial/patristic kernels, Delta_T,
   quadratic calendar-time controls (Time_z, Time_z2), 300-year rolling
   predictor exposure, and within-family routing across TSI > Γ clades.
"""
import os
import re
import numpy as np
import pandas as pd
import pyreadr
import statsmodels.api as sm
from pytstability import calculate_densities

os.makedirs("results", exist_ok=True)
SUBDIR = "data/turchin_2022"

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

    fam_ids, fam_names = [], []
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
            fname = str(id_to_row.get(fid, {}).get("Name", fid)).strip()
        else:
            fid = f"Seshat_{fam_low}" if fam_low not in ["", "nan", "unknown"] else "Unknown"
            fname = fid
        fam_ids.append(fid)
        fam_names.append(fname)

    out = pol_df.copy()
    out["Glotto_Family_ID"] = fam_ids
    out["Glotto_Family_Name"] = fam_names
    return out

def compute_patristic_matrix(nwk_path, tip_names, default_dist=20.0):
    with open(nwk_path, "r", encoding="utf-8") as fh:
        nwk = fh.read().strip().rstrip(";")
    parent, branch_len, node_counter = {}, {}, 0

    def new_internal():
        nonlocal node_counter
        node_counter += 1
        return f"__node_{node_counter}__"

    stack, token, i = [[]], "", 0
    while i < len(nwk):
        ch = nwk[i]
        if ch == "(":
            stack.append([])
            token = ""
        elif ch in [",", ")"]:
            if token:
                parts = token.split(":")
                name = parts[0].strip()
                blen = float(parts[1]) if len(parts) > 1 and parts[1].strip() else 1.0
                stack[-1].append((name, blen))
                token = ""
            if ch == ")":
                children = stack.pop()
                j, lbl_tok = i + 1, ""
                while j < len(nwk) and nwk[j] not in [",", ")", ";"]:
                    lbl_tok += nwk[j]
                    j += 1
                parts = lbl_tok.split(":")
                iname = parts[0].strip() if parts[0].strip() else new_internal()
                iblen = float(parts[1]) if len(parts) > 1 and parts[1].strip() else 1.0
                for cname, cblen in children:
                    parent[cname] = iname
                    branch_len[cname] = cblen
                stack[-1].append((iname, iblen))
                i = j - 1
        else:
            token += ch
        i += 1

    def ancestors(node):
        anc, curr, dist = {node: 0.0}, node, 0.0
        while curr in parent:
            dist += branch_len.get(curr, 1.0)
            curr = parent[curr]
            anc[curr] = dist
        return anc

    anc_cache = {t: ancestors(t) for t in tip_names}
    n = len(tip_names)
    dmat = pd.DataFrame(np.zeros((n, n)), index=tip_names, columns=tip_names)
    for a in range(n):
        aa = anc_cache[tip_names[a]]
        for b in range(a + 1, n):
            ab = anc_cache[tip_names[b]]
            common = set(aa.keys()) & set(ab.keys())
            d = min(aa[c] + ab[c] for c in common) if common else default_dist
            dmat.iat[a, b] = d
            dmat.iat[b, a] = d
    return dmat

if __name__ == "__main__":
    msp = pyreadr.read_r(os.path.join(SUBDIR, "MSP_TableData.Rdata"))
    pv = pyreadr.read_r(os.path.join(SUBDIR, "PolsVars.Rdata"))
    aggr = msp["AggrDat"].copy()
    dist_matrix = pv["DistMatrix"].copy()
    polities = pv["polities"].copy()
    ngas = pv["NGAs"].copy()

    polities["PolID_clean"] = polities["PolID"].astype(str).str.strip()
    polities["NGA_clean"] = polities["NGA"].astype(str).str.strip()
    ngas["NGA_clean"] = ngas["NGA"].astype(str).str.strip()

    cols_2022 = ["NGA", "PolID", "Time", "MSP", "SPC1", "MilTech", "Cavalry", "Agri", "Pastor", "EnvPC1", "EnvPC2"]
    aggr_sub = aggr[aggr["MSP_approv"] == 1][cols_2022].dropna().copy()
    aggr_sub["logMSP"] = np.log10(aggr_sub["MSP"])
    aggr_sub["logMSP_sq"] = aggr_sub["logMSP"] ** 2

    # 1. TSI Audit on the 35-NGA MSP sample
    valid_pols = set(aggr_sub["PolID"].astype(str).str.strip())
    pol_meta = polities[polities["PolID_clean"].isin(valid_pols)].drop_duplicates(subset=["PolID_clean"]).copy()
    pol_meta["TreeTip"] = pol_meta["PolID_clean"].apply(lambda x: re.sub(r"[^A-Za-z0-9_]", "_", x))
    pol_meta["World Region"] = pol_meta["World.Region"].fillna("Unknown").astype(str).str.strip()
    pol_meta = pd.merge(pol_meta, ngas[["NGA_clean", "Latitude", "Longitude"]], on="NGA_clean", how="left")
    pol_meta = map_glottolog_families("data/Glottolog_Languages.csv", pol_meta)

    r_glob = calculate_densities(
        data=pol_meta,
        id_col="TreeTip",
        tree="results/seshat_global_glottolog.nwk",
        coord_cols=["Latitude", "Longitude"],
        spatial_cats="World Region",
        spatial_km=1000.0,
        verbose=False,
    )
    print("=== TURCHIN ET AL. (2022) 35-NGA MSP SAMPLE TSI AUDIT ===")
    print(f"Polities={len(pol_meta)}, NGAs={pol_meta['NGA_clean'].nunique()}, "
          f"SpatialComp={r_glob['spatial_components']}, StructComp={r_glob['structural_components']}, "
          f"TSI={r_glob['topological_stability_index']:.6f}, Gamma={r_glob['critical_horizon']:.6f}, "
          f"Pass={r_glob['topological_stability_index'] > r_glob['critical_horizon']}")

    clade_rows = [{
        "Subset": "Global_35_NGAs",
        "N_Polities": len(pol_meta),
        "Spatial_Comp": r_glob["spatial_components"],
        "Struct_Comp": r_glob["structural_components"],
        "TSI": r_glob["topological_stability_index"],
        "Danger_Horizon": r_glob["critical_horizon"],
        "Pass_TSI": r_glob["topological_stability_index"] > r_glob["critical_horizon"],
    }]
    fam_counts = pol_meta["Glotto_Family_Name"].value_counts()
    for fname in fam_counts[fam_counts >= 5].index:
        if fname.startswith("Seshat_") or fname == "Unknown":
            continue
        sub_p = pol_meta[pol_meta["Glotto_Family_Name"] == fname].copy()
        rf = calculate_densities(
            data=sub_p,
            id_col="TreeTip",
            tree="results/seshat_global_glottolog.nwk",
            coord_cols=["Latitude", "Longitude"],
            spatial_cats="World Region",
            spatial_km=1000.0,
            verbose=False,
        )
        clade_rows.append({
            "Subset": fname,
            "N_Polities": len(sub_p),
            "Spatial_Comp": rf["spatial_components"],
            "Struct_Comp": rf["structural_components"],
            "TSI": rf["topological_stability_index"],
            "Danger_Horizon": rf["critical_horizon"],
            "Pass_TSI": rf["topological_stability_index"] > rf["critical_horizon"],
        })
    clade_df = pd.DataFrame(clade_rows)
    clade_df.to_csv("results/turchin_2022_tsi_audit.csv", index=False)
    print(clade_df.to_string(index=False))

    # 2. Construct transitions + 300-year rolling predictors + fRegrDat.R check
    aggr_sub = aggr_sub.sort_values(["NGA", "Time"]).reset_index(drop=True)
    regr_list = []
    roll_cols = ["SPC1", "MilTech", "Cavalry", "Agri", "Pastor"]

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

            p1 = dat.iloc[1:][["NGA", "PolID", "Time", "logMSP", "SPC1"]].reset_index(drop=True)
            p1.columns = ["NGA", "PolID", "Time_next", "logMSP_next", "SPC1_next"]
            p0 = dat.iloc[:-1][[
                "Time", "logMSP", "logMSP_sq", "SPC1", "MilTech", "Cavalry",
                "Agri", "Pastor", "EnvPC1", "EnvPC2"
            ]].reset_index(drop=True)

            block = pd.concat([p1, p0, pd.DataFrame(roll_dict)], axis=1)
            block["Agri_roll300_sq"] = block["Agri_roll300"] ** 2
            block["Delta_T"] = block["Time_next"] - block["Time"]
            block["Time_orig_t"] = block["Time_next"] - 100
            regr_list.append(block)

    df = pd.concat(regr_list, ignore_index=True)

    # Reconstruct exact fRegrDat.R single-century discrete Phylogeny term
    pol_lang_map = polities.set_index("PolID_clean")[["Language", "Genus", "Family"]].to_dict("index")
    orig_phylo = np.zeros(len(df))
    for i in range(len(df)):
        t1 = df.loc[i, "Time_orig_t"]
        nga_i = df.loc[i, "NGA"]
        pid_i = str(df.loc[i, "PolID"]).strip()
        pl1 = pol_lang_map.get(pid_i, {})
        peers = df[(df["Time_orig_t"] == t1) & (df["NGA"] != nga_i)]
        if len(peers) > 1:
            vals = []
            for _, r in peers.iterrows():
                pl2 = pol_lang_map.get(str(r["PolID"]).strip(), {})
                w = 0.0
                if pl1.get("Family") == pl2.get("Family") and pd.notna(pl1.get("Family")):
                    w = 0.25
                if pl1.get("Genus") == pl2.get("Genus") and pd.notna(pl1.get("Genus")):
                    w = 0.50
                if pl1.get("Language") == pl2.get("Language") and pd.notna(pl1.get("Language")):
                    w = 1.00
                vals.append(w * r["logMSP"])
            orig_phylo[i] = np.mean(vals)

    zero_pct = 100.0 * np.mean(orig_phylo == 0.0)
    print(f"\nfRegrDat.R Original Phylogeny Term: {np.sum(orig_phylo == 0.0)} / {len(df)} ({zero_pct:.1f}%) exact zeros")

    # 3. Continuous spatial/patristic kernels + quadratic calendar time + within-family routing
    tip_to_fam_id = dict(zip(pol_meta["TreeTip"], pol_meta["Glotto_Family_ID"]))
    tip_to_fam_name = dict(zip(pol_meta["TreeTip"], pol_meta["Glotto_Family_Name"]))
    df["TreeTip"] = df["PolID"].apply(lambda x: re.sub(r"[^A-Za-z0-9_]", "_", str(x).strip()))
    df["Glotto_Family_ID"] = df["TreeTip"].map(tip_to_fam_id).fillna("Unknown")
    df["Glotto_Family_Name"] = df["TreeTip"].map(tip_to_fam_name).fillna("Unknown")

    t_mean, t_std = df["Time"].mean(), df["Time"].std()
    df["Time_z"] = (df["Time"] - t_mean) / t_std
    df["Time_z2"] = df["Time_z"] ** 2

    tips = sorted(df["TreeTip"].unique())
    patristic = compute_patristic_matrix("results/seshat_global_glottolog.nwk", tips, default_dist=20.0)

    msp_space, msp_phylo_routed = np.zeros(len(df)), np.zeros(len(df))
    spc_space, spc_phylo_routed = np.zeros(len(df)), np.zeros(len(df))

    for i in range(len(df)):
        t_i = df.loc[i, "Time"]
        nga_i = df.loc[i, "NGA"]
        tip_i = df.loc[i, "TreeTip"]
        fam_i = df.loc[i, "Glotto_Family_ID"]

        others = df[df["NGA"] != nga_i]
        tw = np.exp(-np.abs(others["Time"].values - t_i) / 500.0)

        sw = np.array([
            np.exp(-float(dist_matrix.loc[nga_i, r["NGA"]]) / 1000.0)
            if (nga_i in dist_matrix.index and r["NGA"] in dist_matrix.columns) else 0.0
            for _, r in others.iterrows()
        ]) * tw
        if sw.sum() > 0:
            msp_space[i] = np.sum(sw * others["logMSP"].values) / sw.sum()
            spc_space[i] = np.sum(sw * others["SPC1"].values) / sw.sum()

        same_fam = (others["Glotto_Family_ID"].values == fam_i).astype(float)
        pw = np.array([
            np.exp(-float(patristic.loc[tip_i, r["TreeTip"]]) / 4.0)
            if (tip_i in patristic.index and r["TreeTip"] in patristic.columns) else 0.0
            for _, r in others.iterrows()
        ]) * tw * same_fam
        if pw.sum() > 0:
            msp_phylo_routed[i] = np.sum(pw * others["logMSP"].values) / pw.sum()
            spc_phylo_routed[i] = np.sum(pw * others["SPC1"].values) / pw.sum()

    df["MSP_Space_Kernel"] = msp_space
    df["MSP_Phylo_Routed"] = msp_phylo_routed
    df["SPC1_Space_Kernel"] = spc_space
    df["SPC1_Phylo_Routed"] = spc_phylo_routed

    valid_clades = set(clade_df[(clade_df["Subset"] != "Global_35_NGAs") & (clade_df["Pass_TSI"])]["Subset"])
    df_routed = df[df["Glotto_Family_Name"].isin(valid_clades)].copy()
    fam_dummies = pd.get_dummies(df_routed["Glotto_Family_Name"], prefix="Fam", drop_first=True, dtype=float)

    # Routed Multi-Driver MSP(t+1) Model with 300-year rolling exposure & quadratic time
    X_msp = pd.concat([
        df_routed[[
            "logMSP", "logMSP_sq", "SPC1_roll300", "MilTech_roll300", "Cavalry_roll300",
            "Agri_roll300", "Agri_roll300_sq", "Pastor_roll300",
            "Delta_T", "Time_z", "Time_z2", "MSP_Space_Kernel", "MSP_Phylo_Routed"
        ]],
        fam_dummies
    ], axis=1)
    X_msp = sm.add_constant(X_msp)
    res_msp = sm.OLS(df_routed["logMSP_next"], X_msp).fit(
        cov_type="cluster", cov_kwds={"groups": df_routed["NGA"]}
    )
    print(f"\n=== ROUTED 2022 MULTI-DRIVER MODEL (300-YR ROLLING): MSP(t+1) (N={len(df_routed)}) ===")
    print(res_msp.summary())
    pd.DataFrame({
        "Variable": res_msp.params.index,
        "Coef": res_msp.params.values,
        "Clustered_SE": res_msp.bse.values,
        "z": res_msp.tvalues.values,
        "p_value": res_msp.pvalues.values,
    }).to_csv("results/turchin_2022_msp_reanalysis.csv", index=False)

    # Routed Multi-Driver SPC1(t+1) Model with 300-year rolling exposure & quadratic time
    X_spc = pd.concat([
        df_routed[[
            "SPC1", "logMSP", "MilTech_roll300", "Cavalry_roll300", "Agri_roll300",
            "Delta_T", "Time_z", "Time_z2", "SPC1_Space_Kernel", "SPC1_Phylo_Routed"
        ]],
        fam_dummies
    ], axis=1)
    X_spc = sm.add_constant(X_spc)
    res_spc = sm.OLS(df_routed["SPC1_next"], X_spc).fit(
        cov_type="cluster", cov_kwds={"groups": df_routed["NGA"]}
    )
    print(f"\n=== ROUTED 2022 MULTI-DRIVER MODEL (300-YR ROLLING): SPC1(t+1) (N={len(df_routed)}) ===")
    print(res_spc.summary())
    pd.DataFrame({
        "Variable": res_spc.params.index,
        "Coef": res_spc.params.values,
        "Clustered_SE": res_spc.bse.values,
        "z": res_spc.tvalues.values,
        "p_value": res_spc.pvalues.values,
    }).to_csv("results/turchin_2022_spc1_reanalysis.csv", index=False)
