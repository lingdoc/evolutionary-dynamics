"""
whitehouse_et_al_2023/03_sensitivity_reanalysis.py
Reruns the original study with:
1. Continuous spatial and patristic tree kernels (NGA-clustered)
2. Multi-century rolling complexity lags and secular temporal controls
3. Multi-clade TSI audit (N >= 5) and within-family routed pooling across all TSI > Γ clades
"""
import os
import re
import warnings
import numpy as np
import pandas as pd
import pyreadr
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from pytstability import calculate_densities

warnings.filterwarnings("ignore", category=ConvergenceWarning)
os.makedirs("results", exist_ok=True)


def map_glottolog_families(glotto_csv, pol_df):
    """
    Maps Seshat polities to canonical Glottolog Family_ID and Family_Name
    using the same bridge dictionary as 01_run_tsi_audit.py.
    """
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
    """
    Computes patristic distance matrix from a Newick tree file.
    """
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
    msp = pyreadr.read_r("data/MSP_TableData.Rdata")
    pv = pyreadr.read_r("data/PolsVars.Rdata")
    aggr = msp["AggrDat"].copy()
    dist_matrix = pv["DistMatrix"].copy()
    polities = pv["polities"].copy()
    ngas = pv["NGAs"].copy()

    # Clean polity metadata and map Glottolog families
    polities["PolID_clean"] = polities["PolID"].astype(str).str.strip()
    polities["NGA_clean"] = polities["NGA"].astype(str).str.strip()
    ngas["NGA_clean"] = ngas["NGA"].astype(str).str.strip()

    aggr_mhg = aggr[aggr["MHG"].notna() & (aggr["MHG_approv"] == 1) & aggr["SPC1"].notna()].copy()
    valid_pols = set(aggr_mhg["PolID"].astype(str).str.strip())

    pol_meta = polities[polities["PolID_clean"].isin(valid_pols)].drop_duplicates(subset=["PolID_clean"]).copy()
    pol_meta["TreeTip"] = pol_meta["PolID_clean"].apply(lambda x: re.sub(r"[^A-Za-z0-9_]", "_", x))
    pol_meta["World Region"] = pol_meta["World.Region"].fillna("Unknown").astype(str).str.strip()
    pol_meta = pd.merge(pol_meta, ngas[["NGA_clean", "Latitude", "Longitude"]], on="NGA_clean", how="left")
    pol_meta = map_glottolog_families("data/Glottolog_Languages.csv", pol_meta)

    tip_to_fam_id = dict(zip(pol_meta["TreeTip"], pol_meta["Glotto_Family_ID"]))
    tip_to_fam_name = dict(zip(pol_meta["TreeTip"], pol_meta["Glotto_Family_Name"]))

    # ---------------------------------------------------------
    # A. MULTI-CLADE TSI AUDIT ACROSS SESHAT FAMILIES (N >= 5)
    # ---------------------------------------------------------
    clade_rows = []
    fam_counts = pol_meta["Glotto_Family_Name"].value_counts()
    auditable_fams = fam_counts[fam_counts >= 5].index.tolist()
    micro_fams = fam_counts[fam_counts < 5]

    for fname in auditable_fams:
        if fname.startswith("Seshat_") or fname == "Unknown":
            continue
        sub_pol = pol_meta[pol_meta["Glotto_Family_Name"] == fname].copy()
        r_fam = calculate_densities(
            data=sub_pol,
            id_col="TreeTip",
            tree="results/seshat_global_glottolog.nwk",
            coord_cols=["Latitude", "Longitude"],
            spatial_cats="World Region",
            spatial_km=1000.0,
            verbose=False,
        )
        clade_rows.append({
            "Language_Family": fname,
            "N_Polities": len(sub_pol),
            "Spatial_Comp": r_fam["spatial_components"],
            "Struct_Comp": r_fam["structural_components"],
            "TSI": r_fam["topological_stability_index"],
            "Danger_Horizon": r_fam["critical_horizon"],
            "Pass_TSI": r_fam["topological_stability_index"] > r_fam["critical_horizon"],
        })

    clade_audit_df = pd.DataFrame(clade_rows).sort_values(["Pass_TSI", "TSI"], ascending=[False, False])
    clade_audit_df.to_csv("results/multiclade_tsi_audit.csv", index=False)
    print(f"=== MULTI-CLADE TSI AUDIT (Families with N >= 5 Polities; {len(micro_fams)} micro-families/isolates with N < 5 excluded) ===")
    print(clade_audit_df.to_string(index=False))

    # ---------------------------------------------------------
    # B. BUILD LONGITUDINAL TRANSITIONS + MULTI-CENTURY LAGS
    # ---------------------------------------------------------
    table_mhg = aggr_mhg[["NGA", "PolID", "Time", "MHG", "SPC1"]].copy()
    table_mhg["MHG"] = np.round(table_mhg["MHG"])
    table_mhg = table_mhg.sort_values(["NGA", "Time"]).reset_index(drop=True)

    regr_list = []
    for nga, dat in table_mhg.groupby("NGA", sort=False):
        dat = dat.reset_index(drop=True)
        if len(dat) > 1:
            roll_spc = []
            times = dat["Time"].values
            spcs = dat["SPC1"].values
            for idx in range(len(dat) - 1):
                t_curr = times[idx]
                window_mask = (times <= t_curr) & (times >= t_curr - 200)
                roll_spc.append(np.mean(spcs[window_mask]))

            p1 = dat.iloc[1:, [0, 1, 2, 3, 4]].reset_index(drop=True)
            p1.columns = ["NGA", "PolID", "Time_next", "MHG_next", "SPC1_next"]
            p0 = dat.iloc[:-1, [2, 3, 4]].reset_index(drop=True)
            p0.columns = ["Time", "MHG", "SPC1"]

            block = pd.concat([p1, p0], axis=1)
            block["Delta_T"] = block["Time_next"] - block["Time"]
            block["SPC1_roll300"] = roll_spc
            regr_list.append(block)

    df = pd.concat(regr_list, ignore_index=True)
    df["TreeTip"] = df["PolID"].apply(lambda x: re.sub(r"[^A-Za-z0-9_]", "_", str(x).strip()))
    df["Glotto_Family_ID"] = df["TreeTip"].map(tip_to_fam_id).fillna("Unknown")
    df["Glotto_Family_Name"] = df["TreeTip"].map(tip_to_fam_name).fillna("Unknown")

    t_mean, t_std = df["Time"].mean(), df["Time"].std()
    df["Time_z"] = (df["Time"] - t_mean) / t_std
    df["Time_z2"] = df["Time_z"] ** 2

    # ---------------------------------------------------------
    # C. COMPUTE CONTINUOUS SPATIAL & PATRISTIC TREE KERNELS
    # ---------------------------------------------------------
    tips = sorted(df["TreeTip"].unique())
    patristic_glob = compute_patristic_matrix("results/seshat_global_glottolog.nwk", tips, default_dist=20.0)

    mhg_space_k, mhg_phylo_k, mhg_phylo_routed_k = (
        np.zeros(len(df)), np.zeros(len(df)), np.zeros(len(df))
    )
    spc_space_k, spc_phylo_k = np.zeros(len(df)), np.zeros(len(df))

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
            mhg_space_k[i] = np.sum(sw * others["MHG"].values) / sw.sum()
            spc_space_k[i] = np.sum(sw * others["SPC1"].values) / sw.sum()

        pw = np.array([
            np.exp(-float(patristic_glob.loc[tip_i, r["TreeTip"]]) / 4.0)
            if (tip_i in patristic_glob.index and r["TreeTip"] in patristic_glob.columns) else 0.0
            for _, r in others.iterrows()
        ]) * tw
        if pw.sum() > 0:
            mhg_phylo_k[i] = np.sum(pw * others["MHG"].values) / pw.sum()
            spc_phylo_k[i] = np.sum(pw * others["SPC1"].values) / pw.sum()

        same_fam_mask = (others["Glotto_Family_ID"].values == fam_i).astype(float)
        pw_routed = pw * same_fam_mask
        if pw_routed.sum() > 0:
            mhg_phylo_routed_k[i] = np.sum(pw_routed * others["MHG"].values) / pw_routed.sum()

    df["Space_Kernel"] = mhg_space_k
    df["Phylo_Tree_Kernel"] = mhg_phylo_k
    df["Phylo_Within_Fam_Kernel"] = mhg_phylo_routed_k
    df["SPC1_Space_Kernel"] = spc_space_k
    df["SPC1_Phylo_Kernel"] = spc_phylo_k

    def save_model_summary(res, path):
        out = pd.DataFrame({
            "Variable": res.params.index,
            "Coef": res.params.values,
            "Clustered_SE": res.bse.values,
            "z": res.tvalues.values,
            "p_value": res.pvalues.values,
        })
        out.to_csv(path, index=False)
        return out

    # ---------------------------------------------------------
    # 1. GLOBAL FORWARD MODEL: SPC1 -> MHG(t+1)
    # ---------------------------------------------------------
    X_mhg = sm.add_constant(df[["MHG", "SPC1", "Space_Kernel", "Phylo_Tree_Kernel"]])
    res_mhg = sm.Logit(df["MHG_next"], X_mhg).fit(
        cov_type="cluster", cov_kwds={"groups": df["NGA"]}, disp=False
    )
    print("\n=== 1. GLOBAL FORWARD MODEL: SPC1 -> MHG(t+1) ===")
    print(res_mhg.summary())
    save_model_summary(res_mhg, "results/regression_replication_summary.csv")

    # ---------------------------------------------------------
    # 2. GLOBAL REVERSE / CO-DIFFUSION MODEL: MHG -> SPC1(t+1)
    # ---------------------------------------------------------
    X_spc = sm.add_constant(df[["SPC1", "MHG", "SPC1_Space_Kernel", "SPC1_Phylo_Kernel"]])
    res_spc = sm.OLS(df["SPC1_next"], X_spc).fit(
        cov_type="cluster", cov_kwds={"groups": df["NGA"]}
    )
    print("\n=== 2. GLOBAL REVERSE MODEL: MHG -> SPC1(t+1) ===")
    print(res_spc.summary())
    save_model_summary(res_spc, "results/reverse_spc1_spatial_summary.csv")

    # ---------------------------------------------------------
    # 3. MULTI-CENTURY LAG & TEMPORAL TREND MODEL (CLEANED)
    # ---------------------------------------------------------
    X_mc = sm.add_constant(df[[
        "MHG", "SPC1_roll300", "Delta_T",
        "Time_z", "Time_z2", "Space_Kernel", "Phylo_Tree_Kernel"
    ]])
    res_mc = sm.Logit(df["MHG_next"], X_mc).fit(
        cov_type="cluster", cov_kwds={"groups": df["NGA"]}, disp=False
    )
    print("\n=== 3. MULTI-CENTURY LAG & TEMPORAL TREND MODEL (GLOBAL) ===")
    print(res_mc.summary())
    save_model_summary(res_mc, "results/multicentury_forward_summary.csv")

    # ---------------------------------------------------------
    # 4. MULTI-CLADE WITHIN-FAMILY ROUTED MODEL (ALL TSI > Γ CLADES)
    # ---------------------------------------------------------
    valid_clades = set(clade_audit_df[clade_audit_df["Pass_TSI"]]["Language_Family"])
    df_routed = df[df["Glotto_Family_Name"].isin(valid_clades)].copy()

    varying_fams = [
        f for f, grp in df_routed.groupby("Glotto_Family_Name")
        if grp["MHG_next"].nunique() > 1
    ]
    df_routed = df_routed[df_routed["Glotto_Family_Name"].isin(varying_fams)].copy()

    fam_dummies = pd.get_dummies(df_routed["Glotto_Family_Name"], prefix="Fam", drop_first=True, dtype=float)
    X_routed = pd.concat([
        df_routed[["MHG", "SPC1_roll300", "Delta_T", "Time_z", "Space_Kernel", "Phylo_Within_Fam_Kernel"]],
        fam_dummies
    ], axis=1)
    X_routed = sm.add_constant(X_routed)

    res_routed = sm.Logit(df_routed["MHG_next"], X_routed).fit(
        cov_type="cluster", cov_kwds={"groups": df_routed["NGA"]}, disp=False
    )
    res_routed_pen = sm.Logit(df_routed["MHG_next"], X_routed).fit_regularized(
        method="l1", alpha=0.05, L1_wt=0.0, disp=False
    )

    print(f"\n=== 4. MULTI-CLADE WITHIN-FAMILY ROUTED MODEL (N={len(df_routed)}, Clades={sorted(varying_fams)}) ===")
    print(res_routed.summary())

    out_routed = pd.DataFrame({
        "Variable": res_routed.params.index,
        "MLE_Coef": res_routed.params.values,
        "Penalized_L2_Coef": res_routed_pen.params.values,
        "Clustered_SE": res_routed.bse.values,
        "z": res_routed.tvalues.values,
        "p_value": res_routed.pvalues.values,
    })
    out_routed.to_csv("results/multiclade_routed_summary.csv", index=False)
    print("\n--- MLE vs. L2-Penalized Coefficient Comparison (Model 4) ---")
    print(out_routed.to_string(index=False))
