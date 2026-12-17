"""
watts_et_al_2016/03_sensitivity_reanalysis.py - verifies regression stability on high-TSI Austronesian data.
"""
import difflib
import json
import os
import re
import numpy as np
import pandas as pd
import statsmodels.api as sm
from pytstability import calculate_densities

os.makedirs("results", exist_ok=True)
CLDF_DIR = "data/phlorest-gray_et_al2009-958d17b/cldf"


def haversine_km(lat1, lon1, lat2, lon2):
    """Computes great-circle distance in kilometers."""
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def compute_patristic_matrix(nwk_path, tip_names):
    """Computes patristic distances across matched Austronesian summary tree tips."""
    with open(nwk_path, "r", encoding="utf-8") as fh:
        raw = fh.read().strip()

    trans = {}
    m_tr = re.search(r"translate\s+(.*?);", raw, flags=re.IGNORECASE | re.DOTALL)
    if m_tr:
        for item in m_tr.group(1).split(","):
            parts = item.strip().split()
            if len(parts) >= 2:
                trans[parts[0].strip()] = parts[1].strip().strip("\"'")

    m_tree = re.search(r"tree\s+\S+\s*=\s*(?:\[[^\]]*\]\s*)?(\(.*?;)", raw, flags=re.IGNORECASE | re.DOTALL)
    nwk = m_tree.group(1).strip() if m_tree else raw
    nwk = re.sub(r"\[&[^\]]*\]", "", nwk).rstrip(";")
    if trans:
        nwk = re.sub(r"(?<=[(,])\s*(\d+)\s*(?=:)", lambda m: trans.get(m.group(1), m.group(1)), nwk)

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
                name = parts[0].strip().strip("\"'")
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
            d = min(aa[c] + ab[c] for c in common) if common else np.nan
            dmat.iat[a, b] = d
            dmat.iat[b, a] = d
    return dmat


if __name__ == "__main__":
    # 1. Load and match the 93 Austronesian societies
    langs_df = pd.read_csv(os.path.join(CLDF_DIR, "languages.csv"))
    trees_df = pd.read_csv(os.path.join(CLDF_DIR, "trees.csv"))
    media_df = pd.read_csv(os.path.join(CLDF_DIR, "media.csv"))

    summary_row = trees_df[trees_df["Tree_Type"] == "summary"].iloc[0]
    media_row = media_df[media_df["ID"] == summary_row["Media_ID"]].iloc[0]
    tree_file = media_row["Path_In_Zip"] if pd.notna(media_row.get("Path_In_Zip")) else media_row["Name"]
    tree_path = os.path.join(CLDF_DIR, str(tree_file))
    if not os.path.exists(tree_path) or tree_path.endswith("data.nex"):
        cands = [f for f in os.listdir(CLDF_DIR) if f.endswith((".trees", ".nwk", ".tre", ".nex")) and f != "data.nex"]
        tree_path = os.path.join(CLDF_DIR, next((f for f in cands if "summary" in f.lower()), cands[0]))

    watts_df = pd.read_csv("data/watts_2016_data.csv")
    watts_df["ABVD Code"] = watts_df["ABVD Code"].astype(str).str.strip()
    watts_df["abvd_id"] = watts_df["ABVD Code"].replace({"261": "1119", "349": "175", "360": "154"})

    with open("data/abvd_languages.json", "r", encoding="utf-8") as f:
        geo = json.load(f)
    abvd_df = pd.DataFrame([
        {
            "abvd_id": str(feat["properties"]["language"]["id"]),
            "abvd_name": feat["properties"]["language"]["name"],
            "Glottocode": feat["properties"]["language"]["glottocode"],
            "macroarea": feat["properties"]["language"]["macroarea"],
            "latitude": float(feat["properties"]["language"]["latitude"]),
            "longitude": float(feat["properties"]["language"]["longitude"]),
        }
        for feat in geo["features"]
    ]).drop_duplicates(subset=["abvd_id"])

    w_df = pd.merge(watts_df, abvd_df, on="abvd_id", how="inner")
    matched, used_tips = [], set()
    for _, row in w_df.iterrows():
        cands = langs_df[langs_df["Glottocode"] == row["Glottocode"]].copy()
        if cands.empty:
            clean_target = "".join(ch.lower() for ch in row["abvd_name"] if ch.isalnum())
            langs_df["clean_name"] = langs_df["Name"].astype(str).apply(lambda s: "".join(ch.lower() for ch in s if ch.isalnum()))
            close = difflib.get_close_matches(clean_target, langs_df["clean_name"].tolist(), n=3, cutoff=0.6)
            cands = langs_df[langs_df["clean_name"].isin(close)].copy()
        cands["sim"] = cands["Name"].astype(str).apply(lambda n: difflib.SequenceMatcher(None, row["abvd_name"].lower(), n.lower()).ratio())
        cands = cands.sort_values("sim", ascending=False)
        unused = cands[~cands["ID"].isin(used_tips)]
        tip = unused.iloc[0] if not unused.empty else cands.iloc[0]
        used_tips.add(tip["ID"])
        rec = row.to_dict()
        rec["tree_tip_id"] = tip["ID"]
        matched.append(rec)

    df = pd.DataFrame(matched).reset_index(drop=True)
    strat_col = [c for c in df.columns if "stratification" in c.lower()][0]
    sac_col = [c for c in df.columns if "sacrifice" in c.lower()][0]

    df["High_Strat"] = (df[strat_col] == 3).astype(int)
    df["Sacrifice"] = df[sac_col].astype(int)

    # 2. Compute spatial (1,000 km) & phylogenetic patristic autocorrelation controls
    tips = df["tree_tip_id"].tolist()
    pmat = compute_patristic_matrix(tree_path, tips)
    med_pdist = np.nanmedian(pmat.values[pmat.values > 0])

    space_lag, phylo_lag = np.zeros(len(df)), np.zeros(len(df))
    for i in range(len(df)):
        mask = np.arange(len(df)) != i
        dists = haversine_km(df.loc[i, "latitude"], df.loc[i, "longitude"], df.loc[mask, "latitude"].values, df.loc[mask, "longitude"].values)
        sw = np.exp(-dists / 1000.0)
        space_lag[i] = np.sum(sw * df.loc[mask, "Sacrifice"].values) / sw.sum()

        pdists = pmat.iloc[i, mask].values
        valid = ~np.isnan(pdists)
        if valid.any():
            pw = np.exp(-pdists[valid] / med_pdist)
            phylo_lag[i] = np.sum(pw * df.loc[mask, "Sacrifice"].values[valid]) / pw.sum()

    df["Space_Lag"] = space_lag
    df["Phylo_Lag"] = phylo_lag

    # 3. Fit sensitivity models across topologically stable (PASS) Austronesian sample
    rows = []

    def record_model(sub_df, cols, label, cluster=False):
        tsi_r = calculate_densities(
            data=sub_df, id_col="tree_tip_id", tree=tree_path,
            tree_type="adaptive", struct_depth="auto",
            coord_cols=["latitude", "longitude"], spatial_cats="macroarea", spatial_km=1000.0, verbose=False
        )
        tsi, gamma = tsi_r["topological_stability_index"], tsi_r["critical_horizon"]
        X = sm.add_constant(sub_df[cols])
        if cluster:
            fit = sm.Logit(sub_df["Sacrifice"], X).fit(cov_type="cluster", cov_kwds={"groups": sub_df["macroarea"]}, disp=False)
        else:
            fit = sm.Logit(sub_df["Sacrifice"], X).fit(disp=False)
        beta = float(fit.params["High_Strat"])
        se = float(fit.bse["High_Strat"])
        pval = float(fit.pvalues["High_Strat"])
        rows.append({
            "Model / Subset": label,
            "n": len(sub_df),
            "TSI_Status": "PASS" if tsi >= gamma else "ALERT",
            "TSI/Gamma": round(tsi / gamma, 2),
            "HighStrat_Sac_%": round(100.0 * sub_df[sub_df["High_Strat"] == 1]["Sacrifice"].mean(), 1),
            "LowModStrat_Sac_%": round(100.0 * sub_df[sub_df["High_Strat"] == 0]["Sacrifice"].mean(), 1),
            "Beta_HighStrat": round(beta, 3),
            "SE": round(se, 3),
            "Odds_Ratio": round(float(np.exp(beta)), 2),
            "p_value": f"{pval:.2e}" if pval < 0.001 else f"{pval:.4f}",
        })

    record_model(df, ["High_Strat"], "1. Baseline Logit (n = 93)")
    record_model(df, ["High_Strat"], "2. Macroarea-Clustered Logit (n = 93)", cluster=True)
    record_model(df, ["High_Strat", "Space_Lag", "Phylo_Lag"], "3. Spatial + Phylogenetic Kernel Logit (n = 93)", cluster=True)
    record_model(df[df["longitude"] < 140], ["High_Strat"], "4. Western Austronesia / ISEA (Lon < 140E)")
    record_model(df[df["longitude"] >= 140], ["High_Strat"], "5. Remote Oceania / Pacific (Lon >= 140E)")

    out_df = pd.DataFrame(rows)
    out_df.to_csv("results/sensitivity_reanalysis_summary.csv", index=False)
    print("\nSensitivity Reanalysis: High Stratification -> Human Sacrifice (Watts et al. 2016)")
    print("-" * 105)
    print(out_df.to_string(index=False))
