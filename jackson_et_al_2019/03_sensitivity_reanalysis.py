"""
jackson_et_al_2019/03_sensitivity_reanalysis.py - replicates Geography.R, decomposes macroarea
vs. continuous distance effects, and tests individual language-level phylogeny vs. space.
"""
import os
import re
import igraph as ig
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

os.makedirs("results", exist_ok=True)

def haversine_matrix(lat1, lon1, lat2, lon2):
    """Vectorized great-circle distance in km between two sets of coordinates."""
    r = 6371.0
    phi1, phi2 = np.radians(lat1)[:, None], np.radians(lat2)[None, :]
    dphi = phi2 - phi1
    dlambda = np.radians(lon2)[None, :] - np.radians(lon1)[:, None]
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

def haversine_upper(lats, lons):
    """Computes upper-triangle great-circle distances in km for N points."""
    r = 6371.0
    iu = np.triu_indices(len(lats), k=1)
    phi1 = np.radians(lats[iu[0]])
    phi2 = np.radians(lats[iu[1]])
    dphi = phi2 - phi1
    dlam = np.radians(lons[iu[1]] - lons[iu[0]])
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    return iu, 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

def compute_patristic_upper(nwk_path, tip_names, iu, default_dist=20.0):
    """Computes upper-triangle patristic distances from Newick tree."""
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
    dists = np.full(len(iu[0]), default_dist, dtype=float)
    for idx, (a, b) in enumerate(zip(iu[0], iu[1])):
        aa, ab = anc_cache[tip_names[a]], anc_cache[tip_names[b]]
        common = set(aa.keys()) & set(ab.keys())
        if common:
            dists[idx] = min(aa[c] + ab[c] for c in common)
    return dists

def norm_fam(name):
    return str(name).strip().replace(".", "-")

def run_family_level_reanalysis(geo_path, fam_info_path, langs_unique):
    d2 = pd.read_csv(geo_path)
    fam_info = pd.read_csv(fam_info_path)

    d2["fam1"] = d2["rows"].apply(norm_fam)
    d2["fam2"] = d2["vars"].apply(norm_fam)
    fam_info["fam_clean"] = fam_info["family"].apply(norm_fam)
    fam_info = fam_info.sort_values("used_languages", ascending=False).drop_duplicates(subset=["fam_clean"])
    langs_unique["fam_clean"] = langs_unique["Family"].apply(norm_fam)

    sub_all = d2.dropna(subset=["values.emotion", "values.distance"]).copy()
    r_all, p_all = stats.pearsonr(sub_all["values.emotion"], sub_all["values.distance"])
    sub_rel = d2.dropna(subset=["values.emotion_rel", "values.distance"]).copy()
    r_rel, p_rel = stats.pearsonr(sub_rel["values.emotion_rel"], sub_rel["values.distance"])

    print("=== 1. FAMILY-LEVEL REPLICATION OF GEOGRAPHY.R ===")
    print(f"All Emotion ARI vs Centroid Dist (N={len(sub_all)}): r = {r_all:.4f}, p = {p_all:.6f}")
    print(f"Perm-Robust ARI vs Centroid Dist (N={len(sub_rel)}): r = {r_rel:.4f}, p = {p_rel:.6f}")

    info_map = fam_info.set_index("fam_clean").to_dict("index")
    fam_macro = langs_unique.groupby("fam_clean")["Macroarea"].agg(
        lambda s: s.mode().iloc[0] if len(s) else "Unknown"
    ).to_dict()
    fam_coords = {
        f: (grp["Latitude"].values, grp["Longitude"].values)
        for f, grp in langs_unique.groupby("fam_clean")
    }

    min_used, mean_density, same_macro, lang_space_kernel = [], [], [], []
    for _, row in sub_all.iterrows():
        f1, f2 = row["fam1"], row["fam2"]
        i1, i2 = info_map.get(f1, {}), info_map.get(f2, {})
        min_used.append(np.nanmin([i1.get("used_languages", np.nan), i2.get("used_languages", np.nan)]))
        mean_density.append(np.nanmean([i1.get("density", np.nan), i2.get("density", np.nan)]))
        same_macro.append(1.0 if fam_macro.get(f1, "U1") == fam_macro.get(f2, "U2") else 0.0)

        if f1 in fam_coords and f2 in fam_coords:
            lat1, lon1 = fam_coords[f1]
            lat2, lon2 = fam_coords[f2]
            dmat = haversine_matrix(lat1, lon1, lat2, lon2)
            lang_space_kernel.append(float(np.mean(np.exp(-dmat / 1000.0))))
        else:
            lang_space_kernel.append(np.nan)

    sub_all["log_min_used"] = np.log1p(min_used)
    sub_all["mean_density"] = mean_density
    sub_all["same_macroarea"] = same_macro
    sub_all["lang_space_kernel"] = lang_space_kernel
    sub_all["dist_1000km"] = sub_all["values.distance"] / 1000.0

    within_df = sub_all[sub_all["same_macroarea"] == 1.0]
    cross_df = sub_all[sub_all["same_macroarea"] == 0.0]
    r_within, p_within = stats.pearsonr(within_df["values.emotion"], within_df["values.distance"])
    r_cross, p_cross = stats.pearsonr(cross_df["values.emotion"], cross_df["values.distance"])

    print(f"Within-Macroarea Pairs (N={len(within_df)}): r = {r_within:+.4f}, p = {p_within:.6f}")
    print(f"Cross-Macroarea Pairs  (N={len(cross_df)}): r = {r_cross:+.4f}, p = {p_cross:.6f}")

    m_base = smf.ols("Q('values.emotion') ~ dist_1000km", data=sub_all).fit(
        cov_type="cluster", cov_kwds={"groups": sub_all["fam1"]}
    )
    ctrl_df = sub_all.dropna(subset=["log_min_used", "mean_density"]).copy()
    m_ctrl = smf.ols(
        "Q('values.emotion') ~ dist_1000km + same_macroarea + log_min_used + mean_density",
        data=ctrl_df,
    ).fit(cov_type="cluster", cov_kwds={"groups": ctrl_df["fam1"]})

    kern_df = sub_all.dropna(subset=["lang_space_kernel", "log_min_used", "mean_density"]).copy()
    m_kernel = smf.ols(
        "Q('values.emotion') ~ lang_space_kernel + same_macroarea + log_min_used + mean_density",
        data=kern_df,
    ).fit(cov_type="cluster", cov_kwds={"groups": kern_df["fam1"]})

    print("\n--- Family-Level Controlled Regression (Centroid Distance + Macroarea + Sparsity) ---")
    print(m_ctrl.summary().tables[1])

    rows = []
    for mname, mod in [
        ("Family_Baseline_Centroid_Dist", m_base),
        ("Family_Controlled_Centroid_Dist", m_ctrl),
        ("Family_Controlled_Lang_Space_Kernel", m_kernel),
    ]:
        for var in mod.params.index:
            rows.append({
                "Level": "Family_Pair",
                "Model": mname,
                "Variable": var,
                "Coef": mod.params[var],
                "Clustered_SE": mod.bse[var],
                "z": mod.tvalues[var],
                "p_value": mod.pvalues[var],
            })
    return rows

def run_language_level_reanalysis(rw_base, langs_raw, tree_path):
    emo_df = pd.read_csv(f"{rw_base}/emotion_concepts.txt", sep="\t")
    emo_set = set(emo_df["Concept"].astype(str).str.strip())

    langs_raw = langs_raw.copy()
    langs_raw["lang_key"] = langs_raw["dataset_ID"].astype(str).str.strip() + "-" + langs_raw["ID"].astype(str).str.strip()
    key_to_gcode = dict(zip(langs_raw["lang_key"], langs_raw["Glottocode"]))

    g = ig.Graph.Read_GML(f"{rw_base}/network-1-families.gml")
    norm_gloss = ["HAPPY" if str(v["Gloss"]).strip() == "HAPPINESS" else str(v["Gloss"]).strip() for v in g.vs]
    emo_vids = {idx for idx, gl in enumerate(norm_gloss) if gl in emo_set}

    pair_to_col, gcode_edges = {}, {}
    for e in g.es:
        u, v = e.tuple
        if u in emo_vids and v in emo_vids:
            g1, g2 = sorted([norm_gloss[u], norm_gloss[v]])
            if g1 == g2 or (g1 == "MERRY" and g2 == "SAD"):
                continue
            pair = (g1, g2)
            if pair not in pair_to_col:
                pair_to_col[pair] = len(pair_to_col)
            col_idx = pair_to_col[pair]
            for lk in str(e["languages"]).split(";"):
                gc = key_to_gcode.get(lk.strip())
                if gc:
                    gcode_edges.setdefault(gc, set()).add(col_idx)

    active = langs_raw[langs_raw["Glottocode"].isin(gcode_edges.keys())].drop_duplicates(subset=["Glottocode"]).reset_index(drop=True)
    active["TreeTip"] = active["Glottocode"].apply(lambda x: re.sub(r"[^A-Za-z0-9_]", "_", x))

    mat = np.zeros((len(active), len(pair_to_col)), dtype=np.float32)
    for i, gc in enumerate(active["Glottocode"]):
        for c in gcode_edges[gc]:
            mat[i, c] = 1.0

    iu, geo_dist = haversine_upper(active["Latitude"].values, active["Longitude"].values)
    norms = np.linalg.norm(mat, axis=1)
    cos_sim = (mat @ mat.T)[iu] / np.maximum(norms[iu[0]] * norms[iu[1]], 1e-8)

    fams = active["Family"].values
    macros = active["Macroarea"].values
    same_fam = (fams[iu[0]] == fams[iu[1]]).astype(float)
    same_macro = (macros[iu[0]] == macros[iu[1]]).astype(float)
    patristic_dist = compute_patristic_upper(tree_path, active["TreeTip"].tolist(), iu, default_dist=20.0)

    rel_near = cos_sim[(same_fam == 1.0) & (geo_dist < 1000.0)]
    rel_dist = cos_sim[(same_fam == 1.0) & (geo_dist > 3000.0)]
    unrel_near = cos_sim[(same_fam == 0.0) & (geo_dist < 1000.0)]
    unrel_dist = cos_sim[(same_fam == 0.0) & (geo_dist > 3000.0)]
    t_stat, p_val = stats.ttest_ind(rel_dist, unrel_near, equal_var=False)

    print("\n=== 2. LANGUAGE-LEVEL PHYLOGENY VS. SPACE (N=178 ACTIVE LANGUAGES) ===")
    print(f"Related + Near    (<1,000 km, N={len(rel_near):,}): mean cosine sim = {rel_near.mean():.4f}")
    print(f"Related + Distant (>3,000 km, N={len(rel_dist):,}): mean cosine sim = {rel_dist.mean():.4f}")
    print(f"Unrelated + Near  (<1,000 km, N={len(unrel_near):,}): mean cosine sim = {unrel_near.mean():.4f}")
    print(f"Unrelated + Dist  (>3,000 km, N={len(unrel_dist):,}): mean cosine sim = {unrel_dist.mean():.4f}")
    print(f"Related Distant vs. Unrelated Near: t = {t_stat:.4f}, p = {p_val:.4f}")

    pair_df = pd.DataFrame({
        "lang1": active["Glottocode"].values[iu[0]],
        "cos_sim": cos_sim,
        "same_fam": same_fam,
        "phylo_prox": np.exp(-patristic_dist / 4.0),
        "space_kernel": np.exp(-geo_dist / 1000.0),
        "same_macro": same_macro,
    })
    mod = smf.ols("cos_sim ~ same_fam + phylo_prox + space_kernel + same_macro", data=pair_df).fit(
        cov_type="cluster", cov_kwds={"groups": pair_df["lang1"]}
    )
    print("\n--- Language-Level Joint Regression (Clustered by Language) ---")
    print(mod.summary().tables[1])

    rows = []
    for var in mod.params.index:
        rows.append({
            "Level": "Language_Pair",
            "Model": "Lang_Joint_Phylo_vs_Space",
            "Variable": var,
            "Coef": mod.params[var],
            "Clustered_SE": mod.bse[var],
            "z": mod.tvalues[var],
            "p_value": mod.pvalues[var],
        })
    return rows

if __name__ == "__main__":
    geo_path = "data/integrated_file.csv"
    fam_info_path = "data/clics3_All_Fam_Info.csv"
    lang_path = "data/languages_v2.csv"
    rw_base = "data"
    tree_path = "results/clics3_global_glottolog.nwk"

    langs_raw = pd.read_csv(lang_path, low_memory=False).dropna(subset=["Glottocode", "Latitude", "Longitude"]).copy()
    langs_raw["Glottocode"] = langs_raw["Glottocode"].astype(str).str.strip()
    langs_raw["Family"] = langs_raw["Family"].fillna("Isolate_Unclassified").astype(str).str.strip()
    langs_raw["Macroarea"] = langs_raw["Macroarea"].fillna("Unknown").astype(str).str.strip()
    langs_unique = langs_raw.drop_duplicates(subset=["Glottocode"]).copy()

    all_rows = []
    all_rows.extend(run_family_level_reanalysis(geo_path, fam_info_path, langs_unique))
    all_rows.extend(run_language_level_reanalysis(rw_base, langs_raw, tree_path))

    out_df = pd.DataFrame(all_rows)
    out_df.to_csv("results/jackson_2019_sensitivity_summary.csv", index=False)
    print("\nSaved results/jackson_2019_sensitivity_summary.csv")
