"""
01_run_tsi_audit.py - Topological Stability Index (TSI) audit of Passmore et al. (2024),
"Independent histories underlie global musical, linguistic, and genetic diversity" (Nature Communications).
"""
import os
import re
import numpy as np
import pandas as pd
import openpyxl
from pytstability import calculate_densities

os.makedirs("results", exist_ok=True)


def extract_nexus_tree_to_newick(nexus_path, out_nwk):
    """Extracts the tree from R/ape NEXUS output, resolves Translate IDs, and writes Newick."""
    with open(nexus_path, "r", encoding="utf-8", errors="replace") as fh:
        text = fh.read()

    translate = {}
    tm = re.search(r"\btranslate\b(.*?);", text, flags=re.IGNORECASE | re.DOTALL)
    if tm:
        for line in tm.group(1).splitlines():
            line = line.strip().rstrip(",")
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) == 2:
                translate[parts[0].strip()] = parts[1].strip().strip("'\"")

    tree_m = re.search(r"\btree\b[^=;]*=\s*([^;]+);", text, flags=re.IGNORECASE | re.DOTALL)
    if not tree_m:
        raise ValueError(f"No TREE block found in {nexus_path}")
    raw_tree = tree_m.group(1)
    body = raw_tree[raw_tree.find("("):]
    body = re.sub(r"\[[^\]]*\]", "", body)
    body = re.sub(r"\s+", "", body)

    def replace_tip(match):
        lead, raw_id, colon = match.group(1), match.group(2), match.group(3)
        name = translate.get(raw_id, raw_id).strip("'\"")
        clean = re.sub(r"[^A-Za-z0-9_]", "_", name)
        return f"{lead}{clean}{colon}"

    body = re.sub(r"([\(,])([^\s:\(\),]+)(:)", replace_tip, body)
    nwk = f"{body};"
    with open(out_nwk, "w", encoding="utf-8") as fh:
        fh.write(nwk)
    tips = set(re.findall(r"[\(,]([A-Za-z0-9_]+):", body))
    return body, tips


def bind_societies_to_glottocode_tree(base_body, sub_df, out_nwk):
    """Attaches society-level tips (Soc_<id>) onto shared Glottocode tips in the EDGE phylogeny."""
    tip_to_socs = {}
    for _, r in sub_df.iterrows():
        gc = r["Phylo_Glottocode"]
        tip_to_socs.setdefault(gc, []).append(r["TreeTip"])

    mod = base_body
    for gc, soc_tips in tip_to_socs.items():
        m = re.search(r"([\(,])" + re.escape(gc) + r":([0-9.eE+-]+)", mod)
        if m:
            lead, blen = m.group(1), m.group(2)
            leaves = ",".join(f"{st}:0.0001" for st in soc_tips)
            mod = mod[:m.start()] + f"{lead}({leaves}){gc}:{blen}" + mod[m.end():]

    with open(out_nwk, "w", encoding="utf-8") as fh:
        fh.write(f"{mod};")
    return out_nwk


def extract_sheet_society_ids(xlsx_path, sheet_name):
    """Extracts ordered numeric society_ids from Passmore et al. distance Excel sheets."""
    raw = pd.read_excel(xlsx_path, sheet_name=sheet_name, skiprows=2)
    last_col = raw.columns[-1]
    ids = []
    for val in raw[last_col].dropna():
        m = re.search(r"(\d+)", str(val))
        if m:
            ids.append(int(m.group(1)))
    return ids


if __name__ == "__main__":
    print("Loading Passmore et al. (2024) society metadata and distance matrices...")
    df_songs = pd.read_csv("data/paired_data.csv", low_memory=False)
    song_counts = df_songs.groupby("society_id").size().rename("n_songs")

    soc_df = (
        df_songs.sort_values("song_id")
        .groupby("society_id", as_index=False)
        .first()
        .merge(song_counts, on="society_id")
    )

    soc_df["Latitude"] = pd.to_numeric(soc_df["Society_latitude"], errors="coerce")
    soc_df["Longitude"] = pd.to_numeric(soc_df["Society_longitude"], errors="coerce")
    soc_df["Family_Clean"] = soc_df["Language_family"].fillna("Isolate").astype(str).str.strip()
    soc_df["Region_Clean"] = soc_df["Region"].fillna("Unknown").astype(str).str.strip()
    soc_df["Phylo_Glottocode"] = soc_df["phylogeny.glottocode"].fillna("").astype(str).str.strip()
    soc_df["Is_Proxy"] = soc_df["glottocodeProxyGJB"].notna()
    soc_df["TreeTip"] = soc_df["society_id"].apply(lambda x: f"Soc_{int(x)}")

    ids_2songs = extract_sheet_society_ids(
        "data/latent_variablemodelcantometrics_2songsdistances.xlsx", "GeographicDist"
    )
    ids_10songs = extract_sheet_society_ids(
        "data/latent_variablemodelcantometrics_10songsdistances.xlsx", "GeographicDist"
    )
    ids_sccs = extract_sheet_society_ids(
        "data/latent_variablemodelcantometrics_sccsdistances.xlsx", "GeographicDist"
    )

    df_2songs = soc_df[soc_df["n_songs"] >= 2].copy()
    df_10songs = soc_df[soc_df["n_songs"] >= 10].copy()
    df_matched_2 = soc_df[soc_df["society_id"].isin(ids_2songs)].copy()
    df_matched_10 = soc_df[soc_df["society_id"].isin(ids_10songs)].copy()
    df_matched_sccs = soc_df[soc_df["society_id"].isin(ids_sccs)].copy()

    # -----------------------------------------------------------------------
    # Part A: Categorical Language Family & Spatial Graph Audit
    # -----------------------------------------------------------------------
    print("\nPart A: Categorical Language Family & Spatial Connectivity Audit")
    print("-" * 82)

    def audit_categorical(sub_df, label, spatial_km=500.0):
        sub = sub_df.dropna(subset=["Latitude", "Longitude"]).copy()
        if len(sub) < 4:
            return None
        res = calculate_densities(
            data=sub,
            id_col="TreeTip",
            coord_cols=["Latitude", "Longitude"],
            spatial_cats="Region_Clean",
            spatial_km=spatial_km,
            struct_cats="Family_Clean",
            verbose=False,
        )
        tsi = res["topology_stability_index"]
        gamma = res["critical_horizon"]
        return {
            "Dataset / Subset": label,
            "n": len(sub),
            "Families": sub["Family_Clean"].nunique(),
            "Spatial_km": spatial_km,
            "TSI": round(tsi, 6),
            "Gamma": round(gamma, 6),
            "TSI_to_Gamma": round(tsi / gamma, 2) if gamma > 0 else np.nan,
            "Spatial_Comp": res["spatial_components"],
            "Struct_Comp": res["structural_components"],
            "Spatial_P_iso": round(res["spatial_metrics"]["P_isolated"], 4),
            "Struct_P_iso": round(res["structural_metrics"]["P_isolated"], 4),
            "Status": "PASS" if tsi >= gamma else "ALERT",
        }

    cat_specs = [
        ("All GJB Societies (500 km)", soc_df, 500.0),
        ("All GJB Societies (1000 km)", soc_df, 1000.0),
        ("2+ Songs Sample (n=719, 500 km)", df_2songs, 500.0),
        ("2+ Songs Sample (n=719, 1000 km)", df_2songs, 1000.0),
        ("10+ Songs Sample (n=222, 500 km)", df_10songs, 500.0),
        ("Matched Global 2+ Songs (n=117, 500 km)", df_matched_2, 500.0),
        ("Matched Global 2+ Songs (n=117, 1000 km)", df_matched_2, 1000.0),
        ("Matched Direct Glottocode Only (500 km)", df_matched_2[~df_matched_2["Is_Proxy"]], 500.0),
        ("Matched Proxy Glottocode Only (500 km)", df_matched_2[df_matched_2["Is_Proxy"]], 500.0),
        ("Matched 10+ Songs (n=44, 500 km)", df_matched_10, 500.0),
        ("Matched SCCS Sample (n=21, 500 km)", df_matched_sccs, 500.0),
    ]

    cat_rows = [r for lbl, sub, km in cat_specs if (r := audit_categorical(sub, lbl, km)) is not None]
    for reg_name, reg_df in df_matched_2.groupby("Region_Clean"):
        if len(reg_df) >= 6:
            r = audit_categorical(reg_df, f"Matched Region: {reg_name} (500 km)", 500.0)
            if r is not None:
                cat_rows.append(r)

    cat_summary = pd.DataFrame(cat_rows)
    cat_summary.to_csv("results/categorical_tsi_audit.csv", index=False)
    print(cat_summary.to_string(index=False))

    # -----------------------------------------------------------------------
    # Part B: Global Language Phylogeny (EDGE6635 Pruned Tree) Audit
    # -----------------------------------------------------------------------
    print("\nPart B: Global Language Phylogeny (EDGE6635 Pruned Tree) Audit")
    print("-" * 82)

    base_body, tree_tips = extract_nexus_tree_to_newick(
        "data/pruned_edgetree.tree", "results/pruned_edgetree_base.nwk"
    )
    print(f"Extracted {len(tree_tips)} unique Glottocode tips from pruned_edgetree.tree.")

    def audit_phylo(sub_df, label, tag, spatial_km=500.0):
        sub = (
            sub_df[sub_df["Phylo_Glottocode"].isin(tree_tips)]
            .dropna(subset=["Latitude", "Longitude"])
            .copy()
        )
        if len(sub) < 4:
            return None
        sub_nwk = os.path.join("results", f"edge_sub_{tag}.nwk")
        bind_societies_to_glottocode_tree(base_body, sub, sub_nwk)
        res = calculate_densities(
            data=sub,
            id_col="TreeTip",
            coord_cols=["Latitude", "Longitude"],
            spatial_cats="Region_Clean",
            spatial_km=spatial_km,
            tree=sub_nwk,
            verbose=False,
        )
        tsi = res["topology_stability_index"]
        gamma = res["critical_horizon"]
        return {
            "Dataset / Subset": label,
            "n_soc": len(sub),
            "n_tips": sub["Phylo_Glottocode"].nunique(),
            "Families": sub["Family_Clean"].nunique(),
            "Spatial_km": spatial_km,
            "TSI": round(tsi, 6),
            "Gamma": round(gamma, 6),
            "TSI_to_Gamma": round(tsi / gamma, 2) if gamma > 0 else np.nan,
            "Spatial_Comp": res["spatial_components"],
            "Struct_Comp": res["structural_components"],
            "Spatial_P_iso": round(res["spatial_metrics"]["P_isolated"], 4),
            "Struct_P_iso": round(res["structural_metrics"]["P_isolated"], 4),
            "Status": "PASS" if tsi >= gamma else "ALERT",
        }

    phylo_specs = [
        ("Phylo: All GJB Societies on Tree (500 km)", soc_df, "all_500", 500.0),
        ("Phylo: 2+ Songs on Tree (500 km)", df_2songs, "2songs_500", 500.0),
        ("Phylo: Matched Global 2+ Songs (500 km)", df_matched_2, "matched2_500", 500.0),
        ("Phylo: Matched Global 2+ Songs (1000 km)", df_matched_2, "matched2_1000", 1000.0),
        ("Phylo: Matched Direct Glottocodes Only (500 km)", df_matched_2[~df_matched_2["Is_Proxy"]], "direct_500", 500.0),
        ("Phylo: Matched 10+ Songs (500 km)", df_matched_10, "matched10_500", 500.0),
        ("Phylo: Matched SCCS Sample (500 km)", df_matched_sccs, "sccs_500", 500.0),
    ]

    phylo_rows = [r for lbl, sub, tag, km in phylo_specs if (r := audit_phylo(sub, lbl, tag, km)) is not None]
    for reg_name, reg_df in df_matched_2.groupby("Region_Clean"):
        if len(reg_df) >= 6:
            slug = re.sub(r"[^a-z0-9]+", "_", reg_name.lower())
            r = audit_phylo(reg_df, f"Phylo Matched Region: {reg_name} (500 km)", f"reg_{slug}", 500.0)
            if r is not None:
                phylo_rows.append(r)

    phylo_summary = pd.DataFrame(phylo_rows)
    phylo_summary.to_csv("results/phylo_tsi_audit.csv", index=False)
    print(phylo_summary.to_string(index=False))
