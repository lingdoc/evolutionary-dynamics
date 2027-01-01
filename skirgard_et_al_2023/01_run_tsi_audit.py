"""
01_run_tsi_audit.py - Topological Stability Index (TSI) audit of Skirgård et al. (2023)
comparing Glottolog v4.4 vs. Glottolog v5.4 categorical families and the EDGE6635 supertree
vs. the time-calibrated Bouckaert (2026) global MCC phylogeny across 1,404 Grambank languages.
"""
import os
import re
import numpy as np
import pandas as pd
from pytstability import calculate_densities

os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)

Y_df = pd.read_csv("data/Y_aligned.tsv", sep="\t", index_col=0)
meta_df = pd.read_csv("data/languages_meta.tsv", sep="\t")
meta_df["na_prop_cropped"] = Y_df.loc[meta_df["Language_level_ID"]].isna().mean(axis=1).values

# Merge updated Glottolog v5.4 family & macroarea classifications
if os.path.exists("data/glottolog_v5.4_languages.csv"):
    g54 = pd.read_csv("data/glottolog_v5.4_languages.csv", low_memory=False)
    g54_fam_map = g54.set_index("ID")["Name"].to_dict()
    g54_sub = g54.set_index("ID")

    fam_v54, macro_v54 = [], []
    for gid in meta_df["Language_level_ID"]:
        if gid in g54_sub.index:
            row = g54_sub.loc[gid]
            fid = row["Family_ID"] if pd.notna(row["Family_ID"]) and str(row["Family_ID"]).strip() else ""
            fam_v54.append(g54_fam_map.get(fid, "Isolate") if fid else "Isolate")
            macro_v54.append(str(row["Macroarea"]).strip() if pd.notna(row["Macroarea"]) else "Unknown")
        else:
            fam_v54.append(meta_df.loc[meta_df["Language_level_ID"] == gid, "Family_Clean"].values[0])
            macro_v54.append(meta_df.loc[meta_df["Language_level_ID"] == gid, "Macroarea_Clean"].values[0])

    meta_df["Family_v54"] = [str(f).strip() if pd.notna(f) else "Isolate" for f in fam_v54]
    meta_df["Macroarea_v54"] = macro_v54
    meta_df.to_csv("data/languages_meta.tsv", sep="\t", index=False)
else:
    meta_df["Family_v54"] = meta_df["Family_Clean"]
    meta_df["Macroarea_v54"] = meta_df["Macroarea_Clean"]

df_1404 = meta_df.copy()
df_complete = df_1404[df_1404["na_prop_cropped"] == 0.0].copy()

print(f"Glottolog v4.4 families: {df_1404['Family_Clean'].nunique()} | Glottolog v5.4 families: {df_1404['Family_v54'].nunique()}")

class Node:
    def __init__(self, name="", length=0.0, children=None):
        self.name = name
        self.length = length
        self.children = children if children is not None else []

def parse_newick(s):
    s = s.strip().rstrip(";")
    tokens = re.findall(r"\(|\)|,|:|[^\s(),:;]+", s)
    idx = 0
    def parse_subtree():
        nonlocal idx
        node = Node()
        if tokens[idx] == "(":
            idx += 1
            while True:
                node.children.append(parse_subtree())
                if tokens[idx] == ",":
                    idx += 1
                elif tokens[idx] == ")":
                    idx += 1
                    break
        if idx < len(tokens) and tokens[idx] not in (",", ")", ":"):
            node.name = tokens[idx]
            idx += 1
        if idx < len(tokens) and tokens[idx] == ":":
            idx += 1
            node.length = float(tokens[idx])
            idx += 1
        return node
    return parse_subtree()

def prune_nwk_node(node, keep_set, seen):
    if not node.children:
        if node.name in keep_set and node.name not in seen:
            seen.add(node.name)
            return Node(name=node.name, length=node.length)
        return None
    kept = [p for ch in node.children if (p := prune_nwk_node(ch, keep_set, seen)) is not None]
    if not kept:
        return None
    if len(kept) == 1:
        sole = kept[0]
        return Node(name=sole.name, length=sole.length + node.length, children=sole.children)
    return Node(name=node.name, length=node.length, children=kept)

def to_newick(node):
    if not node.children:
        return f"{node.name}:{node.length:.6f}"
    inner = ",".join(to_newick(ch) for ch in node.children)
    lbl = re.sub(r"[^A-Za-z0-9_]", "_", node.name) if node.name else ""
    return f"({inner}){lbl}:{node.length:.6f}"

def load_bouckaert_nexus(nexus_path):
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
    body = tree_m.group(1) if tree_m else text.split(";", 1)[0]
    body = body[body.find("("):]
    body = re.sub(r"\[[^\]]*\]", "", body)
    body = re.sub(r"\s+", "", body)

    def repl(m):
        lead, raw_id, colon = m.group(1), m.group(2), m.group(3)
        full_lbl = translate.get(raw_id, raw_id)
        gc_m = re.search(r"([a-z]{4}[0-9]{4})", full_lbl)
        clean_lbl = gc_m.group(1) if gc_m else re.sub(r"[^A-Za-z0-9_]", "_", full_lbl)
        return f"{lead}{clean_lbl}{colon}"

    body = re.sub(r"([\(,])([^\s:\(\),]+)(:)", repl, body)
    tips = set(re.findall(r"[\(,]([a-z]{4}[0-9]{4}):", body))
    return parse_newick(body + ";"), tips

with open("data/EDGE_pruned_1404.nwk") as fh:
    edge_root = parse_newick(fh.read())

b26_root, b26_tips = load_bouckaert_nexus("data/global_mcc.tree")
df_b26 = df_1404[df_1404["Language_level_ID"].isin(b26_tips)].copy()
print(f"Direct Bouckaert (2026) tip matches among 1,404 Grambank languages: {len(df_b26)}")

# Save pruned Bouckaert 2026 Newick for matched Grambank languages
seen_b26 = set()
b26_pruned = prune_nwk_node(b26_root, set(df_b26["Language_level_ID"]), seen_b26)
with open("data/Bouckaert2026_pruned.nwk", "w") as fh:
    fh.write(to_newick(b26_pruned) + ";")

def audit_categorical(sub_df, label, fam_col="Family_Clean", macro_col="Macroarea_Clean", spatial_km=500.0):
    sub = sub_df.dropna(subset=["Latitude", "Longitude"]).copy()
    if len(sub) < 4:
        return None
    res = calculate_densities(
        data=sub,
        id_col="Language_level_ID",
        coord_cols=["Latitude", "Longitude"],
        spatial_cats=macro_col,
        spatial_km=spatial_km,
        struct_cats=fam_col,
        verbose=False,
    )
    tsi, gamma = res["topology_stability_index"], res["critical_horizon"]
    return {
        "Dataset / Subset": label,
        "n": len(sub),
        "Families": sub[fam_col].nunique(),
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

def audit_phylo(sub_df, tree_root, label, tag, fam_col="Family_Clean", macro_col="Macroarea_Clean", spatial_km=500.0):
    sub = sub_df.dropna(subset=["Latitude", "Longitude"]).copy()
    if len(sub) < 4:
        return None
    sub_nwk = f"results/_tmp_tree_{tag}.nwk"
    seen = set()
    pruned = prune_nwk_node(tree_root, set(sub["Language_level_ID"]), seen)
    sub = sub[sub["Language_level_ID"].isin(seen)].copy()
    with open(sub_nwk, "w") as fh:
        fh.write(to_newick(pruned) + ";")
    res = calculate_densities(
        data=sub,
        id_col="Language_level_ID",
        coord_cols=["Latitude", "Longitude"],
        spatial_cats=macro_col,
        spatial_km=spatial_km,
        tree=sub_nwk,
        verbose=False,
    )
    os.remove(sub_nwk)
    tsi, gamma = res["topology_stability_index"], res["critical_horizon"]
    return {
        "Dataset / Subset": label,
        "n": len(sub),
        "Families": sub[fam_col].nunique(),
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
    ("Glottolog v4.4 Global (n=1404, 250 km)", df_1404, "Family_Clean", "Macroarea_Clean", 250.0),
    ("Glottolog v4.4 Global (n=1404, 500 km)", df_1404, "Family_Clean", "Macroarea_Clean", 500.0),
    ("Glottolog v4.4 Global (n=1404, 1000 km)", df_1404, "Family_Clean", "Macroarea_Clean", 1000.0),
    ("Glottolog v5.4 Global (n=1404, 500 km)", df_1404, "Family_v54", "Macroarea_v54", 500.0),
    ("Glottolog v5.4 Global (n=1404, 1000 km)", df_1404, "Family_v54", "Macroarea_v54", 1000.0),
    ("Complete-Case Only (0% NA, v5.4, 500 km)", df_complete, "Family_v54", "Macroarea_v54", 500.0),
]
cat_rows = [r for lbl, sub, fc, mc, km in cat_specs if (r := audit_categorical(sub, lbl, fc, mc, km)) is not None]
for area_name, area_df in df_1404.groupby("Macroarea_v54"):
    if len(area_df) >= 6:
        cat_rows.append(audit_categorical(area_df, f"Macroarea v5.4: {area_name} (500 km)", "Family_v54", "Macroarea_v54", 500.0))

cat_df = pd.DataFrame(cat_rows)
cat_df.to_csv("results/categorical_tsi_audit.csv", index=False)
print("\n=== PART A: CATEGORICAL FAMILY TSI AUDIT (Glottolog v4.4 vs. v5.4) ===")
print(cat_df.to_string(index=False))

phylo_specs = [
    ("EDGE6635 Global (n=1404, 500 km)", df_1404, edge_root, "e500", "Family_Clean", "Macroarea_Clean", 500.0),
    ("EDGE6635 Global (n=1404, 1000 km)", df_1404, edge_root, "e1000", "Family_Clean", "Macroarea_Clean", 1000.0),
    ("Bouckaert (2026) Global (500 km)", df_b26, b26_root, "b500", "Family_v54", "Macroarea_v54", 500.0),
    ("Bouckaert (2026) Global (1000 km)", df_b26, b26_root, "b1000", "Family_v54", "Macroarea_v54", 1000.0),
]
phylo_rows = [r for lbl, sub, tr, tag, fc, mc, km in phylo_specs if (r := audit_phylo(sub, tr, lbl, tag, fc, mc, km)) is not None]
for area_name, area_df in df_b26.groupby("Macroarea_v54"):
    if len(area_df) >= 6:
        slug = re.sub(r"[^a-z0-9]+", "_", area_name.lower())
        phylo_rows.append(audit_phylo(area_df, b26_root, f"Bouckaert (2026) Macroarea: {area_name} (500 km)", f"b_{slug}", "Family_v54", "Macroarea_v54", 500.0))

phylo_df = pd.DataFrame(phylo_rows)
phylo_df.to_csv("results/phylo_tsi_audit.csv", index=False)
print("\n=== PART B: PHYLOGENETIC TSI AUDIT (EDGE6635 vs. Bouckaert 2026) ===")
print(phylo_df.to_string(index=False))
