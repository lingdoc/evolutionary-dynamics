"""
passmore_jordan_2020/01_run_tsi_audit.py - runs the TSI audit on Passmore & Jordan (2020).
"""
import os
import re
import pandas as pd
from pytstability import calculate_densities

REPO = "."
ANC_DIR = os.path.join(REPO, "data", "anc-state")
os.makedirs("results", exist_ok=True)


def extract_nexus_tree_to_newick(bttrees_path, out_nwk, prefix=""):
    """
    Extracts the first tree from a BayesTraits or R/ape NEXUS .bttrees file
    (single-line or multi-line), resolves Translate IDs, and writes Newick.
    """
    with open(bttrees_path, "r", encoding="utf-8", errors="replace") as fh:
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

    # Match single- or multi-line NEXUS TREE statements up to `;`
    tree_m = re.search(
        r"\btree\b[^=;]*=\s*([^;]+);",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if tree_m:
        raw_tree = tree_m.group(1)
        start = raw_tree.find("(")
        if start == -1:
            raise ValueError(f"Malformed TREE statement in {bttrees_path}")
        body = raw_tree[start:]
    else:
        raw_line = next(
            (ln.strip() for ln in text.splitlines() if ln.strip().startswith("(") and ";" in ln),
            None,
        )
        if not raw_line:
            preview = "\n".join(text.splitlines()[:8])
            raise ValueError(f"No tree found in {bttrees_path}. First lines:\n{preview}")
        body = raw_line.split(";", 1)[0]

    # Remove inline NEXUS comments and collapse line breaks/whitespace
    body = re.sub(r"\[[^\]]*\]", "", body)
    body = re.sub(r"\s+", "", body)

    def replace_tip(match):
        lead, raw_id, colon = match.group(1), match.group(2), match.group(3)
        name = translate.get(raw_id, raw_id)
        clean = re.sub(r"[^A-Za-z0-9_]", "_", name)
        return f"{lead}{prefix}{clean}{colon}"

    body = re.sub(r"([\(,])([^\s:\(\),]+)(:)", replace_tip, body)
    nwk = f"{body};"
    with open(out_nwk, "w", encoding="utf-8") as fh:
        fh.write(nwk)
    return body


def detect_coord_and_id_cols(df):
    """Finds ID, latitude, and longitude columns regardless of header casing."""
    cols_low = {c.lower().strip(): c for c in df.columns}
    lat_col = next(cols_low[k] for k in cols_low if "lat" in k)
    lon_col = next(cols_low[k] for k in cols_low if "lon" in k or "lng" in k)
    id_col = next(
        (
            cols_low[k]
            for k in cols_low
            if k in ("name_on_tree_tip", "taxa", "taxon", "language", "society", "name", "id", "tip")
        ),
        df.columns[0],
    )
    return id_col, lat_col, lon_col


if __name__ == "__main__":
    families = [
        ("austronesian", "AN_"),
        ("bantu", "BT_"),
        ("utoaztecan", "UA_"),
    ]

    rows = []
    combined_dfs = []
    combined_bodies = []

    for fam, prefix in families:
        loc_path = os.path.join(ANC_DIR, f"{fam}_locations.csv")
        tree_path = os.path.join(ANC_DIR, f"{fam}.bttrees")
        out_nwk = os.path.join("results", f"{fam}_tree1.nwk")

        body = extract_nexus_tree_to_newick(tree_path, out_nwk, prefix=prefix)
        combined_bodies.append(body)

        df = pd.read_csv(loc_path)
        id_col, lat_col, lon_col = detect_coord_and_id_cols(df)

        work = pd.DataFrame({
            "TreeTip": df[id_col].astype(str).str.strip().apply(
                lambda x: prefix + re.sub(r"[^A-Za-z0-9_]", "_", x)
            ),
            "Latitude": pd.to_numeric(df[lat_col], errors="coerce"),
            "Longitude": pd.to_numeric(df[lon_col], errors="coerce"),
            "MacroFamily": fam,
        }).dropna(subset=["Latitude", "Longitude"]).drop_duplicates(subset=["TreeTip"])

        combined_dfs.append(work)

        res = calculate_densities(
            data=work,
            id_col="TreeTip",
            tree=out_nwk,
            coord_cols=["Latitude", "Longitude"],
            spatial_cats="MacroFamily",
            spatial_km=1000.0,
            verbose=False,
        )
        rows.append({
            "Dataset": f"Passmore & Jordan 2020 ({fam})",
            "N_Societies": len(work),
            "Spatial_Comp": res["spatial_components"],
            "Struct_Comp": res["structural_components"],
            "TSI": res["topological_stability_index"],
            "Danger_Horizon": res["critical_horizon"],
        })

    # Combined 3-family forest (mirrors the 3 disconnected macro-families)
    pooled_df = pd.concat(combined_dfs, ignore_index=True)
    pooled_nwk = os.path.join("results", "passmore_3family_forest.nwk")
    with open(pooled_nwk, "w", encoding="utf-8") as fh:
        fh.write(f"({','.join(combined_bodies)})UnlinkedRoot;")

    r_pool = calculate_densities(
        data=pooled_df,
        id_col="TreeTip",
        tree=pooled_nwk,
        coord_cols=["Latitude", "Longitude"],
        spatial_cats="MacroFamily",
        spatial_km=1000.0,
        verbose=False,
    )
    rows.append({
        "Dataset": "Passmore & Jordan 2020 (3-Family Forest)",
        "N_Societies": len(pooled_df),
        "Spatial_Comp": r_pool["spatial_components"],
        "Struct_Comp": r_pool["structural_components"],
        "TSI": r_pool["topological_stability_index"],
        "Danger_Horizon": r_pool["critical_horizon"],
    })

    summary = pd.DataFrame(rows)
    summary["Ratio_TSI_Gamma"] = summary["TSI"] / summary["Danger_Horizon"]
    summary.to_csv("results/passmore_tsi_audit_summary.csv", index=False)
    print(summary.to_string(index=False))
