"""
jackson_et_al_2019/01_run_tsi_audit.py - runs the TSI audit on CLICS3 emotion colexification datasets.
"""
import os
import re
import numpy as np
import pandas as pd
from pytstability import calculate_densities

os.makedirs("results", exist_ok=True)

TWENTY_MODULAR_FAMILIES = {
    "Indo-European", "Austronesian", "Tai-Kadai", "Austroasiatic",
    "Sino-Tibetan", "Nakh-Daghestanian", "Pano-Tacanan", "Atlantic-Congo",
    "Uralic", "Afro-Asiatic", "Tupian", "Cariban", "Turkic", "Hmong-Mien",
    "Dravidian", "Tucanoan", "Arawakan", "Tungusic", "Matacoan",
    "Nuclear-Macro-Je",
}


def build_glottolog_lineage_tree(glotto_csv, lang_df, out_tree):
    """Builds a Newick lineage tree from Glottolog taxonomy for CLICS3 languages."""
    gdf = pd.read_csv(glotto_csv, low_memory=False)
    id_to_row = gdf.set_index("ID").to_dict("index")

    def get_lineage(gid, fallback_fam):
        info = id_to_row.get(gid)
        if not info:
            fam_clean = re.sub(r"[^A-Za-z0-9_]", "_", str(fallback_fam))
            return [(f"ClicsFam_{fam_clean}", 4.0)]
        lineage = []
        fam_id = str(info.get("Family_ID", "")).strip()
        lang_id = str(info.get("Language_ID", "")).strip()
        lvl = str(info.get("Level", "")).strip()
        if fam_id and fam_id != "nan" and fam_id != gid:
            fn = re.sub(r"[^A-Za-z0-9_]", "_", str(id_to_row.get(fam_id, {}).get("Name", fam_id)))
            lineage.append((f"Fam_{fn}_{fam_id}", 4.0))
        if lang_id and lang_id != "nan" and lang_id != gid and lang_id != fam_id:
            ln = re.sub(r"[^A-Za-z0-9_]", "_", str(id_to_row.get(lang_id, {}).get("Name", lang_id)))
            lineage.append((f"Lang_{ln}_{lang_id}", 1.5))
        tn = re.sub(r"[^A-Za-z0-9_]", "_", str(info.get("Name", gid)))
        bl = 0.5 if lvl == "dialect" else (1.5 if lvl == "language" else 3.0)
        lineage.append((f"Taxon_{tn}_{gid}", bl))
        return lineage

    trie, branch_lengths = {}, {}
    for _, r in lang_df.drop_duplicates(subset=["TreeTip"]).iterrows():
        tip = r["TreeTip"]
        gcode = str(r.get("Glottocode", "")).strip()
        path = get_lineage(gcode, r.get("Family", "Unknown"))
        path.append((tip, 0.25))
        node = trie
        for lbl, blen in path:
            branch_lengths[lbl] = blen
            node = node.setdefault(lbl, {})

    def serialize(d):
        return ",".join(
            f"{k}:{branch_lengths.get(k, 1.0)}" if not v else f"({serialize(v)}){k}:{branch_lengths.get(k, 1.0)}"
            for k, v in d.items()
        )

    with open(out_tree, "w", encoding="utf-8") as fh:
        fh.write(f"({serialize(trie)})WorldRoot;")
    return out_tree


def build_ie_calibrated_tree(ie_tree_path, lang_df, out_tree):
    """Maps CLICS3 Indo-European languages onto the calibrated Bayesian tree."""
    with open(ie_tree_path, "r", encoding="utf-8") as fh:
        nwk = fh.read().strip()
    raw_tips = re.findall(r"([A-Za-z0-9_<>-]+):[0-9.eE+-]+", nwk)
    glotto_to_tip, name_to_tip = {}, {}
    for tip in raw_tips:
        m = re.search(r"<([a-z0-9]{8})>", tip)
        if m:
            glotto_to_tip[m.group(1)] = tip
            name_to_tip[re.sub(r"<[a-z0-9]{8}>", "", tip).replace("_", " ").strip().lower()] = tip

    tip_to_langs, matched = {}, []
    for _, r in lang_df.drop_duplicates(subset=["TreeTip"]).iterrows():
        gcode = str(r.get("Glottocode", "")).strip().lower()
        lname = str(r.get("Name", "")).strip().lower()
        mtip = glotto_to_tip.get(gcode) or name_to_tip.get(lname)
        if mtip:
            tip_to_langs.setdefault(mtip, []).append(r["TreeTip"])
            matched.append(r.to_dict())

    mod = nwk
    for orig_tip, ptips in tip_to_langs.items():
        m = re.search(re.escape(orig_tip) + r":([0-9.eE+-]+)", mod)
        if m:
            blen = max(float(m.group(1)), 1.0)
            leaves = ",".join(f"{p}:1.0" for p in ptips)
            sc = orig_tip.replace("<", "_").replace(">", "")
            mod = mod[:m.start()] + f"({leaves}){sc}:{blen}" + mod[m.end():]
    mod = mod.replace("<", "_").replace(">", "")
    with open(out_tree, "w", encoding="utf-8") as fh:
        fh.write(mod)
    return out_tree, pd.DataFrame(matched)


def run_audit_block(label, sub_df, tree_path, spatial_km=500.0):
    res = calculate_densities(
        data=sub_df,
        id_col="TreeTip",
        tree=tree_path,
        tree_type="adaptive",
        struct_depth="auto",
        coord_cols=["Latitude", "Longitude"],
        spatial_cats="Macroarea",
        struct_cats="Family",
        spatial_km=spatial_km,
        verbose=False,
    )
    tsi = res["topological_stability_index"]
    gamma = res["critical_horizon"]
    return {
        "Dataset": label,
        "N_Languages": len(sub_df),
        "N_Families": sub_df["Family"].nunique(),
        "Spatial_Comp": res["spatial_components"],
        "Struct_Comp": res["structural_components"],
        "TSI": tsi,
        "Danger_Horizon": gamma,
        "Ratio_TSI_Gamma": tsi / gamma if gamma > 0 else np.nan,
        "Status": "PASS" if tsi > gamma else "ALERT",
    }


if __name__ == "__main__":
    lang_path = "data/languages_v2.csv"
    glotto_path = "data/Glottolog_Languages.csv"
    ie_tre_path = "data/indoeuropean-C.tre"

    raw_df = pd.read_csv(lang_path, low_memory=False)
    clean_df = raw_df.dropna(subset=["Glottocode", "Latitude", "Longitude"]).copy()
    clean_df["Glottocode"] = clean_df["Glottocode"].astype(str).str.strip()
    clean_df["Family"] = clean_df["Family"].fillna("Isolate_Unclassified").astype(str).str.strip()
    clean_df["Macroarea"] = clean_df["Macroarea"].fillna("Unknown").astype(str).str.strip()

    # Deduplicate to unique Glottocode languages (matching the N ≈ 2,474 spoken language sample)
    lang_df = clean_df.drop_duplicates(subset=["Glottocode"]).copy()
    lang_df["TreeTip"] = lang_df["Glottocode"].apply(lambda x: re.sub(r"[^A-Za-z0-9_]", "_", x))

    rows = []

    # 1. Global CLICS3 Sample (Unique Glottocodes)
    gtree = build_glottolog_lineage_tree(glotto_path, lang_df, "results/clics3_global_glottolog.nwk")
    rows.append(run_audit_block("Global CLICS3 (All Languages)", lang_df, gtree))

    # 2. Jackson et al. (2019) 20 Modular Families Pool
    mod20_df = lang_df[lang_df["Family"].isin(TWENTY_MODULAR_FAMILIES)].copy()
    mod20_tree = build_glottolog_lineage_tree(glotto_path, mod20_df, "results/clics3_20families_glottolog.nwk")
    rows.append(run_audit_block("20 Modular Families Pool", mod20_df, mod20_tree))

    # 3. Regional & Clade Subsets (Glottolog Lineage Tree)
    for cname, mask in [
        ("Eurasia Macroarea", lang_df["Macroarea"] == "Eurasia"),
        ("South America Macroarea", lang_df["Macroarea"] == "South America"),
        ("Indo-European (Glottolog)", lang_df["Family"] == "Indo-European"),
        ("Austronesian (Glottolog)", lang_df["Family"] == "Austronesian"),
        ("Sino-Tibetan (Glottolog)", lang_df["Family"] == "Sino-Tibetan"),
        ("Atlantic-Congo (Glottolog)", lang_df["Family"] == "Atlantic-Congo"),
    ]:
        sub = lang_df[mask].copy()
        if len(sub) >= 10:
            stree = build_glottolog_lineage_tree(glotto_path, sub, f"results/clics3_{re.sub(r'[^A-Za-z0-9]', '_', cname)}.nwk")
            rows.append(run_audit_block(cname, sub, stree))

    # 4. Indo-European Calibrated Bayesian Tree
    ie_sub = lang_df[lang_df["Family"] == "Indo-European"].copy()
    ie_tree, ie_matched = build_ie_calibrated_tree(ie_tre_path, ie_sub, "results/clics3_ie_calibrated.nwk")
    rows.append(run_audit_block("Indo-European (Bayesian Tree)", ie_matched, ie_tree))

    summary = pd.DataFrame(rows)
    summary.to_csv("results/jackson_2019_tsi_audit_summary.csv", index=False)
    print(summary.to_string(index=False))
