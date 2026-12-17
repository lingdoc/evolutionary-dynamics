"""
whitehouse_et_al_2023/01_run_tsi_audit.py - does the actual TSI audit with the original datasets.
"""
import os
import re
import numpy as np
import pandas as pd
import pyreadr
from pytstability import calculate_densities

os.makedirs("results", exist_ok=True)

def build_multitier_glottolog_tree(glotto_csv, pol_df, out_tree):
    """
    Builds a tree that matches cultural polities with linguistic lineages.
    `glotto_csv`        : the file containing Glottolog language codes
    `pol_df`            : the dataframe containing polities
    `out_tree`          : the new tree that will contain the matched phylogenies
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
    # the dict of polities and their Glottocodes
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

    def get_lineage(gid):
        """
        Gets the actual lineage and builds a relationship given the Glottolog id and Family info
        """
        info = id_to_row.get(gid)
        if not info:
            return [(gid, 1.0)]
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

    # set our storage dicts and get the correspondences with their branch lengths
    trie, branch_lengths = {}, {}
    for _, r in pol_df.drop_duplicates(subset=["TreeTip"]).iterrows():
        pid = r["TreeTip"]
        lang_low = str(r.get("Language", "")).strip().lower()
        fam_low = str(r.get("Family", "")).strip().lower()
        genus_low = str(r.get("Genus", "")).strip().lower()
        gid = bridge.get(lang_low) or name_to_id.get(lang_low) or (name_to_id.get(fam_low) if fam_low in name_to_id else None)
        if gid and gid in id_to_row:
            path = get_lineage(gid)
        else:
            fl = "SeshatFam_" + re.sub(r"[^A-Za-z0-9_]", "_", fam_low if fam_low not in ["", "nan", "unknown"] else f"Unk_{pid}")
            gl = "SeshatGen_" + re.sub(r"[^A-Za-z0-9_]", "_", genus_low if genus_low not in ["", "nan", "unknown"] else f"Unk_{pid}")
            path = [(fl, 3.5), (gl, 1.5)]
        path.append((pid, 0.25))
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

def build_ie_calibrated_tree(ie_tree_path, glotto_csv, pol_df, out_tree):
    """
    Builds a tree that matches cultural polities with linguistic lineages, using a calibrated input tree.
    `ie_tree_path`      : the calibrated Newick tree file
    `glotto_csv`        : the file containing Glottolog language codes
    `pol_df`            : the dataframe containing polities
    `out_tree`          : the new tree that will contain the matched phylogenies
    """
    with open(ie_tree_path, "r", encoding="utf-8") as fh:
        nwk = fh.read().strip()
    raw_tips = re.findall(r"([A-Za-z0-9_<>-]+):[0-9.eE+-]+", nwk)
    glotto_to_tip, name_to_tip = {}, {}
    for tip in raw_tips:
        m = re.search(r"<([a-z0-9]{8})>", tip)
        if m:
            glotto_to_tip[m.group(1)] = tip
            name_to_tip[re.sub(r"<[a-z0-9]{8}>", "", tip).replace("_", " ").strip().lower()] = tip

    gdf = pd.read_csv(glotto_csv, low_memory=False)
    name_to_gcode = {}
    for _, r in gdf.iterrows():
        nm, gc = str(r["Name"]).strip().lower(), str(r["Glottocode"]).strip().lower()
        if nm and gc and nm not in name_to_gcode:
            name_to_gcode[nm] = gc
    # the dict of polities and their Glottocodes for Indo-European
    ie_bridge = {
        "latin": "lati1261", "ancient greek": "anci1242", "greek": "mode1248",
        "sanskrit": "sans1269", "vedic sanskrit": "sans1269", "old persian": "oldp1254",
        "middle persian": "pahl1241", "persian": "west2369", "avestan": "aves1237",
        "hittite": "hitt1242", "luwian": "hier1240", "old norse": "oldn1244",
        "old french": "oldf1239", "french": "stan1290", "hindi": "hind1269",
        "bengali": "beng1280", "marathi": "mara1378", "punjabi": "panj1256",
        "nepali": "nepa1254", "sinhala": "sinh1246", "pashto": "nort2646",
        "sogdian": "sogd1245", "bactrian": "bact1239", "tocharian": "toch1238",
        "armenian": "clas1249", "phrygian": "phry1239",
    }

    # get the polities and their tree tips
    tip_to_pols, matched = {}, []
    for _, r in pol_df.drop_duplicates(subset=["TreeTip"]).iterrows():
        pid = r["TreeTip"]
        lang_low = str(r.get("Language", "")).strip().lower()
        gcode = ie_bridge.get(lang_low) or name_to_gcode.get(lang_low)
        mtip = glotto_to_tip.get(gcode) or name_to_tip.get(lang_low)
        if not mtip and len(lang_low) >= 4:
            mtip = next((vt for kn, vt in name_to_tip.items() if lang_low in kn or kn in lang_low), None)
        if mtip:
            tip_to_pols.setdefault(mtip, []).append(pid)
            matched.append(r.to_dict())

    mod = nwk
    for orig_tip, ptips in tip_to_pols.items():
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

if __name__ == "__main__":
    msp = pyreadr.read_r("data/MSP_TableData.Rdata") # the MSP data
    pv = pyreadr.read_r("data/PolsVars.Rdata") # the Polities data
    aggr = msp["AggrDat"].copy()
    polities = pv["polities"].copy()
    ngas = pv["NGAs"].copy()

    polities["PolID_clean"] = polities["PolID"].astype(str).str.strip()
    polities["NGA_clean"] = polities["NGA"].astype(str).str.strip()
    ngas["NGA_clean"] = ngas["NGA"].astype(str).str.strip()

    aggr_mhg = aggr[aggr["MHG"].notna() & (aggr["MHG_approv"] == 1)].copy()
    valid_pols = set(aggr_mhg["PolID"].astype(str).str.strip())

    pol_sub = polities[polities["PolID_clean"].isin(valid_pols)].drop_duplicates(subset=["PolID_clean"]).copy()
    pol_sub["TreeTip"] = pol_sub["PolID_clean"].apply(lambda x: re.sub(r"[^A-Za-z0-9_]", "_", x))
    pol_sub["World Region"] = pol_sub["World.Region"].fillna("Unknown").astype(str).str.strip()
    pol_sub = pd.merge(pol_sub, ngas[["NGA_clean", "Latitude", "Longitude"]], on="NGA_clean", how="left")

    rows = []

    # 1. Global Glottolog Family_ID Tree Audit (N = 292 polities)
    gtree = build_multitier_glottolog_tree("data/Glottolog_Languages.csv", pol_sub, "results/seshat_global_glottolog.nwk")
    r_glob = calculate_densities(
        data=pol_sub, id_col="TreeTip", tree=gtree,
        coord_cols=["Latitude", "Longitude"], spatial_cats="World Region", spatial_km=1000.0, verbose=False
    )
    rows.append({
        "Dataset": "Whitehouse 2023 (Global Glottolog Tree)",
        "N_Polities": len(pol_sub),
        "Spatial_Comp": r_glob["spatial_components"],
        "Struct_Comp": r_glob["structural_components"],
        "TSI": r_glob["topological_stability_index"],
        "Danger_Horizon": r_glob["critical_horizon"],
    })

    # 2. Calibrated Indo-European Bayesian Tree Audit (N = 71 polities)
    ietree, ie_df = build_ie_calibrated_tree(
        "data/indoeuropean-C.tre", "data/Glottolog_Languages.csv", pol_sub, "results/seshat_ie_calibrated.nwk"
    )
    r_ie = calculate_densities(
        data=ie_df, id_col="TreeTip", tree=ietree,
        coord_cols=["Latitude", "Longitude"], spatial_cats="World Region", spatial_km=1000.0, verbose=False
    )
    rows.append({
        "Dataset": "Whitehouse 2023 (IE Calibrated Tree)",
        "N_Polities": len(ie_df),
        "Spatial_Comp": r_ie["spatial_components"],
        "Struct_Comp": r_ie["structural_components"],
        "TSI": r_ie["topological_stability_index"],
        "Danger_Horizon": r_ie["critical_horizon"],
    })

    summary = pd.DataFrame(rows)
    summary["Ratio_TSI_Gamma"] = summary["TSI"] / summary["Danger_Horizon"]
    summary.to_csv("results/global_tree_audit_summary.csv", index=False)
    print(summary.to_string(index=False))
