"""
blasi_et_al_2019/01_run_tsi_audit.py - does the actual TSI audit with the original datasets.
"""
import os
import tempfile
import numpy as np
import pandas as pd
from tqdm import tqdm
from pytstability import calculate_densities

os.makedirs("results", exist_ok=True)

# Part A: Global Cross-Family dataset (Blasi et al. 2019 / Tarasov & Uyeda)
print()
print("Part A: Global Cross-Family Topological Stability Audit")
print("-" * 78)

# first get the data
wdf_raw = pd.read_csv("data/data_labiodentals_worldwide.csv", sep=";")
wdf_raw = wdf_raw.dropna(subset=["Glottocode", "Latitude", "Longitude"]).copy()
wdf_raw["Family_Clean"] = wdf_raw["Family"].fillna("Isolate").astype(str).str.strip()

# then deduplicate
wdf_lang = (
    wdf_raw.sort_values(by=["Subsistence.TOM", "Subsistence.AUTOTYP", "Labiodentals"], ascending=[True, True, False])
    .drop_duplicates(subset=["Glottocode"], keep="first")
    .copy()
)

print(f"Loaded {len(wdf_raw)} inventory rows -> {len(wdf_lang)} unique Glottocode languages.")

def audit_global_subset(sub_df, label, spatial_km=500.0):
    """
    Gets all coded languages and assesses TSI.
    `sub_df`            : the dataframe to assess
    `label`             : the label of the dataset
    `spatial_km`        : the radius for identifying proximity
    """
    res = calculate_densities(
        data=sub_df,
        id_col="Glottocode",
        coord_cols=["Latitude", "Longitude"],
        spatial_cats="Area",
        spatial_km=spatial_km,
        struct_cats="Family_Clean",
        verbose=False
    )
    tsi = res["topological_stability_index"]
    gamma = res["critical_horizon"]
    return {
        "Dataset / Subset": label,
        "n": len(sub_df),
        "Families": sub_df["Family_Clean"].nunique(),
        "Labiodental_%": round(100.0 * sub_df["has.labiodentals"].astype(bool).mean(), 1),
        "TSI": round(tsi, 6),
        "Gamma": round(gamma, 6),
        "TSI_to_Gamma": round(tsi / gamma, 2) if gamma > 0 else np.nan,
        "Spatial_Comp": res["spatial_components"],
        "Struct_Comp": res["structural_components"],
        "Spatial_P_iso": round(res["spatial_metrics"]["P_isolated"], 4),
        "Struct_P_iso": round(res["structural_metrics"]["P_isolated"], 4),
        "Status": "PASS" if tsi >= gamma else "ALERT"
    }

# these are the different groupings we want to audit
global_subsets = [
    ("Global Unique Languages (500 km)", wdf_lang, 500.0),
    ("Global Unique Languages (1000 km)", wdf_lang, 1000.0),
    ("TOM: Agriculturalists / Food Producers (AGR)", wdf_lang[wdf_lang["Subsistence.TOM"] == "AGR"], 500.0),
    ("TOM: Hunter-Gatherers (HG)", wdf_lang[wdf_lang["Subsistence.TOM"] == "HG"], 500.0),
    ("AUTOTYP: Agriculturalists (AGR)", wdf_lang[wdf_lang["Subsistence.AUTOTYP"] == "AGR"], 500.0),
    ("AUTOTYP: Hunter-Gatherers (HG)", wdf_lang[wdf_lang["Subsistence.AUTOTYP"] == "HG"], 500.0),
    ("Labiodentals Present (TRUE)", wdf_lang[wdf_lang["has.labiodentals"] == True], 500.0),
    ("Labiodentals Absent (FALSE)", wdf_lang[wdf_lang["has.labiodentals"] == False], 500.0),
]

global_rows = [audit_global_subset(sub, lbl, km) for lbl, sub, km in global_subsets]

# also check language areas
for area_name, area_df in wdf_lang.groupby("Area"):
    if len(area_df) >= 10:
        global_rows.append(audit_global_subset(area_df, f"Area: {area_name}", 500.0))

# write the results
global_summary_df = pd.DataFrame(global_rows)
global_summary_df.to_csv("results/global_tsi_audit.csv", index=False)
print(global_summary_df.to_string(index=False))

# Part B: Indo-European Diachronic Phylogenetic Audit (n = 52)
print()
print("Part B: Indo-European Diachronic Phylogenetic Audit (Tree B vs. Tree C, n = 52)")
print("-" * 78)

# first get the data
ie_df = pd.read_csv("data/ie_labiodental_data_d.csv")
ie_df["glottocode_clean"] = ie_df["glottocode"].fillna("").astype(str).str.strip()
ie_df["tree_tip_id"] = ie_df["language"].str.strip() + "<" + ie_df["glottocode_clean"] + ">"

# check the phonological patterns
sound_cols = ["bh", "p", "w", "m", "gw", "gwh", "kw", "dh", "ky", "b"]
ie_df["labiodental_Y_count"] = (ie_df[sound_cols] == "Y").sum(axis=1)
ie_df["has_labiodental"] = (ie_df["labiodental_Y_count"] > 0).astype(int)

# use these coordinates/regions if the glottocode isn't tagged with lat/long
fallback_coords = {
    "Albanian": (41.3, 19.8, "Eurasia"), "Luwian": (37.5, 34.5, "Eurasia"),
    "Hittite": (40.0, 34.6, "Eurasia"), "Classical_Armenian": (40.1, 44.5, "Eurasia"),
    "Modern_Armenian": (40.2, 44.5, "Eurasia"), "Latvian": (56.9, 24.1, "Eurasia"),
    "Modern_Lithuanian": (54.9, 23.9, "Eurasia"), "Old_Breton": (48.1, -2.8, "Eurasia"),
    "Modern_Breton": (48.0, -3.5, "Eurasia"), "Modern_Irish": (53.3, -8.0, "Eurasia"),
    "Old_Welsh": (52.3, -3.8, "Eurasia"), "Old_Irish": (53.4, -7.5, "Eurasia"),
    "Modern_Welsh": (52.4, -3.9, "Eurasia"), "Afrikaans": (-33.9, 18.4, "Africa"),
    "Swiss_German": (47.4, 8.5, "Eurasia"), "Modern_English": (51.5, -0.1, "Eurasia"),
    "Gothic": (45.0, 25.0, "Eurasia"), "Icelandic": (64.1, -21.9, "Eurasia"),
    "Old_High_German": (49.8, 9.9, "Eurasia"), "Old_English": (51.1, -1.3, "Eurasia"),
    "Old_Norse": (60.4, 5.3, "Eurasia"), "Old_Saxon": (52.4, 9.7, "Eurasia"),
    "Swedish": (59.3, 18.1, "Eurasia"), "Ancient_Greek": (38.0, 23.7, "Eurasia"),
    "Modern_Greek": (38.0, 23.7, "Eurasia"), "Hindi": (28.6, 77.2, "Eurasia"),
    "Kashmiri": (34.1, 74.8, "Eurasia"), "Maithili": (26.1, 85.9, "Eurasia"),
    "Marathi": (19.1, 72.9, "Eurasia"), "Nepali": (27.7, 85.3, "Eurasia"),
    "Oriya": (20.3, 85.8, "Eurasia"), "Singhalese": (7.3, 80.6, "Eurasia"),
    "Vedic_Sanskrit": (30.5, 75.5, "Eurasia"), "Romani": (44.4, 26.1, "Eurasia"),
    "Pali": (25.2, 85.0, "Eurasia"), "Avestan": (36.5, 59.5, "Eurasia"),
    "Middle_Persian": (29.6, 52.5, "Eurasia"), "Modern_Persian": (35.7, 51.4, "Eurasia"),
    "Ossetic": (43.0, 44.7, "Eurasia"), "Pashto": (34.5, 69.2, "Eurasia"),
    "Baluchi": (28.5, 64.0, "Eurasia"), "Sardinian": (40.1, 9.0, "Eurasia"),
    "Spanish": (40.4, -3.7, "Eurasia"), "French": (48.9, 2.3, "Eurasia"),
    "Italian": (43.8, 11.2, "Eurasia"), "Latin": (41.9, 12.5, "Eurasia"),
    "Romanian": (44.4, 26.1, "Eurasia"), "Bulgarian": (42.7, 23.3, "Eurasia"),
    "Old_Church_Slavic": (42.0, 24.7, "Eurasia"), "Russian": (55.8, 37.6, "Eurasia"),
    "Upper_Sorbian": (51.2, 14.4, "Eurasia"), "Tocharian_B": (41.7, 83.0, "Eurasia"),
}

ie_df["Latitude"] = ie_df["language"].map(lambda x: fallback_coords[x][0])
ie_df["Longitude"] = ie_df["language"].map(lambda x: fallback_coords[x][1])
ie_df["Macroarea"] = ie_df["language"].map(lambda x: fallback_coords[x][2])

# get the Glottolog info
for gl_path in ["Glottolog_Languages.csv", "../Glottolog_Languages.csv", "data/Glottolog_Languages.csv"]:
    if os.path.exists(gl_path):
        gl = pd.read_csv(gl_path).dropna(subset=["Latitude", "Longitude"])
        gl_map = gl.set_index("Glottocode")[["Latitude", "Longitude", "Macroarea"]].to_dict("index")
        for idx, row in ie_df.iterrows():
            gc = row["glottocode_clean"]
            if gc in gl_map:
                ie_df.at[idx, "Latitude"] = float(gl_map[gc]["Latitude"])
                ie_df.at[idx, "Longitude"] = float(gl_map[gc]["Longitude"])
                if pd.notna(gl_map[gc]["Macroarea"]):
                    ie_df.at[idx, "Macroarea"] = gl_map[gc]["Macroarea"]
        break

# get the calibrated trees
with open("data/indoeuropean-B.tre", "r") as f:
    trees_B = [line.strip() for line in f if line.strip()]
with open("data/indoeuropean-C.tre", "r") as f:
    trees_C = [line.strip() for line in f if line.strip()]

def eval_ie_tree(sub_df, newick_str, spatial_km=1000.0, use_spatial=True):
    """
    Evaluate the TSI of IE languages based on a calibrated tree.
    `sub_df`            : the IE language dataframe
    `newick_str`        : full Newick tree string from the posterior sample
    `spatial_km`        : the distance for grouping languages
    `use_spatial`       : whether to use spatial distance when calculating TSI
    """
    with tempfile.NamedTemporaryFile(mode="w", suffix=".nwk", delete=True, encoding="utf-8") as tmp:
        tmp.write(newick_str + "\n")
        tmp.flush()
        kwargs = dict(
            data=sub_df,
            id_col="tree_tip_id",
            tree=tmp.name,
            tree_type="adaptive",
            struct_depth="auto",
            verbose=False
        )
        if use_spatial:
            kwargs["coord_cols"] = ["Latitude", "Longitude"]
            kwargs["spatial_cats"] = "Macroarea"
            kwargs["spatial_km"] = spatial_km
        return calculate_densities(**kwargs)

# calculate TSI for IE using both trees
post_records = []
for tree_label, tree_list in [("Tree_B", trees_B), ("Tree_C", trees_C)]:
    sample_idx = np.linspace(0, len(tree_list) - 1, min(100, len(tree_list)), dtype=int)
    for idx in tqdm(sample_idx, desc=f"Auditing IE {tree_label}"):
        r = eval_ie_tree(ie_df, tree_list[idx], spatial_km=1000.0, use_spatial=True)
        post_records.append({
            "Tree_Set": tree_label,
            "tree_index": int(idx),
            "TSI": r["topological_stability_index"],
            "Gamma": r["critical_horizon"],
            "Spatial_Comp": r["spatial_components"],
            "Struct_Comp": r["structural_components"],
            "Alert": r["topological_stability_index"] < r["critical_horizon"]
        })

post_df = pd.DataFrame(post_records)
post_df.to_csv("results/ie_posterior_tsi_audit.csv", index=False)

ie_subsets = [
    ("IE Full Sample (Joint 1000 km)", ie_df, True),
    ("IE Full Sample (Tree Only)", ie_df, False),
    ("IE Alive Languages (n=33)", ie_df[ie_df["status"] == "alive"], True),
    ("IE Extinct / Historical (n=19)", ie_df[ie_df["status"] == "extinct"], True),
    ("IE Labiodental Present (Y >= 1)", ie_df[ie_df["has_labiodental"] == 1], True),
    ("IE Labiodental Absent (Y = 0)", ie_df[ie_df["has_labiodental"] == 0], True),
]

ie_sub_rows = []
for lbl, sub, sp in ie_subsets:
    r = eval_ie_tree(sub, trees_B[0], spatial_km=1000.0, use_spatial=sp)
    tsi = r["topological_stability_index"]
    gamma = r["critical_horizon"]
    ie_sub_rows.append({
        "Subset": lbl,
        "n": len(sub),
        "TSI": round(tsi, 6),
        "Gamma": round(gamma, 6),
        "Spatial_Comp": r["spatial_components"],
        "Struct_Comp": r["structural_components"],
        "Struct_P_iso": round(r["structural_metrics"]["P_isolated"], 4),
        "Status": "PASS" if tsi >= gamma else "ALERT"
    })

# save results
ie_sub_df = pd.DataFrame(ie_sub_rows)
ie_sub_df.to_csv("results/ie_subgraph_tsi_audit.csv", index=False)
print("\n" + ie_sub_df.to_string(index=False))
