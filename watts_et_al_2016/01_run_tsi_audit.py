import json
import os
import difflib
import pandas as pd
from pytstability import calculate_densities
from tqdm import tqdm

CLDF_DIR = "data/phlorest-gray_et_al2009-958d17b/cldf"

# 1. Load CLDF tables and locate the actual summary tree file (NOT data.nex)
langs_df = pd.read_csv(os.path.join(CLDF_DIR, "languages.csv"))
trees_df = pd.read_csv(os.path.join(CLDF_DIR, "trees.csv"))
media_df = pd.read_csv(os.path.join(CLDF_DIR, "media.csv"))

summary_row = trees_df[trees_df["Tree_Type"] == "summary"].iloc[0]
media_row = media_df[media_df["ID"] == summary_row["Media_ID"]].iloc[0]
tree_file = media_row["Path_In_Zip"] if pd.notna(media_row.get("Path_In_Zip")) else media_row["Name"]
tree_path = os.path.join(CLDF_DIR, str(tree_file))

if not os.path.exists(tree_path) or tree_path.endswith("data.nex"):
    tree_candidates = [
        f for f in os.listdir(CLDF_DIR)
        if f.endswith((".trees", ".nwk", ".tre", ".nex")) and f != "data.nex"
    ]
    summary_candidates = [f for f in tree_candidates if "summary" in f.lower()]
    chosen = summary_candidates[0] if summary_candidates else tree_candidates[0]
    tree_path = os.path.join(CLDF_DIR, chosen)

print(f"Using verified tree file: {tree_path}")

# 2. Load Watts et al. (2016) CSV data and remap the 3 legacy ABVD codes
watts_df = pd.read_csv("data/watts_2016_data.csv")
watts_df["ABVD Code"] = watts_df["ABVD Code"].astype(str).str.strip()

legacy_id_map = {
    "261": "1119",  # Futuna (West) -> West Futuna
    "349": "175",   # Chuuk -> Chuukese
    "360": "154",   # Ngaju -> Ngaju
}
watts_df["abvd_id"] = watts_df["ABVD Code"].replace(legacy_id_map)

# 3. Parse ABVD JSON (using its complete Latitude/Longitude/Macroarea)
with open("data/abvd_languages.json", "r", encoding="utf-8") as f:
    geo = json.load(f)

abvd_rows = []
for feat in geo["features"]:
    lang = feat["properties"]["language"]
    abvd_rows.append({
        "abvd_id": str(lang["id"]),
        "abvd_name": lang["name"],
        "Glottocode": lang["glottocode"],
        "macroarea": lang["macroarea"],
        "latitude": float(lang["latitude"]),
        "longitude": float(lang["longitude"]),
    })
abvd_df = pd.DataFrame(abvd_rows).drop_duplicates(subset=["abvd_id"])

w_df = pd.merge(watts_df, abvd_df, on="abvd_id", how="inner")

# 4. Match each of the 93 cultures to its exact tip ID in cldf/languages.csv
matched_records = []
used_tip_ids = set()

for _, row in w_df.iterrows():
    candidates = langs_df[langs_df["Glottocode"] == row["Glottocode"]].copy()

    if candidates.empty:
        clean_target = "".join(ch.lower() for ch in row["abvd_name"] if ch.isalnum())
        langs_df["clean_name"] = langs_df["Name"].astype(str).apply(
            lambda s: "".join(ch.lower() for ch in s if ch.isalnum())
        )
        close_names = difflib.get_close_matches(clean_target, langs_df["clean_name"].tolist(), n=3, cutoff=0.6)
        candidates = langs_df[langs_df["clean_name"].isin(close_names)].copy()
        if candidates.empty:
            print(f"WARNING: Could not match {row['Culture']} (ABVD {row['ABVD Code']}, {row['abvd_name']})")
            continue

    candidates["name_sim"] = candidates["Name"].astype(str).apply(
        lambda n: difflib.SequenceMatcher(None, row["abvd_name"].lower(), n.lower()).ratio()
    )
    candidates = candidates.sort_values(by=["name_sim"], ascending=False)

    unused = candidates[~candidates["ID"].isin(used_tip_ids)]
    chosen_tip = unused.iloc[0] if not unused.empty else candidates.iloc[0]
    used_tip_ids.add(chosen_tip["ID"])

    rec = row.to_dict()
    rec["tree_tip_id"] = chosen_tip["ID"]
    rec["cldf_name"] = chosen_tip["Name"]
    matched_records.append(rec)

final_df = pd.DataFrame(matched_records)
print(f"Matched {len(final_df)} / {len(watts_df)} cultures to unique CLDF tree tip IDs.\n")


def run_audit(df_subset, spatial_km=1000.0, verbose=False):
    return calculate_densities(
        data=df_subset,
        id_col="tree_tip_id",
        tree=tree_path,
        tree_type="adaptive",
        struct_depth="auto",
        coord_cols=["latitude", "longitude"],
        spatial_cats="macroarea",
        spatial_km=spatial_km,
        verbose=verbose
    )


# ==============================================================================
# AUDIT 1: Baseline Full Dataset (n = 93, spatial_km = 1000.0)
# ==============================================================================
print("=" * 72)
print("AUDIT 1: BASELINE FULL DATASET (n = 93)")
print("=" * 72)
base_res = run_audit(final_df, spatial_km=1000.0, verbose=True)
print(f"\nTSI Score: {base_res['topological_stability_index']:.6f} | Gamma: {base_res['critical_horizon']:.6f}")

# ==============================================================================
# AUDIT 2: Spatial Distance Threshold Sweep (500 km to 2,500 km)
# ==============================================================================
print("\n" + "=" * 72)
print("AUDIT 2: SPATIAL DISTANCE SWEEP (500 km - 2,500 km)")
print("=" * 72)
sweep_rows = []
for km in [500.0, 750.0, 1000.0, 1500.0, 2000.0, 2500.0]:
    res = run_audit(final_df, spatial_km=km, verbose=False)
    sweep_rows.append({
        "spatial_km": km,
        "TSI": round(res["topological_stability_index"], 6),
        "Gamma": round(res["critical_horizon"], 6),
        "TSI_to_Gamma_Ratio": round(res["topological_stability_index"] / res["critical_horizon"], 2),
        "Spatial_Comp": res["spatial_components"],
        "Spatial_P_iso": round(res["spatial_metrics"]["P_isolated"], 4),
        "Spatial_S_giant": round(res["spatial_metrics"]["S_giant"], 4),
        "Status": "PASS" if res["topological_stability_index"] >= res["critical_horizon"] else "ALERT"
    })
print(pd.DataFrame(sweep_rows).to_string(index=False))

# ==============================================================================
# AUDIT 3: Trait-Stratified Subsets (High Stratification & Human Sacrifice)
# ==============================================================================
print("\n" + "=" * 72)
print("AUDIT 3: TRAIT-STRATIFIED SUBGRAPHS")
print("=" * 72)

# Detect exact column names for stratification and human sacrifice
strat_col = [c for c in final_df.columns if "stratification" in c.lower()][0]
sac_col = [c for c in final_df.columns if "sacrifice" in c.lower()][0]

subsets = {
    "High Stratification (Level 3)": final_df[final_df[strat_col] == 3],
    "Egalitarian/Moderate (Level 1-2)": final_df[final_df[strat_col].isin([1, 2])],
    "Egalitarian Only (Level 1)": final_df[final_df[strat_col] == 1],
    "Human Sacrifice Present (1)": final_df[final_df[sac_col] == 1],
    "Human Sacrifice Absent (0)": final_df[final_df[sac_col] == 0],
}

subset_rows = []
for label, sub in subsets.items():
    res = run_audit(sub, spatial_km=1000.0, verbose=False)
    subset_rows.append({
        "Subset": label,
        "n": len(sub),
        "TSI": round(res["topological_stability_index"], 6),
        "Gamma": round(res["critical_horizon"], 6),
        "Spatial_Comp": res["spatial_components"],
        "Struct_Comp": res["structural_components"],
        "Struct_kappa": round(res["structural_metrics"]["kappa"], 4),
        "Struct_P_iso": round(res["structural_metrics"]["P_isolated"], 4),
        "Status": "PASS" if res["topological_stability_index"] >= res["critical_horizon"] else "ALERT"
    })
print(pd.DataFrame(subset_rows).to_string(index=False))

# ==============================================================================
# AUDIT 4: 50% Sub-Sampling Stress Test (n = 46, 20 Replicates)
# ==============================================================================
print("\n" + "=" * 72)
print("AUDIT 4: 50% RANDOM SUB-SAMPLING STRESS TEST (n = 46, 20 Replicates)")
print("=" * 72)

subsample_rows = []
for seed in range(20):
    sub_46 = final_df.sample(n=46, random_state=seed)
    res = run_audit(sub_46, spatial_km=1000.0, verbose=False)
    tsi = res["topological_stability_index"]
    gamma = res["critical_horizon"]
    subsample_rows.append({
        "Seed": seed,
        "TSI": round(tsi, 6),
        "Gamma": round(gamma, 6),
        "Spatial_Comp": res["spatial_components"],
        "Struct_Comp": res["structural_components"],
        "Spatial_P_iso": round(res["spatial_metrics"]["P_isolated"], 4),
        "Struct_P_iso": round(res["structural_metrics"]["P_isolated"], 4),
        "Alert": tsi < gamma
    })

sub_df = pd.DataFrame(subsample_rows)
print(sub_df.to_string(index=False))
print(f"\nSummary across 20 half-sample replicates (n=46):")
print(f"  Mean TSI   : {sub_df['TSI'].mean():.6f} (Min: {sub_df['TSI'].min():.6f}, Max: {sub_df['TSI'].max():.6f})")
print(f"  Mean Gamma : {sub_df['Gamma'].mean():.6f}")
print(f"  Crash Alerts (TSI < Gamma): {sub_df['Alert'].sum()} / {len(sub_df)}")

import re
import tempfile
import zipfile
import numpy as np

# ==============================================================================
# AUDIT 5: POSTERIOR TREE UNCERTAINTY SWEEP (100 Sampled Trees from posterior.trees.zip)
# ==============================================================================
print("\n" + "=" * 72)
print("AUDIT 5: POSTERIOR TREE UNCERTAINTY SWEEP (100 Trees)")
print("=" * 72)

posterior_path = os.path.join(CLDF_DIR, "posterior.trees.zip")

if zipfile.is_zipfile(posterior_path):
    with zipfile.ZipFile(posterior_path, "r") as zf:
        # Pick the first non-directory, non-hidden file inside the zip
        inner_files = [
            name for name in zf.namelist()
            if not name.endswith("/") and not os.path.basename(name).startswith(".")
        ]
        if not inner_files:
            raise FileNotFoundError(f"No readable tree files inside {posterior_path}")
        inner_name = inner_files[0]
        print(f"Extracting '{inner_name}' from {posterior_path}...")
        nexus_text = zf.read(inner_name).decode("utf-8", errors="ignore")
else:
    with open(posterior_path, "r", encoding="utf-8", errors="ignore") as f:
        nexus_text = f.read()

# Split Nexus header (TAXA + TRANSLATE blocks) from individual TREE lines
tree_matches = list(re.finditer(r"^\s*TREE\s+[^\r\n]+;", nexus_text, re.MULTILINE | re.IGNORECASE))
if not tree_matches:
    raise ValueError(f"No TREE definitions found inside {posterior_path}")

nexus_header = nexus_text[:tree_matches[0].start()]
all_tree_lines = [m.group(0).strip() for m in tree_matches]
print(f"Loaded {len(all_tree_lines)} posterior trees.")

# Sample 100 evenly spaced trees across the posterior chain
n_sample = min(100, len(all_tree_lines))
sample_indices = np.linspace(0, len(all_tree_lines) - 1, n_sample, dtype=int)

post_rows = []
with tempfile.NamedTemporaryFile(mode="w", suffix=".nex", delete=True, encoding="utf-8") as tmp_nex:
    tmp_path = tmp_nex.name
    for idx in tqdm(sample_indices):
        tmp_nex.seek(0)
        tmp_nex.truncate()
        tmp_nex.write(f"{nexus_header}\n{all_tree_lines[idx]}\nEND;\n")
        tmp_nex.flush()

        res = calculate_densities(
            data=final_df,
            id_col="tree_tip_id",
            tree=tmp_path,
            tree_type="adaptive",
            struct_depth="auto",
            coord_cols=["latitude", "longitude"],
            spatial_cats="macroarea",
            spatial_km=1000.0,
            verbose=False
        )
        post_rows.append({
            "tree_index": int(idx),
            "TSI": res["topological_stability_index"],
            "Gamma": res["critical_horizon"],
            "Struct_Comp": res["structural_components"],
            "Struct_kappa": res["structural_metrics"]["kappa"],
            "Struct_P_iso": res["structural_metrics"]["P_isolated"],
            "Struct_S_giant": res["structural_metrics"]["S_giant"],
            "Alert": res["topological_stability_index"] < res["critical_horizon"]
        })

post_df = pd.DataFrame(post_rows)

# Compute summary statistics and 95% empirical credible interval
tsi_mean = post_df["TSI"].mean()
tsi_sd = post_df["TSI"].std()
tsi_med = post_df["TSI"].median()
tsi_low, tsi_high = np.percentile(post_df["TSI"], [2.5, 97.5])

gamma_mean = post_df["Gamma"].mean()
gamma_low, gamma_high = np.percentile(post_df["Gamma"], [2.5, 97.5])

print(f"\nPosterior TSI Summary (n = {n_sample} trees):")
print(f"  Mean TSI   : {tsi_mean:.6f} (SD: {tsi_sd:.6f})")
print(f"  Median TSI : {tsi_med:.6f}")
print(f"  95% CI     : [{tsi_low:.6f}, {tsi_high:.6f}]")
print(f"  Mean Gamma : {gamma_mean:.6f} (95% CI: [{gamma_low:.6f}, {gamma_high:.6f}])")
print(f"  Struct Comp: Mean = {post_df['Struct_Comp'].mean():.2f} "
      f"(Min: {post_df['Struct_Comp'].min()}, Max: {post_df['Struct_Comp'].max()})")
print(f"  Crash Alerts (TSI < Gamma): {post_df['Alert'].sum()} / {n_sample}")

post_df.to_csv("results/posterior_tsi_audit.csv", index=False)
print("Saved tree-by-tree results to 'results/posterior_tsi_audit.csv'.")
