"""
03_sensitivity_reanalysis.py - Re-runs Passmore et al. (2024) Mantel and partial Mantel
analyses across topologically connected vs. fragmented subsets, direct vs. proxy Glottocodes,
regional partitions, and the five latent musical dimensions.
"""
import re
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from pytstability import calculate_densities

np.random.seed(2897)

def load_square_distance_matrix(xlsx_path, sheet_name):
    """Loads a symmetric Passmore et al. distance matrix indexed by integer society_id."""
    raw = pd.read_excel(xlsx_path, sheet_name=sheet_name, skiprows=2)
    last_col = raw.columns[-1]
    ids = []
    for val in raw[last_col].dropna():
        m = re.search(r"(\d+)", str(val))
        if m:
            ids.append(int(m.group(1)))
    n = len(ids)
    mat = raw.iloc[:n, :n].apply(pd.to_numeric, errors="coerce").values.astype(float)
    # Mirror lower/upper triangles if needed and zero diagonal
    i_upper = np.triu_indices(n, k=1)
    i_lower = (i_upper[1], i_upper[0])
    nan_upper = np.isnan(mat[i_upper])
    mat[i_upper] = np.where(nan_upper, mat[i_lower], mat[i_upper])
    mat[i_lower] = mat[i_upper]
    np.fill_diagonal(mat, 0.0)
    return pd.DataFrame(mat, index=ids, columns=ids)

def partial_corr_vectors(x, y, covariates):
    """Residualizes x and y against covariates via OLS and returns Pearson r."""
    valid = np.isfinite(x) & np.isfinite(y)
    for c in covariates:
        valid &= np.isfinite(c)
    xv, yv = x[valid], y[valid]
    if len(xv) < 10 or np.std(xv) == 0 or np.std(yv) == 0:
        return np.nan
    Z = np.column_stack([np.ones(len(xv))] + [c[valid] for c in covariates])
    rx = xv - Z @ np.linalg.lstsq(Z, xv, rcond=None)[0]
    ry = yv - Z @ np.linalg.lstsq(Z, yv, rcond=None)[0]
    if np.std(rx) == 0 or np.std(ry) == 0:
        return np.nan
    return float(pearsonr(rx, ry)[0])

def partial_mantel_test(mat_x, mat_y, cov_mats, n_perm=1999):
    """Two-tailed partial Mantel test permuting rows/columns of mat_x."""
    n = mat_x.shape[0]
    iu = np.triu_indices(n, k=1)
    vx = mat_x[iu]
    vy = mat_y[iu]
    vcovs = [cm[iu] for cm in cov_mats]

    r_obs = partial_corr_vectors(vx, vy, vcovs)
    if not np.isfinite(r_obs):
        return np.nan, np.nan

    ge_count = 0
    for _ in range(n_perm):
        perm = np.random.permutation(n)
        vx_p = mat_x[np.ix_(perm, perm)][iu]
        r_p = partial_corr_vectors(vx_p, vy, vcovs)
        if np.isfinite(r_p) and abs(r_p) >= abs(r_obs):
            ge_count += 1
    p_val = (ge_count + 1) / (n_perm + 1)
    return r_obs, p_val

def mantel_test(mat_x, mat_y, n_perm=1999):
    """Simple two-tailed Mantel test."""
    return partial_mantel_test(mat_x, mat_y, [], n_perm=n_perm)

# ---------------------------------------------------------------------------
# Load society metadata and all distance matrices
# ---------------------------------------------------------------------------
xlsx_2 = "data/latent_variablemodelcantometrics_2songsdistances.xlsx"
sheets = [
    "GeographicDist", "LanguageDist", "GeneticDist", "MusicalDist",
    "DifferentiationDist", "DynamicsDist", "OrnamentationDist", "RhythmDist", "TensionDist"
]
dmats = {s: load_square_distance_matrix(xlsx_2, s) for s in sheets}
base_ids = list(dmats["MusicalDist"].index)

df_songs = pd.read_csv("data/paired_data.csv", low_memory=False)
soc_df = (
    df_songs.sort_values("song_id")
    .groupby("society_id", as_index=False)
    .first()
    .set_index("society_id")
    .loc[base_ids]
    .reset_index()
)
soc_df["Latitude"] = pd.to_numeric(soc_df["Society_latitude"], errors="coerce")
soc_df["Longitude"] = pd.to_numeric(soc_df["Society_longitude"], errors="coerce")
soc_df["Family_Clean"] = soc_df["Language_family"].fillna("Isolate").astype(str).str.strip()
soc_df["Region_Clean"] = soc_df["Region"].fillna("Unknown").astype(str).str.strip()
soc_df["Is_Proxy"] = soc_df["glottocodeProxyGJB"].notna()
soc_df["TreeTip"] = soc_df["society_id"].apply(lambda x: f"Soc_{int(x)}")

fam_counts = soc_df["Family_Clean"].value_counts()
soc_df["Family_Size"] = soc_df["Family_Clean"].map(fam_counts)

def evaluate_subset(sub_df, label, music_sheet="MusicalDist", n_perm=1999):
    ids = list(sub_df["society_id"])
    n = len(ids)
    if n < 8:
        return None

    tsi_res = calculate_densities(
        data=sub_df,
        id_col="TreeTip",
        coord_cols=["Latitude", "Longitude"],
        spatial_cats="Region_Clean",
        spatial_km=500.0,
        struct_cats="Family_Clean",
        verbose=False,
    )
    tsi = tsi_res["topology_stability_index"]
    gamma = tsi_res["critical_horizon"]

    m_mus = dmats[music_sheet].loc[ids, ids].values
    m_lan = dmats["LanguageDist"].loc[ids, ids].values
    m_gen = dmats["GeneticDist"].loc[ids, ids].values
    m_geo = dmats["GeographicDist"].loc[ids, ids].values

    r_lan_raw, p_lan_raw = mantel_test(m_mus, m_lan, n_perm=n_perm)
    r_gen_raw, p_gen_raw = mantel_test(m_mus, m_gen, n_perm=n_perm)
    r_geo_raw, p_geo_raw = mantel_test(m_mus, m_geo, n_perm=n_perm)

    r_lan_part, p_lan_part = partial_mantel_test(m_mus, m_lan, [m_geo, m_gen], n_perm=n_perm)
    r_gen_part, p_gen_part = partial_mantel_test(m_mus, m_gen, [m_geo, m_lan], n_perm=n_perm)
    r_geo_part, p_geo_part = partial_mantel_test(m_mus, m_geo, [m_lan, m_gen], n_perm=n_perm)

    return {
        "Scenario / Subset": label,
        "Dimension": music_sheet.replace("Dist", ""),
        "n": n,
        "Families": sub_df["Family_Clean"].nunique(),
        "Cat_TSI_Status": "PASS" if tsi >= gamma else "ALERT",
        "TSI_to_Gamma": round(tsi / gamma, 2),
        "Mantel_Lang_r": round(r_lan_raw, 4),
        "Mantel_Gen_r": round(r_gen_raw, 4),
        "Mantel_Geo_r": round(r_geo_raw, 4),
        "Part_Lang_r": round(r_lan_part, 4),
        "Part_Lang_p": round(p_lan_part, 4),
        "Part_Gen_r": round(r_gen_part, 4),
        "Part_Gen_p": round(p_gen_part, 4),
        "Part_Geo_r": round(r_geo_part, 4),
        "Part_Geo_p": round(p_geo_part, 4),
    }

# ---------------------------------------------------------------------------
# Part 1: Topological & Glottocode Proxy Sensitivity on Overall Musical Distance
# ---------------------------------------------------------------------------
print("\nPart 1: Partial Mantel Sensitivity Across Topological & Glottocode Subsets")
print("-" * 115)

subset_specs = [
    (soc_df, "1. Full Matched Global Sample (n=117)"),
    (soc_df[~soc_df["Is_Proxy"]], "2. Direct Glottocode Matches Only (n=50)"),
    (soc_df[soc_df["Is_Proxy"]], "3. Proxy Glottocode Matches Only (n=67)"),
    (soc_df[soc_df["Family_Size"] >= 3], "4. Connected Language Families (Size >= 3)"),
    (soc_df[soc_df["Family_Size"] >= 5], "5. Major Macro-Families Only (Size >= 5)"),
    (soc_df[soc_df["Region_Clean"] == "Europe"], "6. Region: Europe (n=26)"),
    (soc_df[soc_df["Region_Clean"] == "Africa"], "7. Region: Africa (n=19)"),
    (soc_df[soc_df["Region_Clean"] == "Southeast Asia"], "8. Region: Southeast Asia (n=12)"),
    (soc_df[soc_df["Region_Clean"] == "Oceania"], "9. Region: Oceania (n=10)"),
]

part1_rows = [r for sub, lbl in subset_specs if (r := evaluate_subset(sub, lbl, "MusicalDist")) is not None]
part1_df = pd.DataFrame(part1_rows)
part1_df.to_csv("results/sensitivity_mantel_subsets.csv", index=False)
print(part1_df.to_string(index=False))

# ---------------------------------------------------------------------------
# Part 2: Five Latent Musical Dimensions (Full n=117 vs. Direct Glottocodes n=50)
# ---------------------------------------------------------------------------
print("\nPart 2: Latent Musical Dimensions (Full Matched n=117 vs. Direct Glottocode n=50)")
print("-" * 115)

dim_sheets = [
    "DifferentiationDist", "DynamicsDist", "OrnamentationDist", "RhythmDist", "TensionDist"
]
part2_rows = []
for ds in dim_sheets:
    r_full = evaluate_subset(soc_df, "Full Matched (n=117)", music_sheet=ds, n_perm=999)
    r_dir = evaluate_subset(soc_df[~soc_df["Is_Proxy"]], "Direct Glottocode (n=50)", music_sheet=ds, n_perm=999)
    if r_full:
        part2_rows.append(r_full)
    if r_dir:
        part2_rows.append(r_dir)

part2_df = pd.DataFrame(part2_rows)
part2_df.to_csv("results/sensitivity_latent_dimensions.csv", index=False)
print(part2_df.to_string(index=False))
