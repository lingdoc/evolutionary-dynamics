"""
04_expanded_global_reanalysis.py - joins Kinbank v1.2 with D-PLACE
Ethnographic Atlas v3.3 (Murdock et al. 1999) on Glottocode and tests
11 Murdock kinship hypotheses across 31 language families (1 row/Glottocode).
Skips cleanly if either optional external archive is not present locally.
"""
import os
import sys
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm

KINBANK_CLDF = "data/kinbank_cldf"
EA_CLDF = "data/ea_cldf"
JOINED_CSV = "results/kinbank_ea_joined_societies.csv"
AUDIT_CSV = "results/expanded_global_ea_audit.csv"
SEP_COEF_THRESHOLD = 10.0


def pick_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"None of {candidates} found in {list(df.columns)}")


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def has_any(series, keywords):
    s = series.fillna("").astype(str).str.lower()
    mask = pd.Series(False, index=series.index)
    for kw in keywords:
        mask = mask | s.str.contains(kw, regex=False)
    return mask.where(series.notna() & (s != "missing data"), np.nan).astype(float)


def build_joined_table():
    kb_langs = pd.read_csv(os.path.join(KINBANK_CLDF, "languages.csv"))
    kb_langs["Glottocode"] = kb_langs["Glottocode"].astype(str).str.strip()
    kb_unique = (
        kb_langs[kb_langs["Glottocode"].str.len() == 8]
        .sort_values(["Glottocode", "Latitude"], na_position="last")
        .drop_duplicates(subset=["Glottocode"])
        .copy()
    )

    ea_soc = pd.read_csv(os.path.join(EA_CLDF, "societies.csv"))
    ea_data = pd.read_csv(os.path.join(EA_CLDF, "data.csv"), low_memory=False)
    ea_codes = pd.read_csv(os.path.join(EA_CLDF, "codes.csv"))

    gc_col = pick_col(ea_soc, ["Glottocode", "glottocode"])
    soc_id_col = pick_col(ea_soc, ["ID", "id", "Soc_ID"])
    soc_name_col = pick_col(ea_soc, ["Name", "name", "pref_name_for_society"])

    val_soc_col = pick_col(ea_data, ["Soc_ID", "Language_ID", "soc_id"])
    val_var_col = pick_col(ea_data, ["Var_ID", "Parameter_ID", "var_id"])
    val_code_col = pick_col(ea_data, ["Code_ID", "code_id", "Value"])

    code_id_col = pick_col(ea_codes, ["ID", "Code_ID", "id"])
    code_lbl_col = pick_col(ea_codes, ["Name", "Description", "name"])

    ea_soc["Glottocode"] = ea_soc[gc_col].astype(str).str.strip()

    target_vars = ["EA009", "EA012", "EA023", "EA024", "EA025", "EA026", "EA027", "EA043"]
    sub_vals = ea_data[ea_data[val_var_col].isin(target_vars)].copy()
    sub_vals[val_code_col] = sub_vals[val_code_col].astype(str).str.strip()
    ea_codes[code_id_col] = ea_codes[code_id_col].astype(str).str.strip()

    sub_vals = sub_vals.merge(
        ea_codes[[code_id_col, code_lbl_col]].rename(
            columns={code_id_col: val_code_col, code_lbl_col: "Code_Label"}
        ),
        on=val_code_col,
        how="left",
    )

    wide_ea = (
        sub_vals.pivot_table(
            index=val_soc_col,
            columns=val_var_col,
            values="Code_Label",
            aggfunc="first",
        )
        .reset_index()
        .rename(columns={val_soc_col: "EA_Soc_ID"})
    )

    ea_merged = (
        ea_soc[[soc_id_col, soc_name_col, "Glottocode"]]
        .rename(columns={soc_id_col: "EA_Soc_ID", soc_name_col: "EA_Society"})
        .merge(wide_ea, on="EA_Soc_ID", how="left")
    )

    joined = kb_unique.merge(ea_merged, on="Glottocode", how="inner")
    joined.to_csv(JOINED_CSV, index=False)
    print(
        f"Kinbank unique Glottocodes: {len(kb_unique)} | "
        f"Matched EA society rows: {len(joined)} "
        f"({joined['Glottocode'].nunique()} unique Glottocodes)"
    )
    return joined


if __name__ == "__main__":
    if not (os.path.isdir(KINBANK_CLDF) and os.path.isdir(EA_CLDF)):
        print(
            "Skipping optional global expansion: expected local folders "
            f"'{KINBANK_CLDF}' and '{EA_CLDF}'."
        )
        sys.exit(0)

    os.makedirs("results", exist_ok=True)
    raw = build_joined_table()

    df = raw.dropna(subset=["Latitude", "Longitude", "EA027"]).copy()
    df = df[df["EA027"] != "Missing data"].drop_duplicates(subset=["Glottocode"]).reset_index(drop=True)
    df["Family_Clean"] = df["Family"].fillna("Isolate_or_Small").astype(str)

    fam_counts = df["Family_Clean"].value_counts()
    keep_fams = set(fam_counts[fam_counts >= 5].index)
    df["Fam_FE"] = df["Family_Clean"].where(df["Family_Clean"].isin(keep_fams), "Other")

    print(
        f"\nExpanded unique Glottocode sample (known EA027 + coords): "
        f"N = {len(df)} across {df['Family_Clean'].nunique()} families"
    )
    print(df["EA027"].value_counts().to_string())

    hypotheses = [
        ("crow-matrilineal", df["EA027"] == "Crow", has_any(df["EA043"], ["matrilineal"])),
        ("crow-matrilocal", df["EA027"] == "Crow", has_any(df["EA012"], ["matrilocal", "uxorilocal"])),
        ("eskimo-bilateral", df["EA027"] == "Eskimo", has_any(df["EA043"], ["bilateral"])),
        ("eskimo-neolocal", df["EA027"] == "Eskimo", has_any(df["EA012"], ["neolocal"])),
        ("hawaiian-bilateral", df["EA027"] == "Hawaiian", has_any(df["EA043"], ["bilateral"])),
        ("hawaiian-ambiloc_or_biloc", df["EA027"] == "Hawaiian", has_any(df["EA012"], ["ambilocal", "bilocal"])),
        ("hawaiian-no_cousin_marriage", df["EA027"] == "Hawaiian", has_any(df["EA023"], ["no first"])),
        (
            "iroquois-cross_cousin_permitted",
            df["EA027"] == "Iroquois",
            has_any(df["EA023"], ["cross", "duolateral", "unilateral", "any first", "quadrilateral"]),
        ),
        (
            "iroquois-unilineal_descent",
            df["EA027"] == "Iroquois",
            has_any(df["EA043"], ["patrilineal", "matrilineal", "double"]),
        ),
        ("omaha-patrilineal", df["EA027"] == "Omaha", has_any(df["EA043"], ["patrilineal"])),
        ("omaha-patrilocal", df["EA027"] == "Omaha", has_any(df["EA012"], ["patrilocal", "virilocal"])),
    ]

    lats, lons = df["Latitude"].astype(float).values, df["Longitude"].astype(float).values
    smat_full = haversine_km(lats[:, None], lons[:, None], lats[None, :], lons[None, :])

    rows = []
    for name, y_bool, x_norm in hypotheses:
        sub_idx = x_norm.dropna().index.values
        y = y_bool.loc[sub_idx].astype(float).values
        x = x_norm.loc[sub_idx].astype(float).values
        fams = df.loc[sub_idx, "Fam_FE"].reset_index(drop=True)
        n_obs = len(sub_idx)
        zero_cell = bool((pd.crosstab(y, x).values == 0).any())

        smat = smat_full[np.ix_(sub_idx, sub_idx)]
        space_k = np.zeros(n_obs)
        for i in range(n_obs):
            mask = np.arange(n_obs) != i
            sw = np.exp(-smat[i, mask] / 1000.0)
            if sw.sum() > 0:
                space_k[i] = np.sum(sw * y[mask]) / sw.sum()

        X = sm.add_constant(
            pd.concat(
                [
                    pd.DataFrame({"SocialNorm": x, "Space_K": space_k}),
                    pd.get_dummies(fams, drop_first=True, dtype=float),
                ],
                axis=1,
            )
        )
        status = "ok"
        coef, pval, space_coef = np.nan, np.nan, np.nan
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                fit = sm.Logit(y, X).fit(method="bfgs", maxiter=300, disp=False)
            coef = float(fit.params["SocialNorm"])
            se = float(fit.bse["SocialNorm"])
            pval = float(fit.pvalues["SocialNorm"])
            space_coef = float(fit.params["Space_K"])
            if not np.isfinite(coef) or not np.isfinite(se) or abs(coef) > SEP_COEF_THRESHOLD:
                status = "quasi_separated"
        except Exception:
            status = "quasi_separated"

        rows.append({
            "Hypothesis": name,
            "N_Glottocodes": n_obs,
            "KinType_Pos": int(y.sum()),
            "Zero_Cell_2x2": zero_cell,
            "SocialNorm_Coef": coef,
            "p_value": pval,
            "Space_K_Coef": space_coef,
            "Status": status,
        })

    out = pd.DataFrame(rows)
    out.to_csv(AUDIT_CSV, index=False)
    print("\n=== EXPANDED GLOBAL KINBANK v1.2 + EA v3.3 TEST (1 ROW / GLOTTOCODE) ===")
    print(out.to_string(index=False))
