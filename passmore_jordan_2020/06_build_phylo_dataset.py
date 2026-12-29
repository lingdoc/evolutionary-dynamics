"""
06_build_phylo_dataset.py - merges Kinbank v1.2 structural cousin-merging
features with D-PLACE Ethnographic Atlas v3.3 social norms (1 row/Glottocode)
to prepare inputs for Bayesian phylogenetic coevolution models (brms / BayesTraits).
"""
import os
import numpy as np
import pandas as pd

JOINED_CSV = "results/kinbank_ea_joined_societies.csv"
STRUCT_CSV = "results/kinbank_structural_vs_ea027.csv"
OUT_CSV = "results/global_phylo_modeling_dataset.csv"


def has_any(series, keywords):
    s = series.fillna("").astype(str).str.lower()
    mask = pd.Series(False, index=series.index)
    for kw in keywords:
        mask = mask | s.str.contains(kw, regex=False)
    return mask.where(series.notna() & (s != "missing data"), np.nan).astype(float)


if __name__ == "__main__":
    ea = pd.read_csv(JOINED_CSV).drop_duplicates(subset=["Glottocode"]).copy()
    st = pd.read_csv(STRUCT_CSV).drop_duplicates(subset=["Glottocode"]).copy()

    # Keep all Kinbank structurally coded Glottocodes (even where EA027 was missing)
    df = ea.merge(
        st[[
            "Glottocode",
            "N_Matched_Pairs",
            "KB_Sib_Eq_Para",
            "KB_Sib_Eq_Cross",
            "KB_Para_Neq_Cross_Prop",
        ]],
        on="Glottocode",
        how="inner",
    )

    df = df.dropna(subset=["Latitude", "Longitude", "KB_Para_Neq_Cross_Prop"]).copy()
    df["Family"] = df["Family"].fillna("Isolate_or_Small").astype(str)

    # Exact binomial numerator/denominator for parallel != cross cousin merging
    df["Para_Neq_Cross_Den"] = df["N_Matched_Pairs"].astype(int)
    df["Para_Neq_Cross_Num"] = np.round(
        df["KB_Para_Neq_Cross_Prop"] * df["Para_Neq_Cross_Den"]
    ).astype(int)
    # Binary threshold (>= 0.5 of matched pairs distinct) for BayesTraits Discrete
    df["KB_Para_Neq_Cross_Bin"] = (df["KB_Para_Neq_Cross_Prop"] >= 0.5).astype(int)

    # Binary social-norm predictors from Ethnographic Atlas v3.3
    df["Norm_Matrilineal"] = has_any(df["EA043"], ["matrilineal"])
    df["Norm_Patrilineal"] = has_any(df["EA043"], ["patrilineal"])
    df["Norm_Unilineal"] = has_any(df["EA043"], ["patrilineal", "matrilineal", "double"])
    df["Norm_Bilateral"] = has_any(df["EA043"], ["bilateral"])
    df["Norm_Matrilocal"] = has_any(df["EA012"], ["matrilocal", "uxorilocal"])
    df["Norm_Patrilocal"] = has_any(df["EA012"], ["patrilocal", "virilocal"])
    df["Norm_Neolocal"] = has_any(df["EA012"], ["neolocal"])
    df["Norm_CrossCousin_Perm"] = has_any(
        df["EA023"], ["cross", "duolateral", "unilateral", "any first", "quadrilateral"]
    )
    df["Norm_NoFirstCousin"] = has_any(df["EA023"], ["no first"])

    keep_cols = [
        "Glottocode",
        "Name",
        "Family",
        "Latitude",
        "Longitude",
        "EA_Soc_ID",
        "EA_Society",
        "EA027",
        "Para_Neq_Cross_Num",
        "Para_Neq_Cross_Den",
        "KB_Para_Neq_Cross_Prop",
        "KB_Para_Neq_Cross_Bin",
        "KB_Sib_Eq_Para",
        "KB_Sib_Eq_Cross",
        "Norm_Matrilineal",
        "Norm_Patrilineal",
        "Norm_Unilineal",
        "Norm_Bilateral",
        "Norm_Matrilocal",
        "Norm_Patrilocal",
        "Norm_Neolocal",
        "Norm_CrossCousin_Perm",
        "Norm_NoFirstCousin",
    ]
    out = df[keep_cols].sort_values(["Family", "Glottocode"]).reset_index(drop=True)
    out.to_csv(OUT_CSV, index=False)

    print(f"Saved {OUT_CSV}: N = {len(out)} unique Glottocodes across {out['Family'].nunique()} families")
    print("\n=== NON-MISSING PREDICTOR COUNTS ===")
    norm_cols = [c for c in keep_cols if c.startswith("Norm_")]
    print(out[norm_cols].notna().sum().to_string())

    print("\n=== FAMILIES WITH >= 5 CODED GLOTTOCODES (PHLOREST TREE TARGETS) ===")
    fam_summary = (
        out.groupby("Family")
        .agg(
            N_Glottocodes=("Glottocode", "count"),
            Prop_ParaNeqCross=("KB_Para_Neq_Cross_Bin", "mean"),
            Prop_SibEqCross=("KB_Sib_Eq_Cross", "mean"),
            N_Unilineal=("Norm_Unilineal", "count"),
            N_CrossCousin=("Norm_CrossCousin_Perm", "count"),
        )
        .query("N_Glottocodes >= 5")
        .sort_values("N_Glottocodes", ascending=False)
    )
    print(fam_summary.to_string())
