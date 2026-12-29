"""
09_gled_robustness_and_residence.py - (1) tests post-marital residence hypotheses
(Matrilocal, Patrilocal, Ambilocal/Bilocal) on Bouckaert 2026 (N=226),
(2) runs GLED (data/trees/gled_20221127/*.tree, N=136) topological robustness check,
and (3) computes pytstability TSI/Gamma on multi-tip clades (N >= 5).
"""
import glob
import os
import re
import warnings
import numpy as np
import pandas as pd
import pytensor.tensor as pt
import pymc as pm
import arviz as az
from pytstability import calculate_densities

MASTER_CSV = "results/global_phylo_modeling_dataset.csv"
JOINED_CSV = "results/kinbank_ea_joined_societies.csv"
GLED_TREES_DIR = "data/trees/gled_20221127"
BOUCKAERT_TREE = "data/trees/bouckaert_2026/global_mcc.tree"
OUT_CSV = "results/pymc_gpglmm_residence_and_gled.csv"


import copy
from io import StringIO
from Bio import Phylo


def load_tree_any(path):
    with open(path, "r", encoding="utf-8") as fh:
        head = fh.read(200).lstrip()
    fmt = "nexus" if head.upper().startswith("#NEXUS") else "newick"
    tree = next(Phylo.parse(path, fmt))
    for clade in tree.find_clades():
        if clade.branch_length is None:
            clade.branch_length = 1.0
    return tree

def _norm_tip(name):
    return str(name).strip().strip("'\"").replace(" ", "_")

def prune_bio_tree(tree, keep_set):
    t = copy.deepcopy(tree)
    keep_norm = {_norm_tip(k) for k in keep_set}
    for c in t.get_terminals():
        c.name = _norm_tip(c.name)
    all_tips = [c.name for c in t.get_terminals()]
    present = set(all_tips) & keep_norm
    if not present:
        return None
    for tip in all_tips:
        if tip not in present:
            t.prune(tip)
    return t

def bio_to_newick(tree):
    buf = StringIO()
    Phylo.write(tree, buf, "newick")
    return buf.getvalue().strip().rstrip(";")


def bio_patristic_matrix(tree, tip_order):
    n = len(tip_order)
    dmat = np.full((n, n), np.inf, dtype=float)
    np.fill_diagonal(dmat, 0.0)
    if tree is None:
        return dmat
    present = {c.name for c in tree.get_terminals()}
    norm_order = [_norm_tip(t) for t in tip_order]
    for i in range(n):
        if norm_order[i] not in present:
            continue
        for j in range(i + 1, n):
            if norm_order[j] not in present:
                continue
            d = tree.distance(norm_order[i], norm_order[j])
            dmat[i, j] = d
            dmat[j, i] = d
    return dmat

def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def make_psd_cholesky(K, jitter=1e-5):
    K = 0.5 * (K + K.T)
    eigvals, eigvecs = np.linalg.eigh(K)
    eigvals = np.clip(eigvals, jitter, None)
    return np.linalg.cholesky((eigvecs * eigvals) @ eigvecs.T)


def fit_gpglmm(sub, K_phylo_full, K_space_full, tree_label, title, lik, xcol):
    ycols = ["Para_Neq_Cross_Num", "Para_Neq_Cross_Den"] if lik == "binomial" else ["KB_Sib_Eq_Cross"]
    valid = sub.dropna(subset=[xcol] + ycols).index.values
    n = len(valid)
    x = sub.loc[valid, xcol].astype(float).values
    x_c = x - x.mean()
    fam_codes, fam_uniques = pd.factorize(sub.loc[valid, "Family"])
    n_fams = len(fam_uniques)

    L_phylo = make_psd_cholesky(K_phylo_full[np.ix_(valid, valid)])
    L_space = make_psd_cholesky(K_space_full[np.ix_(valid, valid)])

    with pm.Model():
        alpha = pm.Normal("alpha", mu=0.0, sigma=2.0)
        beta = pm.Normal("beta", mu=0.0, sigma=2.0)
        sigma_fam = pm.HalfNormal("sigma_fam", sigma=0.5, shape=2)
        z_fam = pm.Normal("z_fam", mu=0.0, sigma=1.0, shape=(2, n_fams))
        u_fam = sigma_fam[:, None] * z_fam

        sigma_phylo = pm.HalfNormal("sigma_phylo", sigma=1.0)
        z_phylo = pm.Normal("z_phylo", mu=0.0, sigma=1.0, shape=n)
        f_phylo = sigma_phylo * pt.dot(L_phylo, z_phylo)

        sigma_space = pm.HalfNormal("sigma_space", sigma=1.0)
        z_space = pm.Normal("z_space", mu=0.0, sigma=1.0, shape=n)
        f_space = sigma_space * pt.dot(L_space, z_space)

        eta = alpha + u_fam[0, fam_codes] + (beta + u_fam[1, fam_codes]) * x_c + f_phylo + f_space
        if lik == "binomial":
            pm.Binomial(
                "y",
                n=sub.loc[valid, "Para_Neq_Cross_Den"].astype(int).values,
                logit_p=eta,
                observed=sub.loc[valid, "Para_Neq_Cross_Num"].astype(int).values,
            )
        else:
            pm.Bernoulli("y", logit_p=eta, observed=sub.loc[valid, "KB_Sib_Eq_Cross"].astype(int).values)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            idata = pm.sample(
                draws=2000, tune=2000, chains=4, cores=4, target_accept=0.97, random_seed=42, progressbar=True
            )

    b_draws = idata.posterior["beta"].values.ravel()
    summ = az.summary(idata, var_names=["beta", "sigma_phylo", "sigma_space", "sigma_fam"], hdi_prob=0.94)
    p_gt_0 = float(np.mean(b_draws > 0.0))
    row = {
        "Tree": tree_label,
        "Model": title,
        "N_Glottocodes": n,
        "N_Families": n_fams,
        "Beta_Mean": float(summ.loc["beta", "mean"]),
        "Beta_SD": float(summ.loc["beta", "sd"]),
        "HDI_3%": float(summ.loc["beta", "hdi_3%"]),
        "HDI_97%": float(summ.loc["beta", "hdi_97%"]),
        "P_Beta_Gt_0": p_gt_0,
        "Sigma_Phylo": float(summ.loc["sigma_phylo", "mean"]),
        "Sigma_Space": float(summ.loc["sigma_space", "mean"]),
        "Max_Rhat": float(summ["r_hat"].max()),
    }
    print(
        f"[DONE] {tree_label:14s} | {title:36s} | N={n} | beta={row['Beta_Mean']:+.3f} "
        f"[{row['HDI_3%']:+.3f}, {row['HDI_97%']:+.3f}] | P(>0)={p_gt_0:.3f}"
    )
    return row


if __name__ == "__main__":
    df = pd.read_csv(MASTER_CSV)
    ea = pd.read_csv(JOINED_CSV).drop_duplicates(subset=["Glottocode"])[["Glottocode", "EA012"]]
    df = df.merge(ea, on="Glottocode", how="left")
    s12 = df["EA012"].fillna("").astype(str).str.lower()
    df["Norm_Ambilocal_Bilocal"] = (
        (s12.str.contains("ambilocal", regex=False) | s12.str.contains("bilocal", regex=False))
        .where(df["EA012"].notna() & (s12 != "missing data"), np.nan)
        .astype(float)
    )

    # Part 1: Multi-clade (N >= 5) pytstability check on Bouckaert 2026
    sub_b = df.dropna(subset=["Tip_Bouckaert2026"]).drop_duplicates(subset=["Glottocode"]).reset_index(drop=True)
    fam_counts = sub_b["Family"].value_counts()
    big_fams = set(fam_counts[fam_counts >= 5].index) - {"Isolate_or_Small"}
    sub_big = sub_b[sub_b["Family"].isin(big_fams)].reset_index(drop=True)

    full_tree = load_tree_any(BOUCKAERT_TREE)

    big_bodies = []
    for fam, grp in sub_big.groupby("Family"):
        ftree = prune_bio_tree(full_tree, set(grp["Tip_Bouckaert2026"]))
        if ftree is not None:
            big_bodies.append(bio_to_newick(ftree))

    big_nwk = "data/trees/bouckaert2026_multiclade_forest.nwk"
    with open(big_nwk, "w", encoding="utf-8") as fh:
        fh.write(f"({','.join(big_bodies)})UnlinkedRoot;")

    res_big = calculate_densities(
        data=sub_big[["Tip_Bouckaert2026", "Latitude", "Longitude", "Family"]],
        id_col="Tip_Bouckaert2026",
        tree=big_nwk,
        coord_cols=["Latitude", "Longitude"],
        spatial_cats="Family",
        spatial_km=1000.0,
        verbose=False,
    )
    print(
        f"Bouckaert 2026 Multi-Clade Forest (N={len(sub_big)} across {len(big_fams)} clades >= 5): "
        f"TSI={res_big['topological_stability_index']:.4f}, "
        f"Gamma={res_big['critical_horizon']:.4f}, "
        f"Ratio={res_big['topological_stability_index']/res_big['critical_horizon']:.2f}x\n"
    )

    # Part 2: Residence models on Bouckaert 2026 (N=226)
    pruned_b = prune_bio_tree(full_tree, set(sub_b["Tip_Bouckaert2026"]))
    d_b = bio_patristic_matrix(pruned_b, list(sub_b["Tip_Bouckaert2026"]))
    K_phylo_b = np.eye(len(sub_b))
    for fam in sub_b["Family"].unique():
        idx = np.where(sub_b["Family"].values == fam)[0]
        if len(idx) > 1:
            bd = d_b[np.ix_(idx, idx)]
            fin = bd[np.isfinite(bd)]
            max_d = np.max(fin) if len(fin) > 0 else 0.0
            K_phylo_b[np.ix_(idx, idx)] = np.where(
                np.isfinite(bd),
                np.exp(-(bd / max_d) / 0.25) if max_d > 0 else 1.0,
                0.0,
            )
    K_space_b = np.exp(
        -haversine_km(
            sub_b["Latitude"].values[:, None],
            sub_b["Longitude"].values[:, None],
            sub_b["Latitude"].values[None, :],
            sub_b["Longitude"].values[None, :],
        ) / 1000.0
    )

    rows = []
    for title, lik, xcol in [
        ("para_neq_cross ~ Norm_Matrilocal", "binomial", "Norm_Matrilocal"),
        ("para_neq_cross ~ Norm_Patrilocal", "binomial", "Norm_Patrilocal"),
        ("sib_eq_cross ~ Norm_Ambilocal_Bilocal", "bernoulli", "Norm_Ambilocal_Bilocal"),
    ]:
        rows.append(fit_gpglmm(sub_b, K_phylo_b, K_space_b, "Bouckaert2026", title, lik, xcol))

    # Part 3: GLED 20221127 family-trees robustness check (N=136)
    sub_g = df.dropna(subset=["Tip_GLED", "GLED_TreeFile"]).drop_duplicates(subset=["Glottocode"]).reset_index(drop=True)
    K_phylo_g = np.eye(len(sub_g))
    for tfile, grp in sub_g.groupby("GLED_TreeFile"):
        if len(grp) > 1:
            tpath = os.path.join(GLED_TREES_DIR, tfile)
            gtree = load_tree_any(tpath)
            tips_g = list(grp["Tip_GLED"])
            pg = prune_bio_tree(gtree, set(tips_g))
            if pg is not None:
                dg = bio_patristic_matrix(pg, tips_g)
                fin = dg[np.isfinite(dg)]
                max_d = np.max(fin) if len(fin) > 0 else 0.0
                idx = grp.index.values
                K_phylo_g[np.ix_(idx, idx)] = np.where(
                    np.isfinite(dg),
                    np.exp(-(dg / max_d) / 0.25) if max_d > 0 else 1.0,
                    0.0,
                )
    K_space_g = np.exp(
        -haversine_km(
            sub_g["Latitude"].values[:, None],
            sub_g["Longitude"].values[:, None],
            sub_g["Latitude"].values[None, :],
            sub_g["Longitude"].values[None, :],
        ) / 1000.0
    )

    for title, lik, xcol in [
        ("para_neq_cross ~ Norm_Unilineal", "binomial", "Norm_Unilineal"),
        ("para_neq_cross ~ Norm_Patrilineal", "binomial", "Norm_Patrilineal"),
        ("sib_eq_cross ~ Norm_Neolocal", "bernoulli", "Norm_Neolocal"),
    ]:
        rows.append(fit_gpglmm(sub_g, K_phylo_g, K_space_g, "GLED_2022", title, lik, xcol))

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved {OUT_CSV}")
    print(out_df.to_string(index=False))
