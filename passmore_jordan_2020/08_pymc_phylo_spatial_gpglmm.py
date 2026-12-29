"""
08_pymc_phylo_spatial_gpglmm.py - runs a pytstability topological audit on the
226 matched tips of data/trees/bouckaert_2026/global_mcc.tree, constructs within-family
phylogenetic + 1,000 km spatial covariance kernels, and fits hierarchical
Bayesian GP-GLMMs in PyMC across Kinbank v1.2 structural cousin-merging traits.
"""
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
BOUCKAERT_TREE = "data/trees/bouckaert_2026/global_mcc.tree"
OUT_SUMMARY = "results/pymc_gpglmm_global_summary.csv"
os.makedirs("results", exist_ok=True)


class Node:
    def __init__(self, name="", length=0.0, children=None):
        self.name = name
        self.length = length
        self.children = children if children is not None else []


def parse_newick(nwk):
    nwk = nwk.strip().rstrip(";")
    stack = [[]]
    token = ""
    i = 0
    while i < len(nwk):
        ch = nwk[i]
        if ch == "(":
            stack.append([])
            token = ""
        elif ch in (",", ")"):
            if token:
                parts = token.split(":")
                name = parts[0].strip().strip("'\"")
                blen = float(parts[1]) if len(parts) > 1 and parts[1].strip() else 0.0
                stack[-1].append(Node(name=name, length=blen))
                token = ""
            if ch == ")":
                children = stack.pop()
                j = i + 1
                lbl = ""
                while j < len(nwk) and nwk[j] not in (",", ")", ";"):
                    lbl += nwk[j]
                    j += 1
                parts = lbl.split(":")
                iname = parts[0].strip().strip("'\"")
                iblen = float(parts[1]) if len(parts) > 1 and parts[1].strip() else 0.0
                stack[-1].append(Node(name=iname, length=iblen, children=children))
                i = j - 1
        else:
            token += ch
        i += 1
    return stack[0][0]


def prune_tree(node, keep_set):
    if not node.children:
        return Node(name=node.name, length=node.length) if node.name in keep_set else None
    kept = []
    for ch in node.children:
        p = prune_tree(ch, keep_set)
        if p is not None:
            kept.append(p)
    if not kept:
        return None
    if len(kept) == 1:
        sole = kept[0]
        return Node(name=sole.name, length=sole.length + node.length, children=sole.children)
    return Node(name=node.name, length=node.length, children=kept)


def to_newick(node):
    if not node.children:
        return f"{node.name}:{node.length:.8f}"
    inner = ",".join(to_newick(c) for c in node.children)
    lbl = node.name if node.name else ""
    return f"({inner}){lbl}:{node.length:.8f}"


def load_first_nexus_or_newick(path):
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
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
    if tree_m:
        raw = tree_m.group(1)
        body = raw[raw.find("("):]
    else:
        body = text.split(";", 1)[0]
    body = re.sub(r"\[[^\]]*\]", "", body)
    body = re.sub(r"\s+", "", body)

    if translate:
        def repl(m):
            return f"{m.group(1)}{translate.get(m.group(2), m.group(2))}{m.group(3)}"
        body = re.sub(r"([\(,])([^\s:\(\),]+)(:)", repl, body)
    return body + ";"


def patristic_matrix(root, tip_order):
    parent = {}
    blen = {}

    def walk(node, idx_box):
        nid = node.name if (not node.children and node.name) else f"__in_{idx_box[0]}__"
        idx_box[0] += 1
        for ch in node.children:
            cid = walk(ch, idx_box)
            parent[cid] = nid
            blen[cid] = ch.length
        return nid

    walk(root, [0])
    anc = {}
    for t in tip_order:
        a, curr, d = {t: 0.0}, t, 0.0
        while curr in parent:
            d += blen[curr]
            curr = parent[curr]
            a[curr] = d
        anc[t] = a

    n = len(tip_order)
    dmat = np.zeros((n, n), dtype=float)
    for i in range(n):
        ai = anc[tip_order[i]]
        for j in range(i + 1, n):
            aj = anc[tip_order[j]]
            common = ai.keys() & aj.keys()
            if common:
                d = min(ai[c] + aj[c] for c in common)
                dmat[i, j] = d
                dmat[j, i] = d
    return dmat


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def make_psd_cholesky(K, jitter=1e-5):
    K = 0.5 * (K + K.T)
    eigvals, eigvecs = np.linalg.eigh(K)
    eigvals = np.clip(eigvals, jitter, None)
    K_psd = (eigvecs * eigvals) @ eigvecs.T
    return np.linalg.cholesky(K_psd)


if __name__ == "__main__":
    df = pd.read_csv(MASTER_CSV)
    sub = df.dropna(subset=["Tip_Bouckaert2026"]).drop_duplicates(subset=["Glottocode"]).reset_index(drop=True)
    keep_tips = set(sub["Tip_Bouckaert2026"])

    print(f"Loading and pruning {BOUCKAERT_TREE} to {len(keep_tips)} matched tips...")
    raw_nwk = load_first_nexus_or_newick(BOUCKAERT_TREE)
    full_root = parse_newick(raw_nwk)
    pruned_root = prune_tree(full_root, keep_tips)

    pruned_nwk = "data/trees/bouckaert2026_226tips.nwk"
    with open(pruned_nwk, "w", encoding="utf-8") as fh:
        fh.write(to_newick(pruned_root) + ";")

    # Build unlinked within-family forest (zeroes artificial deep inter-family backbone)
    fam_bodies = []
    for fam, grp in sub.groupby("Family"):
        ftips = set(grp["Tip_Bouckaert2026"])
        froot = prune_tree(full_root, ftips)
        if froot is not None:
            if len(ftips) == 1:
                tname = next(iter(ftips))
                fam_bodies.append(f"{tname}:1.0")
            else:
                fam_bodies.append(to_newick(froot))
    forest_nwk = "data/trees/bouckaert2026_within_family_forest.nwk"
    with open(forest_nwk, "w", encoding="utf-8") as fh:
        fh.write(f"({','.join(fam_bodies)})UnlinkedRoot;")

    # 1. Topological stability check on both specifications
    tsi_df = sub[["Tip_Bouckaert2026", "Latitude", "Longitude", "Family"]].copy()
    for label, tpath in [
        ("Bouckaert 2026 Connected Global (226 tips)", pruned_nwk),
        ("Bouckaert 2026 Within-Family Forest (226 tips)", forest_nwk),
    ]:
        res = calculate_densities(
            data=tsi_df,
            id_col="Tip_Bouckaert2026",
            tree=tpath,
            coord_cols=["Latitude", "Longitude"],
            spatial_cats="Family",
            spatial_km=1000.0,
            verbose=False,
        )
        tsi, gam = res["topological_stability_index"], res["critical_horizon"]
        print(f"  {label}: TSI={tsi:.4f}, Gamma={gam:.4f}, Ratio={tsi/gam:.2f}x")

    # 2. Precompute full 226x226 within-family normalized patristic & spatial distance matrices
    tips_ordered = list(sub["Tip_Bouckaert2026"])
    d_phylo_raw = patristic_matrix(pruned_root, tips_ordered)
    fams_arr = sub["Family"].values
    n_all = len(sub)

    # Block-diagonal within-family phylogenetic correlation matrix (exp(-d_norm / 0.25))
    K_phylo_full = np.eye(n_all, dtype=float)
    for fam in np.unique(fams_arr):
        idx = np.where(fams_arr == fam)[0]
        if len(idx) > 1:
            block_d = d_phylo_raw[np.ix_(idx, idx)]
            max_d = np.max(block_d)
            d_norm = block_d / max_d if max_d > 0 else block_d
            K_phylo_full[np.ix_(idx, idx)] = np.exp(-d_norm / 0.25)

    lats = sub["Latitude"].astype(float).values
    lons = sub["Longitude"].astype(float).values
    d_space_full = haversine_km(lats[:, None], lons[:, None], lats[None, :], lons[None, :])
    K_space_full = np.exp(-d_space_full / 1000.0)

    # 3. Hypotheses to test in PyMC GP-GLMM
    models_spec = [
        ("para_neq_cross ~ Norm_Unilineal", "binomial", "Norm_Unilineal"),
        ("para_neq_cross ~ Norm_Matrilineal", "binomial", "Norm_Matrilineal"),
        ("para_neq_cross ~ Norm_Patrilineal", "binomial", "Norm_Patrilineal"),
        ("para_neq_cross ~ Norm_CrossCousin_Perm", "binomial", "Norm_CrossCousin_Perm"),
        ("sib_eq_cross ~ Norm_Bilateral", "bernoulli", "Norm_Bilateral"),
        ("sib_eq_cross ~ Norm_Neolocal", "bernoulli", "Norm_Neolocal"),
        ("sib_eq_cross ~ Norm_NoFirstCousin", "bernoulli", "Norm_NoFirstCousin"),
    ]

    summary_rows = []
    for title, lik, xcol in models_spec:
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

            # Hierarchical family random intercepts & slopes (non-centered)
            sigma_fam = pm.HalfNormal("sigma_fam", sigma=1.0, shape=2)
            z_fam = pm.Normal("z_fam", mu=0.0, sigma=1.0, shape=(2, n_fams))
            u_fam = sigma_fam[:, None] * z_fam

            # Phylogenetic & spatial Gaussian process random effects
            sigma_phylo = pm.HalfNormal("sigma_phylo", sigma=1.0)
            z_phylo = pm.Normal("z_phylo", mu=0.0, sigma=1.0, shape=n)
            f_phylo = sigma_phylo * pt.dot(L_phylo, z_phylo)

            sigma_space = pm.HalfNormal("sigma_space", sigma=1.0)
            z_space = pm.Normal("z_space", mu=0.0, sigma=1.0, shape=n)
            f_space = sigma_space * pt.dot(L_space, z_space)

            eta = alpha + u_fam[0, fam_codes] + (beta + u_fam[1, fam_codes]) * x_c + f_phylo + f_space

            if lik == "binomial":
                k_obs = sub.loc[valid, "Para_Neq_Cross_Num"].astype(int).values
                n_obs = sub.loc[valid, "Para_Neq_Cross_Den"].astype(int).values
                pm.Binomial("y", n=n_obs, logit_p=eta, observed=k_obs)
            else:
                y_obs = sub.loc[valid, "KB_Sib_Eq_Cross"].astype(int).values
                pm.Bernoulli("y", logit_p=eta, observed=y_obs)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                idata = pm.sample(
                    draws=1000,
                    tune=1000,
                    chains=4,
                    cores=4,
                    target_accept=0.92,
                    random_seed=42,
                    progressbar=True,
                )

        b_draws = idata.posterior["beta"].values.ravel()
        summ = az.summary(idata, var_names=["beta", "sigma_phylo", "sigma_space", "sigma_fam"], hdi_prob=0.94)
        p_gt_0 = float(np.mean(b_draws > 0.0))
        row = {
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
            "Sigma_Fam_Int": float(summ.loc["sigma_fam[0]", "mean"]),
            "Sigma_Fam_Slope": float(summ.loc["sigma_fam[1]", "mean"]),
            "Max_Rhat": float(summ["r_hat"].max()),
        }
        summary_rows.append(row)
        print(
            f"[DONE] {title:40s} | N={n} | beta={row['Beta_Mean']:+.3f} "
            f"[{row['HDI_3%']:+.3f}, {row['HDI_97%']:+.3f}] | P(>0)={p_gt_0:.3f} | Rhat={row['Max_Rhat']:.3f}"
        )

    out_df = pd.DataFrame(summary_rows)
    out_df.to_csv(OUT_SUMMARY, index=False)
    print(f"\nSaved {OUT_SUMMARY}")
    print(out_df.to_string(index=False))
