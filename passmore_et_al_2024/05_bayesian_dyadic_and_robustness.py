"""
05_bayesian_dyadic_and_robustness.py - Full-corpus Bayesian multi-membership dyadic LMM
using within-family group-mean-centered Bouckaert (2026) patristic divergence time, WAIC model
comparison, reliability (Kappa >= 0.40) & Tier 1 tip-match sensitivity checks, and Figures 1 & 3.
"""
import os
import re
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
import arviz as az

warnings.simplefilter("ignore")
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)
numpyro.set_platform("gpu")

BOUCKAERT_TREE = "data/global_mcc.tree"
PAIRED_CSV = "data/paired_data.csv"
EXT_A_ANNOT = "results/annotated_extA_song_hierarchy.csv"
EXT_C_ANNOT = "results/annotated_extC_ou_halflife_37lines.csv"
SENS_GP_CSV = "results/gpu_sens2_3d_spherical_hr_gp.csv"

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

def load_bouckaert_tree(path):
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
    body = tree_m.group(1) if tree_m else text.split(";", 1)[0]
    body = body[body.find("("):]
    body = re.sub(r"\[[^\]]*\]", "", body)
    body = re.sub(r"\s+", "", body)

    def repl(m):
        lead, raw_id, colon = m.group(1), m.group(2), m.group(3)
        full_lbl = translate.get(raw_id, raw_id)
        gc_m = re.search(r"([a-z]{4}[0-9]{4})", full_lbl)
        clean_lbl = gc_m.group(1) if gc_m else re.sub(r"[^A-Za-z0-9_]", "_", full_lbl)
        return f"{lead}{clean_lbl}{colon}"

    body = re.sub(r"([\(,])([^\s:\(\),]+)(:)", repl, body)
    tips = set(re.findall(r"[\(,]([a-z]{4}[0-9]{4}):", body))
    return parse_newick(body + ";"), tips

def patristic_matrix(root, tip_order):
    parent, blen = {}, {}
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
                dmat[i, j] = dmat[j, i] = d
    return dmat

def haversine_matrix(lat, lon):
    lat_r = np.radians(lat)[:, None]
    lon_r = np.radians(lon)[:, None]
    dlat = lat_r - lat_r.T
    dlon = lon_r - lon_r.T
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_r) * np.cos(lat_r.T) * np.sin(dlon / 2.0) ** 2
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

def build_within_family_centered_patristic(sub_soc, iu, D_b26_sub, b26_idx):
    """
    Center patristic divergence time within each language family so pw_d is strictly
    orthogonal to family identity, family sample size, and family crown age.
    """
    fams_i = sub_soc["Family_Clean"].values[iu[0]]
    fams_j = sub_soc["Family_Clean"].values[iu[1]]
    same_fam = (fams_i == fams_j)

    pw_raw = np.zeros(len(iu[0]), dtype=np.float64)
    gis = sub_soc["b26_glotto"].values
    pgcs = sub_soc["Phylo_GC"].values

    for idx in np.where(same_fam)[0]:
        i, j = iu[0][idx], iu[1][idx]
        gi, gj = gis[i], gis[j]
        dv = D_b26_sub[b26_idx[gi], b26_idx[gj]]
        if gi == gj and pgcs[i] != pgcs[j]:
            dv += 0.5
        pw_raw[idx] = dv

    pw_centered = np.zeros(len(iu[0]), dtype=np.float64)
    fam_series = pd.Series(fams_i[same_fam])
    raw_series = pd.Series(pw_raw[same_fam])
    fam_means = raw_series.groupby(fam_series).transform("mean").values
    centered_within = raw_series.values - fam_means
    sd_within = np.std(centered_within) + 1e-8
    pw_centered[same_fam] = centered_within / sd_within
    return same_fam.astype(np.float32), pw_centered.astype(np.float32)

def main():
    t0 = time.time()
    ext_c = pd.read_csv(EXT_C_ANNOT)
    hr_traits = sorted(ext_c[ext_c["Kappa_Set1"] >= 0.40]["Trait"].tolist())

    full_root, b26_tips = load_bouckaert_tree(BOUCKAERT_TREE)
    df_songs = pd.read_csv(PAIRED_CSV, low_memory=False)
    all_line_cols = [f"line_{i}" for i in range(1, 38)]
    for c in all_line_cols:
        df_songs[c] = pd.to_numeric(df_songs[c], errors="coerce")
    df_songs[all_line_cols] = df_songs[all_line_cols].fillna(df_songs[all_line_cols].median())

    meta_cols = [
        c for c in ["society_id", "Language_family", "Language_largersubfamily",
                    "Language_nearsubfamily", "Glottocode", "phylogeny.glottocode", "Society_latitude", "Society_longitude"]
        if c in df_songs.columns
    ]
    soc_meta = df_songs.sort_values("song_id").groupby("society_id", as_index=False).first()[meta_cols].copy()
    soc_meta["lat"] = pd.to_numeric(soc_meta["Society_latitude"], errors="coerce")
    soc_meta["lon"] = pd.to_numeric(soc_meta["Society_longitude"], errors="coerce")
    soc_meta = soc_meta.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    soc_meta["Family_Clean"] = soc_meta["Language_family"].fillna("Isolate").astype(str).str.strip()
    soc_meta["Phylo_GC"] = soc_meta["phylogeny.glottocode"].fillna(soc_meta["Glottocode"]).fillna("").astype(str).str.strip()

    direct_df = soc_meta[soc_meta["Phylo_GC"].isin(b26_tips)].copy()
    near_map = direct_df.groupby("Language_nearsubfamily")["Phylo_GC"].first().to_dict() if "Language_nearsubfamily" in direct_df else {}
    large_map = direct_df.groupby("Language_largersubfamily")["Phylo_GC"].first().to_dict() if "Language_largersubfamily" in direct_df else {}
    fam_map = direct_df.groupby("Family_Clean")["Phylo_GC"].first().to_dict()

    bridged_gcs, match_tiers = [], []
    for _, r in soc_meta.iterrows():
        gc = r["Phylo_GC"]
        if gc in b26_tips:
            bridged_gcs.append(gc)
            match_tiers.append("1_Direct_Bouckaert2026")
        elif "Language_nearsubfamily" in r and pd.notna(r["Language_nearsubfamily"]) and r["Language_nearsubfamily"] in near_map:
            bridged_gcs.append(near_map[r["Language_nearsubfamily"]])
            match_tiers.append("2_NearSubfamily_Bridge")
        elif "Language_largersubfamily" in r and pd.notna(r["Language_largersubfamily"]) and r["Language_largersubfamily"] in large_map:
            bridged_gcs.append(large_map[r["Language_largersubfamily"]])
            match_tiers.append("3_LargerSubfamily_Bridge")
        elif r["Family_Clean"] in fam_map and r["Family_Clean"] != "Isolate":
            bridged_gcs.append(fam_map[r["Family_Clean"]])
            match_tiers.append("4_Family_Bridge")
        else:
            bridged_gcs.append(None)
            match_tiers.append("5_Isolate_Unbridged")

    soc_meta["b26_glotto"] = bridged_gcs
    soc_meta["match_tier"] = match_tiers

    unique_b26 = sorted([g for g in soc_meta["b26_glotto"].dropna().unique()])
    D_b26_sub = patristic_matrix(prune_tree(full_root, set(unique_b26)), unique_b26)
    b26_idx = {g: i for i, g in enumerate(unique_b26)}

    def fit_dyadic_bayesian(sub_soc, trait_subset, label, run_waic=False):
        n_s = len(sub_soc)
        s_means = df_songs.groupby("society_id")[trait_subset].mean().loc[sub_soc["society_id"]].values
        s_std = (s_means - s_means.mean(axis=0)) / (s_means.std(axis=0) + 1e-8)
        D_m = np.sqrt(np.sum((s_std[:, None, :] - s_std[None, :, :]) ** 2, axis=-1))
        iu = np.triu_indices(n_s, k=1)
        y_d = (D_m[iu] - D_m[iu].mean()) / D_m[iu].std()

        sf_d, pw_d = build_within_family_centered_patristic(sub_soc, iu, D_b26_sub, b26_idx)
        D_g = haversine_matrix(sub_soc["lat"].values, sub_soc["lon"].values)
        gl_d = np.log1p(D_g[iu])
        gl_d = (gl_d - gl_d.mean()) / gl_d.std()

        ii_j = jnp.array(iu[0], dtype=jnp.int32)
        ij_j = jnp.array(iu[1], dtype=jnp.int32)
        yd_j = jnp.array(y_d, dtype=jnp.float32)
        sf_j = jnp.array(sf_d, dtype=jnp.float32)
        pw_j = jnp.array(pw_d, dtype=jnp.float32)
        gl_j = jnp.array(gl_d, dtype=jnp.float32)

        def model(use_anc=True, use_geo=True):
            alpha = numpyro.sample("alpha", dist.Normal(0.0, 0.5))
            b_sf = numpyro.sample("b_same_fam", dist.Normal(0.0, 0.5)) if use_anc else 0.0
            b_pw = numpyro.sample("b_phylo_within", dist.Normal(0.0, 0.5)) if use_anc else 0.0
            b_gl = numpyro.sample("b_geo_log", dist.Normal(0.0, 0.5)) if use_geo else 0.0
            s_soc = numpyro.sample("sigma_soc", dist.HalfNormal(0.5))
            z_soc = numpyro.sample("z_soc", dist.Normal(0.0, 1.0).expand([n_s]))
            u_soc = s_soc * z_soc
            s_eps = numpyro.sample("sigma_eps", dist.HalfNormal(0.5))
            mu = alpha + b_sf * sf_j + b_pw * pw_j + b_gl * gl_j + u_soc[ii_j] + u_soc[ij_j]
            numpyro.sample("obs", dist.Normal(mu, s_eps), obs=yd_j)

        waic_rows = []
        if run_waic:
            for m_name, ua, ug in [
                ("1. Geography Only", False, True),
                ("2. Bouckaert (2026) Ancestry Only", True, False),
                ("3. Joint Spatial + Bouckaert (2026)", True, True),
            ]:
                mcmc = MCMC(
                    NUTS(model, target_accept_prob=0.85),
                    num_warmup=700,
                    num_samples=900,
                    num_chains=2,
                    chain_method="vectorized",
                    progress_bar=True,
                )
                mcmc.run(jax.random.PRNGKey(42), use_anc=ua, use_geo=ug)
                idata = az.from_numpyro(mcmc)
                w_res = az.waic(idata)
                waic_rows.append({
                    "Model": m_name,
                    "N_Societies": n_s,
                    "N_Dyads": len(iu[0]),
                    "ELPD_WAIC": round(float(w_res.elpd_waic), 1),
                    "SE": round(float(w_res.se), 1),
                    "p_WAIC": round(float(w_res.p_waic), 1),
                })
                if ua and ug:
                    joint_idata = idata
                    joint_samples = mcmc.get_samples()
        else:
            mcmc = MCMC(
                NUTS(model, target_accept_prob=0.85),
                num_warmup=700,
                num_samples=900,
                num_chains=2,
                chain_method="vectorized",
                progress_bar=True,
            )
            mcmc.run(jax.random.PRNGKey(123), use_anc=True, use_geo=True)
            joint_idata = az.from_numpyro(mcmc)
            joint_samples = mcmc.get_samples()

        summ = az.summary(
            joint_idata,
            var_names=["b_same_fam", "b_phylo_within", "b_geo_log", "sigma_soc", "sigma_eps"],
            hdi_prob=0.94,
        )
        summ["P_Gt_0"] = [float(np.mean(np.array(joint_samples[p]) > 0)) for p in summ.index]
        summ_df = summ.reset_index().rename(columns={"index": "Parameter"})
        summ_df["Sensitivity_Regime"] = label
        summ_df["N_Societies"] = n_s
        summ_df["N_Dyads"] = len(iu[0])
        return summ_df, waic_rows

    b26_all = soc_meta.dropna(subset=["b26_glotto"]).reset_index(drop=True)
    b26_tier1 = b26_all[b26_all["match_tier"] == "1_Direct_Bouckaert2026"].reset_index(drop=True)

    base_post, waic_list = fit_dyadic_bayesian(b26_all, all_line_cols, "Baseline: All 37 Traits (n=925)", run_waic=True)
    comp_df = pd.DataFrame(waic_list)
    comp_df["Delta_ELPD_vs_Best"] = comp_df["ELPD_WAIC"] - comp_df["ELPD_WAIC"].max()
    comp_df.to_csv("results/gpu_extB_dyadic_model_comparison.csv", index=False)
    base_post.to_csv("results/gpu_extB_dyadic_joint_posterior.csv", index=False)

    sA, _ = fit_dyadic_bayesian(b26_all, hr_traits, "A. High-Reliability Traits Only (Kappa>=0.40, 26 traits)")
    sB, _ = fit_dyadic_bayesian(b26_tier1, all_line_cols, "B. Direct Bouckaert (2026) Tip Matches Only (Tier 1, n=632)")
    sC, _ = fit_dyadic_bayesian(b26_tier1, hr_traits, "C. Strictest Double-Filter: Tier 1 Tips + Kappa>=0.40 (26 traits)")

    sens_all = pd.concat([sA, sB, sC], ignore_index=True)
    sens_out = sens_all[["Sensitivity_Regime", "N_Societies", "N_Dyads", "Parameter", "mean", "hdi_3%", "hdi_97%", "P_Gt_0", "r_hat"]].copy()
    sens_out.columns = ["Sensitivity_Regime", "N_Societies", "N_Dyads", "Parameter", "Mean", "HDI_3%", "HDI_97%", "P_Gt_0", "R_hat"]
    sens_out.to_csv("results/gpu_sensitivity_checks.csv", index=False)

    print("\n" + "=" * 92)
    print("UPDATED FULL-CORPUS & SENSITIVITY POSTERIORS (Within-Family Centered Patristic Time)")
    print("=" * 92)
    full_tab = pd.concat([base_post[["Sensitivity_Regime", "N_Societies", "N_Dyads", "Parameter", "mean", "hdi_3%", "hdi_97%", "P_Gt_0", "r_hat"]].rename(
        columns={"mean": "Mean", "hdi_3%": "HDI_3%", "hdi_97%": "HDI_97%", "r_hat": "R_hat"}
    ), sens_out], ignore_index=True)
    print(full_tab[full_tab["Parameter"] != "sigma_eps"].to_string(index=False))

    # =========================================================================
    # Refresh Figure 1 & Figure 3 at 300 DPI
    # =========================================================================
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })

    # FIGURE 1
    ext_a = pd.read_csv(EXT_A_ANNOT)
    fig = plt.figure(figsize=(16.2, 6.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.32], height_ratios=[1.0, 1.15], hspace=0.46, wspace=0.62)

    ax_waic = fig.add_subplot(gs[0, 0])
    comp_plot = comp_df.sort_values("Delta_ELPD_vs_Best", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(comp_plot))
    bars = ax_waic.barh(y_pos, comp_plot["Delta_ELPD_vs_Best"], color=["#B0B8C4", "#5B8FA8", "#1B4965"], height=0.56)
    ax_waic.axvline(0, color="#111111", lw=1.0, ls="--")
    ax_waic.set_yticks(y_pos)
    ax_waic.set_yticklabels(["Bouckaert (2026)\nAncestry Only", "Geography Only\n(Log Haversine)", "Joint Spatial +\nBouckaert (2026)"])
    ax_waic.set_xlabel(r"$\Delta\mathrm{ELPD}_{\mathrm{WAIC}}$ vs. Best Model (Higher = Better)")
    ax_waic.set_title("A. Full-Corpus Predictive Model Comparison\n(n = 925 Societies; 427,350 Dyads)", fontweight="bold", loc="left")
    ax_waic.set_xlim(-6000, 1450)
    for bar, val in zip(bars, comp_plot["Delta_ELPD_vs_Best"]):
        if abs(val) < 0.1:
            ax_waic.text(120, bar.get_y() + bar.get_height() / 2, "0.0 (Best)", va="center", ha="left", fontsize=8.5, fontweight="bold")
        elif val > -1000:
            ax_waic.text(val - 120, bar.get_y() + bar.get_height() / 2, f"{val:,.1f}", va="center", ha="right", fontsize=8.5, fontweight="bold")
        else:
            ax_waic.text(val + 160, bar.get_y() + bar.get_height() / 2, f"{val:,.1f}", va="center", ha="left", fontsize=8.5, fontweight="bold", color="white")

    ax_post = fig.add_subplot(gs[1, 0])
    param_labels = {
        "b_same_fam": "Same Language Family\n(Macro-Homology)",
        "b_phylo_within": "Within-Family Patristic\nTime (Bouckaert 2026)",
        "b_geo_log": "Log Geographic Distance\n(Spatial Isolation)",
        "sigma_soc": "Society Random Effect\n(Cultural Inertia SD)",
    }
    p_sub = base_post[base_post["Parameter"].isin(param_labels.keys())].copy()
    p_sub["Order"] = p_sub["Parameter"].map({"b_same_fam": 3, "b_phylo_within": 2, "b_geo_log": 1, "sigma_soc": 0})
    p_sub = p_sub.sort_values("Order").reset_index(drop=True)

    ax_post.axvline(0, color="#666666", lw=1.0, ls=":")
    for idx, r in p_sub.iterrows():
        c_pt = "#D95F02" if r["Parameter"] == "b_same_fam" else ("#7570B3" if r["Parameter"] == "b_phylo_within" else "#1B9E77")
        ax_post.plot([r["hdi_3%"], r["hdi_97%"]], [idx, idx], color=c_pt, lw=2.8, solid_capstyle="round")
        ax_post.scatter([r["mean"]], [idx], color=c_pt, s=55, zorder=4)
        ax_post.text(r["hdi_97%"] + 0.025, idx, f"{r['mean']:+.3f} [{r['hdi_3%']:+.3f}, {r['hdi_97%']:+.3f}]", va="center", fontsize=8.2)
    ax_post.set_yticks(np.arange(len(p_sub)))
    ax_post.set_yticklabels([param_labels[p] for p in p_sub["Parameter"]])
    ax_post.set_xlim(-0.22, 0.96)
    ax_post.set_xlabel("Standardized Posterior Effect Size (94% HDI)")
    ax_post.set_title("B. Joint Dyadic LMM Posterior Effects\n(Macro-Homology vs. Within-Family Divergence)", fontweight="bold", loc="left")

    ax_hier = fig.add_subplot(gs[:, 1])
    ext_a_plot = ext_a.iloc[::-1].reset_index(drop=True)
    y_h = np.arange(len(ext_a_plot))
    comp_cols = [
        ("Var_Phylo_B26_%", "#D95F02", "Bouckaert (2026) Patristic"),
        ("Var_Family_%", "#E6AB02", "Language Family"),
        ("Var_Spatial_%", "#1B9E77", "Spatial Diffusion (Matérn-3/2)"),
        ("Var_Society_Inertia_%", "#386CB0", "Society Cultural Inertia"),
        ("Var_WithinSoc_Song_%", "#CBD5E1", "Within-Society Song Diversity"),
    ]
    left = np.zeros(len(ext_a_plot))
    for col, color, label in comp_cols:
        vals = ext_a_plot[col].values
        ax_hier.barh(y_h, vals, left=left, color=color, height=0.68, label=label, edgecolor="white", linewidth=0.5)
        for i, v in enumerate(vals):
            if v >= 7.5:
                txt_col = "#111111" if col in ("Var_WithinSoc_Song_%", "Var_Family_%") else "white"
                ax_hier.text(
                    left[i] + v / 2.0,
                    i,
                    f"{v:.1f}%",
                    va="center",
                    ha="center",
                    fontsize=7.8,
                    fontweight="bold",
                    color=txt_col,
                )
        left += vals
    ax_hier.set_yticks(y_h)
    ax_hier.set_yticklabels(
        [f"{r['Short_Label']} ({r['Trait']})" if str(r["Trait"]).startswith("line_") else r["Short_Label"] for _, r in ext_a_plot.iterrows()]
    )
    ax_hier.set_xlim(0, 100)
    ax_hier.set_xlabel("Percentage of Total Song-Level Variance (%)")
    ax_hier.set_title("C. Hierarchical 3-Tier Variance Decomposition\nAcross All 5,470 Songs (n = 949 Societies)", fontweight="bold", loc="left")
    ax_hier.legend(loc="upper center", bbox_to_anchor=(0.48, -0.10), ncol=3, frameon=False, fontsize=8.5)
    fig.savefig("figures/fig1_full_corpus_bayesian_and_song_hierarchy.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # FIGURE 3
    sens_gp = pd.read_csv(SENS_GP_CSV).merge(pd.read_csv(EXT_C_ANNOT)[["Trait", "Short_Label"]], on="Trait", how="left")
    fig3, (ax_for, ax_gp) = plt.subplots(
        1, 2, figsize=(16.4, 6.6), gridspec_kw={"width_ratios": [1.15, 1.05], "wspace": 0.52}
    )

    regimes = [
        "Baseline: All 37 Traits (n=925)",
        "A. High-Reliability Traits Only (Kappa>=0.40, 26 traits)",
        "B. Direct Bouckaert (2026) Tip Matches Only (Tier 1, n=632)",
        "C. Strictest Double-Filter: Tier 1 Tips + Kappa>=0.40 (26 traits)",
    ]
    reg_labels = [
        "Baseline: All 37 Traits (n=925 soc, 427,350 dyads)",
        "Sens. A: Kappa ≥ 0.40 (26 Traits, n=925 soc)",
        "Sens. B: Tier 1 Direct Tips Only (n=632 soc)",
        "Sens. C: Tier 1 Tips + Kappa ≥ 0.40 (n=632 soc)",
    ]
    reg_colors = ["#64748B", "#2563EB", "#D97706", "#059669"]
    offsets_y = [0.24, 0.08, -0.08, -0.24]
    param_order = ["b_same_fam", "b_phylo_within", "b_geo_log", "sigma_soc"]

    ax_for.axvline(0.0, color="#444444", lw=1.0, ls=":")
    for p_idx, p_name in enumerate(reversed(param_order)):
        for reg, r_lbl, col, dy in zip(regimes, reg_labels, reg_colors, offsets_y):
            sub = full_tab[(full_tab["Parameter"] == p_name) & (full_tab["Sensitivity_Regime"] == reg)]
            row = sub.iloc[0]
            y_val = p_idx + dy
            ax_for.plot([row["HDI_3%"], row["HDI_97%"]], [y_val, y_val], color=col, lw=2.3, solid_capstyle="round")
            ax_for.scatter([row["Mean"]], [y_val], color=col, s=42, zorder=4, label=(r_lbl if p_idx == 0 else None))
            ax_for.text(
                row["HDI_97%"] + 0.015,
                y_val,
                f"{row['Mean']:+.3f}",
                va="center",
                ha="left",
                fontsize=7.6,
                color=col,
                fontweight="bold",
            )

    ax_for.set_yticks(np.arange(len(param_order)))
    ax_for.set_yticklabels([param_labels[p] for p in reversed(param_order)])
    ax_for.set_xlim(-0.22, 0.72)
    ax_for.set_xlabel("Standardized Posterior Effect Size (94% HDI)")
    ax_for.set_title(
        "A. Bayesian Dyadic Posterior Stability Across Robustness Filters\n"
        "(Within-Family Centered Bouckaert 2026 Patristic Time)",
        fontweight="bold",
        loc="left",
    )
    ax_for.legend(loc="upper center", bbox_to_anchor=(0.48, -0.12), ncol=2, frameon=False, fontsize=8.0)

    pc_map = {
        "HR_Song_PC1": "HR Song PC1 (Global Axis 1)",
        "HR_Song_PC2": "HR Song PC2 (Polyphony / Vocal)",
        "HR_Song_PC3": "HR Song PC3 (Rhythm / Texture)",
    }
    sens_gp["Display_Label"] = sens_gp.apply(
        lambda r: pc_map[r["Trait"]] if r["Trait"] in pc_map else f"{r['Short_Label']} ({r['Trait']})",
        axis=1,
    )
    gp_plot = sens_gp.iloc[::-1].reset_index(drop=True)
    y_g = np.arange(len(gp_plot))
    comp_cols_3d = [
        ("Var_Phylo_B26_%", "#D95F02", "Bouckaert (2026) Patristic"),
        ("Var_Family_%", "#E6AB02", "Language Family"),
        ("Var_Spatial_3D_%", "#1B9E77", "3D Spherical Spatial GP (S²)"),
        ("Var_Soc_Inertia_%", "#386CB0", "Society Cultural Inertia"),
        ("Var_WithinSoc_Song_%", "#CBD5E1", "Within-Society Song Diversity"),
    ]
    left = np.zeros(len(gp_plot))
    for col, color, label in comp_cols_3d:
        vals = gp_plot[col].values
        ax_gp.barh(y_g, vals, left=left, color=color, height=0.64, label=label, edgecolor="white", linewidth=0.5)
        for i, v in enumerate(vals):
            if v >= 7.0:
                txt_col = "#111111" if col in ("Var_WithinSoc_Song_%", "Var_Family_%") else "white"
                ax_gp.text(
                    left[i] + v / 2.0,
                    i,
                    f"{v:.1f}%",
                    va="center",
                    ha="center",
                    fontsize=7.8,
                    fontweight="bold",
                    color=txt_col,
                )
        left += vals

    ax_gp.set_yticks(y_g)
    ax_gp.set_yticklabels(gp_plot["Display_Label"])
    ax_gp.set_xlim(0, 100)
    ax_gp.set_xlabel("Percentage of Total Song-Level Variance (%)")
    ax_gp.set_title(
        "B. 3D Spherical Spatial GP (S² Chord Distance) on High-κ Traits\n"
        "(5,470 Songs Across 949 Societies; Kappa ≥ 0.40 Subset)",
        fontweight="bold",
        loc="left",
    )
    ax_gp.legend(loc="upper center", bbox_to_anchor=(0.48, -0.12), ncol=3, frameon=False, fontsize=8.0)

    fig3.savefig("figures/fig3_sensitivity_forest_and_3d_gp.png", dpi=300, bbox_inches="tight")
    plt.close(fig3)
    print(f"\nCompleted Simpson-reversal fix & updated Figures 1 & 3 in {time.time() - t0:.1f}s!")

if __name__ == "__main__":
    main()
