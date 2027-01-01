"""
04_bayesian_glmm_and_modularity.py - GPU-accelerated (NumPyro NUTS) Bayesian multi-membership
dyadic LMM testing macro-family homology vs. within-family centered EDGE6635 patristic
divergence across global grammatical distance, generating Figure 3.
"""
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
import arviz as az

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)
numpyro.set_platform("gpu")

t0 = time.time()
Y_df = pd.read_csv("data/Y_aligned.tsv", sep="\t", index_col=0)
meta_df = pd.read_csv("data/languages_meta.tsv", sep="\t").set_index("Language_level_ID").loc[Y_df.index]
npz = np.load("data/cov_matrices.npz", allow_pickle=True)
P_raw = npz["P_raw"]

Y_mat = Y_df.values.astype(np.float64)
col_means = np.nanmean(Y_mat, axis=0)
Y_imp = np.where(np.isnan(Y_mat), col_means[None, :], Y_mat)
Y_std = (Y_imp - Y_imp.mean(axis=0)) / (Y_imp.std(axis=0) + 1e-8)

# Subsample 450 languages (101,025 dyads) across global families for fast GPU NUTS
np.random.seed(42)
sub_idx = np.sort(np.random.choice(len(meta_df), size=450, replace=False))
sub_meta = meta_df.iloc[sub_idx].reset_index()
Y_sub = Y_std[sub_idx]
P_sub = P_raw[np.ix_(sub_idx, sub_idx)]

diag_p = np.diag(P_sub)
D_pat = np.maximum(diag_p[:, None] + diag_p[None, :] - 2.0 * P_sub, 0.0)

lat_r = np.radians(sub_meta["Latitude"].values)[:, None]
lon_r = np.radians(sub_meta["Longitude"].values)[:, None]
dlat = lat_r - lat_r.T
dlon = lon_r - lon_r.T
a_hav = np.sin(dlat / 2.0) ** 2 + np.cos(lat_r) * np.cos(lat_r.T) * np.sin(dlon / 2.0) ** 2
D_geo = 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(a_hav, 0.0, 1.0)))

D_gram = np.sqrt(np.sum((Y_sub[:, None, :] - Y_sub[None, :, :]) ** 2, axis=-1))

n_s = len(sub_meta)
iu = np.triu_indices(n_s, k=1)
y_d = (D_gram[iu] - D_gram[iu].mean()) / D_gram[iu].std()

fams_i = sub_meta["Family_Clean"].values[iu[0]]
fams_j = sub_meta["Family_Clean"].values[iu[1]]
same_fam = (fams_i == fams_j) & (fams_i != "Isolate")

pw_raw = D_pat[iu]
pw_centered = np.zeros_like(pw_raw)
fam_series = pd.Series(fams_i[same_fam])
raw_series = pd.Series(pw_raw[same_fam])
centered_within = raw_series.values - raw_series.groupby(fam_series).transform("mean").values
pw_centered[same_fam] = centered_within / (np.std(centered_within) + 1e-8)

gl_d = np.log1p(D_geo[iu])
gl_d = (gl_d - gl_d.mean()) / gl_d.std()

ii_j = jnp.array(iu[0], dtype=jnp.int32)
ij_j = jnp.array(iu[1], dtype=jnp.int32)
yd_j = jnp.array(y_d, dtype=jnp.float32)
sf_j = jnp.array(same_fam.astype(np.float32))
pw_j = jnp.array(pw_centered.astype(np.float32))
gl_j = jnp.array(gl_d.astype(np.float32))

def dyadic_model(use_anc=True, use_geo=True):
    alpha = numpyro.sample("alpha", dist.Normal(0.0, 0.5))
    b_sf = numpyro.sample("b_same_fam", dist.Normal(0.0, 0.5)) if use_anc else 0.0
    b_pw = numpyro.sample("b_phylo_within", dist.Normal(0.0, 0.5)) if use_anc else 0.0
    b_gl = numpyro.sample("b_geo_log", dist.Normal(0.0, 0.5)) if use_geo else 0.0
    s_lg = numpyro.sample("sigma_lang", dist.HalfNormal(0.5))
    z_lg = numpyro.sample("z_lang", dist.Normal(0.0, 1.0).expand([n_s]))
    u_lg = s_lg * z_lg
    s_eps = numpyro.sample("sigma_eps", dist.HalfNormal(0.5))
    mu = alpha + b_sf * sf_j + b_pw * pw_j + b_gl * gl_j + u_lg[ii_j] + u_lg[ij_j]
    numpyro.sample("obs", dist.Normal(mu, s_eps), obs=yd_j)

waic_rows = []
for m_name, ua, ug in [
    ("1. Geography Only", False, True),
    ("2. EDGE6635 Ancestry Only", True, False),
    ("3. Joint Spatial + EDGE6635", True, True),
]:
    mcmc = MCMC(NUTS(dyadic_model, target_accept_prob=0.85), num_warmup=500, num_samples=700, num_chains=2, chain_method="vectorized", progress_bar=False)
    mcmc.run(jax.random.PRNGKey(42), use_anc=ua, use_geo=ug)
    idata = az.from_numpyro(mcmc)
    w = az.waic(idata)
    waic_rows.append({
        "Model": m_name,
        "N_Languages": n_s,
        "N_Dyads": len(iu[0]),
        "ELPD_WAIC": round(float(w.elpd_waic), 1),
        "SE": round(float(w.se), 1),
    })
    if ua and ug:
        joint_idata = idata
        joint_samples = mcmc.get_samples()

waic_df = pd.DataFrame(waic_rows)
waic_df["Delta_ELPD_vs_Best"] = waic_df["ELPD_WAIC"] - waic_df["ELPD_WAIC"].max()
waic_df.to_csv("results/bayesian_waic_comparison.csv", index=False)

post_df = az.summary(joint_idata, var_names=["b_same_fam", "b_phylo_within", "b_geo_log", "sigma_lang", "sigma_eps"], hdi_prob=0.94).reset_index().rename(columns={"index": "Parameter"})
post_df["P_Gt_0"] = [float(np.mean(np.array(joint_samples[p]) > 0)) for p in post_df["Parameter"]]
post_df.to_csv("results/bayesian_dyadic_posterior.csv", index=False)

print("\n=== BAYESIAN DYADIC WAIC COMPARISON ===")
print(waic_df.to_string(index=False))
print("\n=== JOINT POSTERIOR SUMMARY ===")
print(post_df[["Parameter", "mean", "hdi_3%", "hdi_97%", "P_Gt_0", "r_hat"]].to_string(index=False))

plt.rcParams.update({"font.sans-serif": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.6), dpi=300, gridspec_kw={"wspace": 0.42})

w_plot = waic_df.sort_values("Delta_ELPD_vs_Best", ascending=True).reset_index(drop=True)
y_w = np.arange(len(w_plot))
bars = ax1.barh(y_w, w_plot["Delta_ELPD_vs_Best"], color=["#94A3B8", "#3B82F6", "#1E3A8A"], height=0.52)
ax1.axvline(0, color="#111111", ls="--", lw=1.0)
ax1.set_yticks(y_w)
ax1.set_yticklabels(w_plot["Model"])
ax1.set_xlabel("ΔELPD_WAIC vs. Best Model (Higher = Better)")
ax1.set_title("A. Bayesian Predictive Model Comparison\n(450 Languages; 101,025 Dyads)", fontweight="bold", loc="left")
for bar, val in zip(bars, w_plot["Delta_ELPD_vs_Best"]):
    ax1.text(val + (150 if val < 0 else 80), bar.get_y() + bar.get_height() / 2, f"{val:,.1f}", va="center", fontsize=8.5, fontweight="bold")

p_labels = {
    "b_same_fam": "Same Language Family\n(Macro-Homology)",
    "b_phylo_within": "Within-Family Patristic\nTime (EDGE6635)",
    "b_geo_log": "Log Geographic Distance\n(Haversine Isolation)",
    "sigma_lang": "Language Random Effect\n(Structural Inertia SD)",
}
p_sub = post_df[post_df["Parameter"].isin(p_labels)].iloc[::-1].reset_index(drop=True)
ax2.axvline(0, color="#666666", ls=":", lw=1.0)
for idx, r in p_sub.iterrows():
    col = "#D95F02" if "fam" in r["Parameter"] else ("#7570B3" if "phylo" in r["Parameter"] else "#1B9E77")
    ax2.plot([r["hdi_3%"], r["hdi_97%"]], [idx, idx], color=col, lw=2.8)
    ax2.scatter([r["mean"]], [idx], color=col, s=55, zorder=4)
    ax2.text(r["hdi_97%"] + 0.02, idx, f"{r['mean']:+.3f} [{r['hdi_3%']:+.3f}, {r['hdi_97%']:+.3f}]", va="center", fontsize=8.3)
ax2.set_yticks(np.arange(len(p_sub)))
ax2.set_yticklabels([p_labels[p] for p in p_sub["Parameter"]])
ax2.set_xlim(-0.95, 0.92)
ax2.set_xlabel("Standardized Posterior Effect Size (94% HDI)")
ax2.set_title("B. Joint Bayesian Dyadic Posterior Effects\n(Controlling for Crossed Language Random Effects)", fontweight="bold", loc="left")

plt.savefig("figures/fig3_bayesian_glmm_and_sensitivity.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Completed 04_bayesian_glmm_and_modularity.py in {time.time() - t0:.1f}s!")
