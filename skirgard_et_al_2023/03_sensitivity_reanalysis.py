"""
03_sensitivity_reanalysis.py - GPU-accelerated (JAX) sensitivity reanalysis of Skirgård et al. (2023):
1. Compares EDGE6635 variance components (n=1,404) across Euclidean degrees vs. spherical Haversine km
   vs. tip-only diagonal scaling.
2. Estimates calendar-time Ornstein-Uhlenbeck (OU) evolutionary half-lives (t_1/2 in kyr) and
   phylogenetic vs. spatial variance shares on the time-calibrated Bouckaert (2026) MCC phylogeny
   across all 113 Grambank features.
"""
import os
import re
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)
print("JAX devices:", jax.devices())

Y_df = pd.read_csv("data/Y_aligned.tsv", sep="\t", index_col=0)
meta_df = pd.read_csv("data/languages_meta.tsv", sep="\t").set_index("Language_level_ID").loc[Y_df.index]
params_df = pd.read_csv("data/parameters_binary.tsv", sep="\t")
npz = np.load("data/cov_matrices.npz", allow_pickle=True)
tips = list(npz["tips"])

P_raw_np = npz["P_raw"].astype(np.float32)
P_tip_np = npz["P_tip_std"].astype(np.float32)
S_deg_np = npz["S_deg_std"].astype(np.float32)
S_km_np = npz["S_km_std"].astype(np.float32)
node_inclusive_scale = np.float32(npz["node_inclusive_scale"])
P_node_np = P_raw_np / node_inclusive_scale

N = len(tips)
EYE = jnp.eye(N, dtype=jnp.float32)
P_tip_j = jnp.asarray(P_tip_np)
S_deg_j = jnp.asarray(S_deg_np)
S_km_j = jnp.asarray(S_km_np)
P_node_j = jnp.asarray(P_node_np)


def nll_fixed_kernels(log_vars, y_pad, mask, P, S, eye_mat):
    vp, vs, ve = jnp.exp(log_vars) + 1e-5
    V = vp * P + vs * S + ve * eye_mat
    m2d = mask[:, None] * mask[None, :]
    V_masked = jnp.where(m2d > 0.5, V, eye_mat)
    L = jnp.linalg.cholesky(V_masked)
    logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(L)) * mask)
    Vinv_y = jax.scipy.linalg.cho_solve((L, True), y_pad[:, None])
    Vinv_m = jax.scipy.linalg.cho_solve((L, True), mask[:, None])
    mu = (mask[None, :] @ Vinv_y) / (mask[None, :] @ Vinv_m)
    r = ((y_pad - jnp.squeeze(mu)) * mask)[:, None]
    Vinv_r = jax.scipy.linalg.cho_solve((L, True), r)
    return 0.5 * (logdet + jnp.squeeze(r.T @ Vinv_r))


@jax.jit
def fit_vc_edge(y_pad, mask, P, S):
    val_and_grad = jax.value_and_grad(lambda th, yp, m: nll_fixed_kernels(th, yp, m, P, S, EYE))
    params = jnp.log(jnp.array([0.3, 0.3, 0.3], dtype=jnp.float32))
    m = jnp.zeros_like(params)
    v = jnp.zeros_like(params)
    lr = jnp.float32(0.12)

    def step(carry, t):
        params, m, v = carry
        loss, g = val_and_grad(params, y_pad, mask)
        valid = jnp.isfinite(loss) & jnp.all(jnp.isfinite(g))
        m_new = 0.9 * m + 0.1 * g
        v_new = 0.999 * v + 0.001 * (g ** 2)
        m_hat = m_new / (1.0 - 0.9 ** t)
        v_hat = v_new / (1.0 - 0.999 ** t)
        p_new = params - lr * m_hat / (jnp.sqrt(v_hat) + 1e-6)
        p_fb = params + jnp.array([0.0, 0.0, 0.2], dtype=jnp.float32)
        return (jnp.where(valid, p_new, p_fb), jnp.where(valid, m_new, m), jnp.where(valid, v_new, v)), None

    (params_opt, _, _), _ = jax.lax.scan(step, (params, m, v), jnp.arange(1, 91, dtype=jnp.float32))
    vars_opt = jnp.exp(params_opt) + 1e-5
    return vars_opt / jnp.sum(vars_opt)


class Node:
    def __init__(self, name="", length=0.0, children=None):
        self.name = name
        self.length = length
        self.children = children if children is not None else []


def parse_newick(s):
    s = s.strip().rstrip(";")
    tokens = re.findall(r"\(|\)|,|:|[^\s(),:;]+", s)
    idx = 0

    def parse_subtree():
        nonlocal idx
        node = Node()
        if tokens[idx] == "(":
            idx += 1
            while True:
                node.children.append(parse_subtree())
                if tokens[idx] == ",":
                    idx += 1
                elif tokens[idx] == ")":
                    idx += 1
                    break
        if idx < len(tokens) and tokens[idx] not in (",", ")", ":"):
            node.name = tokens[idx]
            idx += 1
        if idx < len(tokens) and tokens[idx] == ":":
            idx += 1
            node.length = float(tokens[idx])
            idx += 1
        return node

    return parse_subtree()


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
    dmat = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        ai = anc[tip_order[i]]
        for j in range(i + 1, n):
            aj = anc[tip_order[j]]
            common = ai.keys() & aj.keys()
            if common:
                d = min(ai[c] + aj[c] for c in common)
                dmat[i, j] = dmat[j, i] = d
    return dmat

with open("data/Bouckaert2026_pruned.nwk") as fh:
    b26_text = fh.read()
b26_root = parse_newick(b26_text)

b26_tip_set = set(re.findall(r"[\(,]([a-z]{4}[0-9]{4}):", b26_text))
b26_tips = [t for t in tips if t in b26_tip_set]
b26_idx_in_1404 = [tips.index(t) for t in b26_tips]
N_b26 = len(b26_tips)
print(f"Building Bouckaert (2026) calendar patristic matrix (N={N_b26} languages)...")

D_b26_kyr = patristic_matrix(b26_root, b26_tips)
if np.max(D_b26_kyr) > 500.0:
    D_b26_kyr = D_b26_kyr / 1000.0

S_b26_km = S_km_np[np.ix_(b26_idx_in_1404, b26_idx_in_1404)]
D_b26_j = jnp.asarray(D_b26_kyr)
S_b26_j = jnp.asarray(S_b26_km)
EYE_b26 = jnp.eye(N_b26, dtype=jnp.float32)


def nll_ou_b26(theta, y_pad, mask):
    s_ou = jnp.exp(theta[0]) + 1e-5
    alpha = jnp.exp(theta[1])
    s_sp = jnp.exp(theta[2]) + 1e-5
    s_e = jnp.exp(theta[3]) + 1e-5
    K_ou = jnp.exp(-alpha * D_b26_j)
    V = s_ou * K_ou + s_sp * S_b26_j + s_e * EYE_b26
    m2d = mask[:, None] * mask[None, :]
    V_masked = jnp.where(m2d > 0.5, V, EYE_b26)
    L = jnp.linalg.cholesky(V_masked)
    logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(L)) * mask)
    Vinv_y = jax.scipy.linalg.cho_solve((L, True), y_pad[:, None])
    Vinv_m = jax.scipy.linalg.cho_solve((L, True), mask[:, None])
    mu = (mask[None, :] @ Vinv_y) / (mask[None, :] @ Vinv_m)
    r = ((y_pad - jnp.squeeze(mu)) * mask)[:, None]
    Vinv_r = jax.scipy.linalg.cho_solve((L, True), r)
    return 0.5 * (logdet + jnp.squeeze(r.T @ Vinv_r))


@jax.jit
def fit_ou_b26(y_pad, mask):
    val_and_grad = jax.value_and_grad(nll_ou_b26)
    params = jnp.array([-0.5, -1.5, -2.0, -1.0], dtype=jnp.float32)
    m = jnp.zeros_like(params)
    v = jnp.zeros_like(params)
    lr = jnp.float32(0.10)

    def step(carry, t):
        params, m, v = carry
        loss, g = val_and_grad(params, y_pad, mask)
        valid = jnp.isfinite(loss) & jnp.all(jnp.isfinite(g))
        m_new = 0.9 * m + 0.1 * g
        v_new = 0.999 * v + 0.001 * (g ** 2)
        m_hat = m_new / (1.0 - 0.9 ** t)
        v_hat = v_new / (1.0 - 0.999 ** t)
        p_new = params - lr * m_hat / (jnp.sqrt(v_hat) + 1e-6)
        p_fb = params + jnp.array([0.0, 0.0, 0.0, 0.2], dtype=jnp.float32)
        return (jnp.where(valid, p_new, p_fb), jnp.where(valid, m_new, m), jnp.where(valid, v_new, v)), None

    (p_opt, _, _), _ = jax.lax.scan(step, (params, m, v), jnp.arange(1, 101, dtype=jnp.float32))
    s_ou = jnp.exp(p_opt[0]) + 1e-5
    alpha = jnp.exp(p_opt[1])
    s_sp = jnp.exp(p_opt[2]) + 1e-5
    s_e = jnp.exp(p_opt[3]) + 1e-5
    tot = s_ou + s_sp + s_e
    hl_kyr = jnp.clip(jnp.log(2.0) / alpha, 0.05, 50.0)
    return jnp.array([s_ou / tot, s_sp / tot, s_e / tot, hl_kyr])


print("Compiling XLA kernels...", flush=True)
t0 = time.time()
_ = fit_vc_edge(jnp.zeros(N, dtype=jnp.float32), jnp.ones(N, dtype=jnp.float32), P_tip_j, S_deg_j).block_until_ready()
_ = fit_ou_b26(jnp.zeros(N_b26, dtype=jnp.float32), jnp.ones(N_b26, dtype=jnp.float32)).block_until_ready()
print(f"Compiled in {time.time() - t0:.2f}s! Running all 113 Grambank features...", flush=True)

t1 = time.time()
rows = []
features = list(Y_df.columns)
for i, feat in enumerate(features, 1):
    col = Y_df[feat].values.astype(np.float32)
    mask_np = (~np.isnan(col)).astype(np.float32)
    y_valid = col[mask_np > 0.5]
    if len(np.unique(y_valid)) < 2:
        continue
    y_pad = jnp.asarray(np.nan_to_num(col, nan=0.0))
    mask_j = jnp.asarray(mask_np)

    hp_deg, hs_deg, he_deg = np.asarray(fit_vc_edge(y_pad, mask_j, P_tip_j, S_deg_j))
    hp_km, hs_km, he_km = np.asarray(fit_vc_edge(y_pad, mask_j, P_tip_j, S_km_j))
    hp_node, hs_node, he_node = np.asarray(fit_vc_edge(y_pad, mask_j, P_node_j, S_deg_j))

    col_b = col[b26_idx_in_1404]
    mask_b = (~np.isnan(col_b)).astype(np.float32)
    ou_p, ou_s, ou_e, ou_hl_kyr = np.asarray(
        fit_ou_b26(jnp.asarray(np.nan_to_num(col_b, nan=0.0)), jnp.asarray(mask_b))
    )

    rows.append({
        "Feature": feat,
        "N_1404": int(mask_np.sum()),
        "N_B26": int(mask_b.sum()),
        "Prevalence": round(float(y_valid.mean()), 4),
        "EDGE_Phylo_Deg": round(float(hp_deg), 4),
        "EDGE_Spatial_Deg": round(float(hs_deg), 4),
        "EDGE_Phylo_Haversine": round(float(hp_km), 4),
        "EDGE_Spatial_Haversine": round(float(hs_km), 4),
        "EDGE_Phylo_NodeScaled": round(float(hp_node), 4),
        "B26_OU_Phylo": round(float(ou_p), 4),
        "B26_OU_Spatial": round(float(ou_s), 4),
        "B26_OU_Resid": round(float(ou_e), 4),
        "B26_OU_HalfLife_kyr": round(float(ou_hl_kyr), 3),
    })
    if i % 25 == 0 or i == len(features):
        print(f"[{i:3d}/{len(features)}] {feat} | elapsed: {time.time() - t1:5.1f}s", flush=True)

res_df = pd.DataFrame(rows).merge(
    params_df[["ID", "Name"]].rename(columns={"ID": "Feature"}), on="Feature", how="left"
)
res_df["Name"] = res_df["Name"].fillna(res_df["Feature"])
res_df.to_csv("results/sensitivity_reanalysis_summary.csv", index=False)

print("\n=== MEAN VARIANCE SHARES & BOUCKAERT (2026) OU HALF-LIVES ACROSS ALL 113 FEATURES ===")
print(res_df[["EDGE_Phylo_Deg", "EDGE_Spatial_Deg", "EDGE_Phylo_Haversine", "EDGE_Spatial_Haversine", "B26_OU_Phylo", "B26_OU_Spatial", "B26_OU_HalfLife_kyr"]].mean().round(4))
print(f"Median Bouckaert (2026) OU Half-Life: {res_df['B26_OU_HalfLife_kyr'].median():.2f} kyr (IQR: {res_df['B26_OU_HalfLife_kyr'].quantile(0.25):.2f} - {res_df['B26_OU_HalfLife_kyr'].quantile(0.75):.2f} kyr)")

plt.rcParams.update({"font.sans-serif": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 6.5), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.15], "wspace": 0.48})

sc = ax1.scatter(
    res_df["B26_OU_HalfLife_kyr"],
    res_df["B26_OU_Phylo"] * 100,
    c=res_df["B26_OU_Spatial"] * 100,
    cmap="plasma",
    s=48,
    alpha=0.88,
    edgecolors="black",
    linewidth=0.5,
)
cbar = plt.colorbar(sc, ax=ax1, orientation="horizontal", pad=0.14, fraction=0.046)
cbar.set_label("Bouckaert (2026) Spatial Variance Share (%)", fontsize=9)
ax1.axvline(res_df["B26_OU_HalfLife_kyr"].median(), color="#1B9E77", ls="--", lw=1.2,
            label=f"Median Half-Life ({res_df['B26_OU_HalfLife_kyr'].median():.1f} kyr)")
ax1.axhline(res_df["B26_OU_Phylo"].mean() * 100, color="#D95F02", ls=":", lw=1.2,
            label=f"Mean OU Phylo ({res_df['B26_OU_Phylo'].mean()*100:.1f}%)")
ax1.set_xlabel("Ornstein–Uhlenbeck Evolutionary Half-Life t₁/₂ (kyr on Bouckaert 2026)", fontsize=9.8)
ax1.set_ylabel("OU Phylogenetic Variance Share (%)", fontsize=9.8)
ax1.set_title("A. Grammatical Evolutionary Clock vs. Deep Ancestry\n(113 Grambank Features on Time-Calibrated Bouckaert 2026)", fontweight="bold", loc="left")
ax1.legend(loc="lower right", fontsize=8.5)
ax1.grid(True, linestyle="--", alpha=0.3)

top15 = res_df.sort_values("B26_OU_Phylo", ascending=False).head(15).iloc[::-1].reset_index(drop=True)
y_t = np.arange(len(top15))
ax2.barh(y_t, top15["B26_OU_Phylo"] * 100, color="#D95F02", height=0.62, label="Bouckaert (2026) OU Phylo")
ax2.barh(y_t, top15["B26_OU_Spatial"] * 100, left=top15["B26_OU_Phylo"] * 100, color="#1B9E77", height=0.62, label="Spatial Diffusion")
for i, r in top15.iterrows():
    tot_bar = (r["B26_OU_Phylo"] + r["B26_OU_Spatial"]) * 100
    ax2.text(tot_bar + 1.0, i, f"t½={r['B26_OU_HalfLife_kyr']:.1f} kyr", va="center", fontsize=8.0, fontweight="bold")
short_lbls = [f"{r['Feature']}: {str(r['Name'])[:30]}..." if len(str(r["Name"])) > 30 else f"{r['Feature']}: {r['Name']}" for _, r in top15.iterrows()]
ax2.set_yticks(y_t)
ax2.set_yticklabels(short_lbls, fontsize=8.1)
ax2.set_xlim(0, 114)
ax2.set_xlabel("Variance Share (%)", fontsize=9.8)
ax2.set_title("B. Top 15 Deeply Conserved Grambank Features\n(Ranked by Bouckaert 2026 OU Share & Half-Life t₁/₂)", fontweight="bold", loc="left")
ax2.legend(loc="lower right", fontsize=8.5)

plt.savefig("figures/fig2_variance_and_modularity.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved figures/fig2_variance_and_modularity.png")
