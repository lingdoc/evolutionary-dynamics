"""
04_full_corpus_gp_and_ou.py - Full-corpus song-level hierarchical Gaussian Process (N=5,470 songs,
n=949 societies), continuous-time Ornstein-Uhlenbeck (OU) evolutionary half-lives across all 37
Cantometrics lines, 3D spherical (S^2) spatial GP sensitivity check, and Figure 2 generation.
"""
import os
import re
import time
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib.pyplot as plt

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax
import jax.numpy as jnp
from jax.scipy.optimize import minimize as jax_minimize

warnings.simplefilter("ignore")
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)


def resolve_path(primary, fallback):
    return primary if os.path.exists(primary) else fallback


BOUCKAERT_TREE = "data/global_mcc.tree"
PAIRED_CSV = "data/paired_data.csv"
WOOD_CSV = "data/woodetal_tables12.csv"
LATENT_TXT = "data/latent_variablemodel.txt"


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
                dmat[i, j] = d
                dmat[j, i] = d
    return dmat


def haversine_matrix(lat, lon):
    lat_r = np.radians(lat)[:, None]
    lon_r = np.radians(lon)[:, None]
    dlat = lat_r - lat_r.T
    dlon = lon_r - lon_r.T
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_r) * np.cos(lat_r.T) * np.sin(dlon / 2.0) ** 2
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def spherical_3d_chord_matrix(lat, lon, radius_km=6371.0):
    lat_r = np.radians(lat)
    lon_r = np.radians(lon)
    xyz = np.column_stack([
        radius_km * np.cos(lat_r) * np.cos(lon_r),
        radius_km * np.cos(lat_r) * np.sin(lon_r),
        radius_km * np.sin(lat_r),
    ])
    diff = xyz[:, None, :] - xyz[None, :, :]
    return np.sqrt(np.sum(diff ** 2, axis=-1))


def load_cantometrics_codebook():
    raw = pd.read_csv(WOOD_CSV, encoding="utf-8-sig")
    raw = raw[pd.to_numeric(raw["Variable number"], errors="coerce").notna()].copy()
    raw["var_num"] = raw["Variable number"].astype(int)
    raw["Trait"] = "line_" + raw["var_num"].astype(str)
    raw["Variable_Name"] = raw["Variable name"].astype(str).str.strip()
    raw["Kappa_Set1"] = pd.to_numeric(raw.iloc[:, 2], errors="coerce")
    raw["R_Set1"] = pd.to_numeric(raw.iloc[:, 4], errors="coerce")

    dim_map = {}
    with open(LATENT_TXT, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.split("#")[0].strip()
            if "=~" in line:
                lhs, rhs = line.split("=~", 1)
                dim_name = lhs.strip().capitalize()
                for token in re.findall(r"line_\d+", rhs):
                    dim_map.setdefault(token, []).append(dim_name)

    def assign_domain(row):
        tr, v = row["Trait"], row["var_num"]
        if tr in dim_map:
            return " / ".join(dim_map[tr])
        if 1 <= v <= 9:
            return "Group & Orchestra Org."
        if 10 <= v <= 14:
            return "Rhythm & Text"
        if 15 <= v <= 22:
            return "Melody & Polyphony"
        return "Performance & Vocal Style"

    raw["Lomax_Dimension"] = raw.apply(assign_domain, axis=1)
    raw["Short_Label"] = raw["Variable_Name"].replace({
        "The social organization of the vocal group": "Vocal group social org.",
        "Relationship of orchestra to vocal parts": "Orchestra–vocal relationship",
        "Social organization of the orchestra": "Orchestra social org.",
        "Musical organization of the vocal part": "Vocal musical org.",
        "Tonal blend of the vocal group": "Vocal tonal blend",
        "Rhythmic coordination of the vocal group": "Vocal rhythmic coord.",
        "Musical organization of the orchestra": "Orchestra musical org.",
        "Tonal blend of the orchestra": "Orchestra tonal blend",
        "Rhythmic coordination of the orchestra": "Orchestra rhythmic coord.",
        "Rhythmic relationship within the vocal group": "Vocal rhythmic relation",
        "Rhythmic relationship within the orchestra": "Orchestra rhythmic relation",
    })
    return raw[["Trait", "var_num", "Variable_Name", "Short_Label", "Lomax_Dimension", "Kappa_Set1", "R_Set1"]]


def plot_fig2(ext_c):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
    })

    def simplify_dim(d):
        d = str(d)
        if "Differentiation" in d:
            return "Differentiation (Lomax)"
        if "Ornamentation" in d:
            return "Ornamentation (Lomax)"
        if "Tension" in d:
            return "Tension (Lomax)"
        if "Dynamics" in d:
            return "Dynamics (Lomax)"
        if "Rhythm" in d:
            return "Rhythm & Text"
        if "Melody" in d:
            return "Melody & Polyphony"
        return "Group & Orchestra Org."

    ext_c = ext_c.copy()
    ext_c["Primary_Dim"] = ext_c["Lomax_Dimension"].apply(simplify_dim)

    dim_palette = {
        "Melody & Polyphony": "#D95F02",
        "Differentiation (Lomax)": "#7570B3",
        "Dynamics (Lomax)": "#E7298A",
        "Tension (Lomax)": "#66A61E",
        "Rhythm & Text": "#1B9E77",
        "Ornamentation (Lomax)": "#E6AB02",
        "Group & Orchestra Org.": "#666666",
    }

    fig2, (ax_sc, ax_top) = plt.subplots(
        1, 2, figsize=(16.2, 6.8), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.48}
    )

    sc_df = ext_c[ext_c["Trait"] != "line_8"].copy()
    for dim, grp in sc_df.groupby("Primary_Dim"):
        sizes = np.clip(grp["Kappa_Set1"].fillna(0.3).values, 0.1, 1.0) * 180 + 35
        ax_sc.scatter(
            grp["OU_HalfLife_kyr"],
            grp["OU_Phylo_%"],
            s=sizes,
            color=dim_palette.get(dim, "#555555"),
            alpha=0.88,
            edgecolors="black",
            linewidth=0.7,
            label=dim,
            zorder=3,
        )

    highlight_traits = {
        "line_22", "line_21", "line_10", "line_32", "line_33",
        "line_37", "line_30", "line_34", "line_12", "line_25",
    }
    offsets = {
        "line_22": (0.45, 0.40),
        "line_21": (0.45, -0.35),
        "line_10": (0.45, 0.55),
        "line_32": (-0.45, 0.65),
        "line_33": (0.45, 0.35),
        "line_37": (0.55, 0.35),
        "line_30": (0.55, -0.85),
        "line_34": (0.45, 0.30),
        "line_12": (0.55, -0.95),
        "line_25": (0.55, 0.55),
    }
    for _, r in sc_df[sc_df["Trait"].isin(highlight_traits)].iterrows():
        dx, dy = offsets.get(r["Trait"], (0.35, 0.25))
        ha = "right" if dx < 0 else "left"
        ax_sc.annotate(
            f"{r['Short_Label']} (κ={r['Kappa_Set1']:.2f})",
            xy=(r["OU_HalfLife_kyr"], r["OU_Phylo_%"]),
            xytext=(r["OU_HalfLife_kyr"] + dx, r["OU_Phylo_%"] + dy),
            fontsize=7.9,
            fontweight="bold",
            ha=ha,
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.65),
        )

    ax_sc.set_xlim(0, 17.5)
    ax_sc.set_ylim(-0.5, 16.0)
    ax_sc.set_xlabel(r"Ornstein–Uhlenbeck Evolutionary Half-Life $t_{1/2}$ (kyr on Bouckaert 2026)")
    ax_sc.set_ylabel("OU Phylogenetic Variance Share (% of Total Song Variance)")
    ax_sc.set_title(
        "A. Evolutionary Memory vs. Deep-Ancestry Signal\n"
        "(Point Size = Inter-Rater Reliability κ; Excl. Orchestra-Absent Line 8)",
        fontweight="bold",
        loc="left",
    )
    ax_sc.legend(loc="upper center", bbox_to_anchor=(0.48, -0.12), ncol=3, frameon=False)

    top15 = sc_df.head(15).iloc[::-1].reset_index(drop=True)
    y_t = np.arange(len(top15))
    c_bars = [dim_palette.get(d, "#555555") for d in top15["Primary_Dim"]]
    bars2 = ax_top.barh(y_t, top15["OU_Phylo_%"], color=c_bars, height=0.66, edgecolor="black", linewidth=0.5)
    ax_top.set_yticks(y_t)
    ax_top.set_yticklabels([f"{r['Short_Label']} ({r['Trait']})" for _, r in top15.iterrows()])
    ax_top.set_xlim(0, 19.5)
    ax_top.set_xlabel("OU Phylogenetic Variance Share (%)")
    ax_top.set_title(
        "B. Top 15 Cantometrics Traits Retaining Deep Ancestry\n"
        "(Ranked by OU Variance Share & Annotated with Half-Life t₁/₂)",
        fontweight="bold",
        loc="left",
    )

    for bar, (_, r) in zip(bars2, top15.iterrows()):
        ax_top.text(
            r["OU_Phylo_%"] + 0.25,
            bar.get_y() + bar.get_height() / 2,
            f"{r['OU_Phylo_%']:.1f}%  (t½={r['OU_HalfLife_kyr']:.1f} kyr)",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold",
            color="#111111",
        )

    fig2.savefig("figures/fig2_ou_evolutionary_halflife_37traits.png", dpi=300, bbox_inches="tight")
    plt.close(fig2)


def main():
    t0 = time.time()
    print(f"JAX devices active: {jax.devices()}")
    cb = load_cantometrics_codebook()
    full_root, b26_tips = load_bouckaert_tree(BOUCKAERT_TREE)

    df_songs = pd.read_csv(PAIRED_CSV, low_memory=False)
    line_cols = [f"line_{i}" for i in range(1, 38)]
    for c in line_cols:
        df_songs[c] = pd.to_numeric(df_songs[c], errors="coerce")
    df_songs[line_cols] = df_songs[line_cols].fillna(df_songs[line_cols].median())

    song_counts = df_songs.groupby("society_id").size().rename("n_songs")
    meta_cols = [
        c for c in ["society_id", "society", "Region", "Language_family", "Language_largersubfamily",
                    "Language_nearsubfamily", "Glottocode", "phylogeny.glottocode", "Society_latitude", "Society_longitude"]
        if c in df_songs.columns
    ]
    soc_meta = (
        df_songs.sort_values("song_id")
        .groupby("society_id", as_index=False)
        .first()[meta_cols]
        .merge(song_counts, on="society_id")
    )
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
    soc_meta["soc_idx"] = np.arange(len(soc_meta))

    songs_valid = df_songs.merge(soc_meta[["society_id", "soc_idx", "b26_glotto", "match_tier"]], on="society_id", how="inner")
    n_soc = len(soc_meta)
    n_songs = len(songs_valid)

    # Song-level PCA (all 37 lines + high-reliability subset Kappa >= 0.40)
    X_songs = songs_valid[line_cols].values.astype(np.float64)
    X_songs_std = (X_songs - X_songs.mean(axis=0)) / (X_songs.std(axis=0) + 1e-8)
    U, S, _ = np.linalg.svd(X_songs_std, full_matrices=False)
    for k in range(5):
        pc = U[:, k] * S[k]
        songs_valid[f"Song_PC{k+1}"] = (pc - pc.mean()) / pc.std()

    hr_traits = sorted(cb[cb["Kappa_Set1"] >= 0.40]["Trait"].tolist())
    X_hr = songs_valid[hr_traits].values.astype(np.float64)
    X_hr_std = (X_hr - X_hr.mean(axis=0)) / (X_hr.std(axis=0) + 1e-8)
    U_hr, S_hr, _ = np.linalg.svd(X_hr_std, full_matrices=False)
    for k in range(3):
        pc = U_hr[:, k] * S_hr[k]
        songs_valid[f"HR_Song_PC{k+1}"] = (pc - pc.mean()) / pc.std()

    # Patristic & spatial covariance matrices
    unique_b26 = sorted([g for g in soc_meta["b26_glotto"].dropna().unique()])
    D_b26_sub = patristic_matrix(prune_tree(full_root, set(unique_b26)), unique_b26)
    b26_idx = {g: i for i, g in enumerate(unique_b26)}

    D_phylo = np.full((n_soc, n_soc), np.nan, dtype=np.float64)
    for i in range(n_soc):
        gi, fi = soc_meta.loc[i, "b26_glotto"], soc_meta.loc[i, "Family_Clean"]
        for j in range(i, n_soc):
            if i == j:
                D_phylo[i, j] = 0.0
                continue
            gj, fj = soc_meta.loc[j, "b26_glotto"], soc_meta.loc[j, "Family_Clean"]
            if pd.notna(gi) and pd.notna(gj) and fi == fj:
                dv = D_b26_sub[b26_idx[gi], b26_idx[gj]]
                if gi == gj and soc_meta.loc[i, "Phylo_GC"] != soc_meta.loc[j, "Phylo_GC"]:
                    dv += 0.5
                D_phylo[i, j] = D_phylo[j, i] = dv

    max_within_d = float(np.nanmax(D_phylo))
    D_phylo_full = np.where(np.isnan(D_phylo), 2.0 * max_within_d, D_phylo)
    np.fill_diagonal(D_phylo_full, 0.0)
    T_max = np.max(D_phylo_full) / 2.0
    K_phylo = np.clip(1.0 - D_phylo_full / (2.0 * T_max), 0.0, 1.0)
    np.fill_diagonal(K_phylo, 1.0)

    fams = soc_meta["Family_Clean"].values
    K_fam = (fams[:, None] == fams[None, :]).astype(np.float64)

    D_geo = haversine_matrix(soc_meta["lat"].values, soc_meta["lon"].values)
    r_geo = D_geo / 1500.0
    K_geo_2d = (1.0 + np.sqrt(3.0) * r_geo) * np.exp(-np.sqrt(3.0) * r_geo)

    D_chord = spherical_3d_chord_matrix(soc_meta["lat"].values, soc_meta["lon"].values)
    r_chord = D_chord / 1500.0
    K_geo_3d = (1.0 + np.sqrt(3.0) * r_chord) * np.exp(-np.sqrt(3.0) * r_chord)

    K_phylo_j = jnp.array(K_phylo, dtype=jnp.float32)
    K_fam_j = jnp.array(K_fam, dtype=jnp.float32)
    K_geo2d_j = jnp.array(K_geo_2d, dtype=jnp.float32)
    K_geo3d_j = jnp.array(K_geo_3d, dtype=jnp.float32)
    I_soc_j = jnp.eye(n_soc, dtype=jnp.float32)
    soc_idx_j = jnp.array(songs_valid["soc_idx"].values, dtype=jnp.int32)
    counts_np = np.bincount(songs_valid["soc_idx"].values, minlength=n_soc).astype(np.float32)
    counts_j = jnp.array(counts_np)
    dof_within = float(np.sum(counts_np - 1.0))

    def fit_song_gp(y_song_np, K_sp_j):
        y_j = jnp.array(y_song_np, dtype=jnp.float32)
        y_sum_soc = jnp.zeros(n_soc, dtype=jnp.float32).at[soc_idx_j].add(y_j)
        y_mean_soc = y_sum_soc / counts_j
        ss_within = jnp.sum((y_j - y_mean_soc[soc_idx_j]) ** 2)

        def neg_log_lik(theta):
            s_p = jnp.exp(theta[0])
            s_f = jnp.exp(theta[1])
            s_g = jnp.exp(theta[2])
            s_s = jnp.exp(theta[3])
            s_w = jnp.exp(theta[4])
            mu = theta[5]
            Sigma_bar = s_p * K_phylo_j + s_f * K_fam_j + s_g * K_sp_j + (s_s + 1e-4) * I_soc_j + jnp.diag(s_w / counts_j)
            L = jnp.linalg.cholesky(Sigma_bar)
            diff = y_mean_soc - mu
            alpha = jax.scipy.linalg.cho_solve((L, True), diff)
            logdet_bar = 2.0 * jnp.sum(jnp.log(jnp.diag(L)))
            return 0.5 * (logdet_bar + jnp.dot(diff, alpha) + dof_within * jnp.log(s_w) + ss_within / s_w)

        res = jax_minimize(neg_log_lik, jnp.array([-1.5, -1.5, -0.5, -1.0, -0.5, 0.0], dtype=jnp.float32), method="BFGS", tol=1e-5)
        vars_est = np.exp(np.array(res.x)[:5])
        return 100.0 * vars_est / np.sum(vars_est), float(res.fun)

    # 1. Three-Tier Song-Level Hierarchical GP
    ext_a_rows = []
    targets_a = ["Song_PC1", "Song_PC2", "Song_PC3", "Song_PC4", "Song_PC5", "line_32", "line_21", "line_15", "line_37", "line_23", "line_31"]
    for tr in targets_a:
        yv = songs_valid[tr].values.astype(np.float64)
        yv = (yv - yv.mean()) / (yv.std() + 1e-8)
        pct, nll = fit_song_gp(yv, K_geo2d_j)
        ext_a_rows.append({
            "Trait": tr,
            "N_Songs": n_songs,
            "N_Societies": n_soc,
            "Var_Phylo_B26_%": round(float(pct[0]), 2),
            "Var_Family_%": round(float(pct[1]), 2),
            "Var_Spatial_%": round(float(pct[2]), 2),
            "Var_Society_Inertia_%": round(float(pct[3]), 2),
            "Var_WithinSoc_Song_%": round(float(pct[4]), 2),
            "LogLik": round(-nll, 2),
        })

    ext_a_df = pd.DataFrame(ext_a_rows).merge(cb[["Trait", "Short_Label", "Lomax_Dimension", "Kappa_Set1"]], on="Trait", how="left")
    pc_names = {
        "Song_PC1": ("Song PC1 (Global Axis 1)", "Multivariate PCA"),
        "Song_PC2": ("Song PC2 (Polyphony / Vocal)", "Multivariate PCA"),
        "Song_PC3": ("Song PC3 (Rhythm / Texture)", "Multivariate PCA"),
        "Song_PC4": ("Song PC4 (Vocal Style 1)", "Multivariate PCA"),
        "Song_PC5": ("Song PC5 (Vocal Style 2)", "Multivariate PCA"),
    }
    for idx, r in ext_a_df.iterrows():
        if r["Trait"] in pc_names:
            ext_a_df.loc[idx, "Short_Label"] = pc_names[r["Trait"]][0]
            ext_a_df.loc[idx, "Lomax_Dimension"] = pc_names[r["Trait"]][1]
    ext_a_df.to_csv("results/annotated_extA_song_hierarchy.csv", index=False)

    # 2. Continuous-Time OU Evolutionary Half-Lives Across All 37 Lines
    D_phylo_j = jnp.array(D_phylo_full, dtype=jnp.float32)
    D_geo_j = jnp.array(D_geo / 1000.0, dtype=jnp.float32)

    def fit_ou_spatial(y_song_np):
        y_j = jnp.array(y_song_np, dtype=jnp.float32)
        y_sum_soc = jnp.zeros(n_soc, dtype=jnp.float32).at[soc_idx_j].add(y_j)
        y_mean_soc = y_sum_soc / counts_j
        ss_within = jnp.sum((y_j - y_mean_soc[soc_idx_j]) ** 2)

        def neg_log_lik(theta):
            s_ou = jnp.exp(theta[0])
            alpha_ou = jnp.exp(theta[1])
            s_geo = jnp.exp(theta[2])
            ell_geo = jnp.exp(theta[3])
            s_soc = jnp.exp(theta[4])
            s_song = jnp.exp(theta[5])
            mu = theta[6]
            K_ou = jnp.exp(-alpha_ou * D_phylo_j)
            r_g = D_geo_j / ell_geo
            K_g = (1.0 + jnp.sqrt(3.0) * r_g) * jnp.exp(-jnp.sqrt(3.0) * r_g)
            Sigma_bar = s_ou * K_ou + s_geo * K_g + (s_soc + 1e-4) * I_soc_j + jnp.diag(s_song / counts_j)
            L = jnp.linalg.cholesky(Sigma_bar)
            diff = y_mean_soc - mu
            sol = jax.scipy.linalg.cho_solve((L, True), diff)
            logdet_bar = 2.0 * jnp.sum(jnp.log(jnp.diag(L)))
            return 0.5 * (logdet_bar + jnp.dot(diff, sol) + dof_within * jnp.log(s_song) + ss_within / s_song)

        res = jax_minimize(neg_log_lik, jnp.array([-1.5, -1.0, -0.5, 0.4, -1.0, -0.5, 0.0], dtype=jnp.float32), method="BFGS", tol=1e-5)
        s_ou, alpha_ou, s_geo, ell_geo, s_soc, s_song = np.exp(np.array(res.x)[:6])
        tot = s_ou + s_geo + s_soc + s_song
        return {
            "OU_Phylo_%": round(float(100.0 * s_ou / tot), 2),
            "Spatial_%": round(float(100.0 * s_geo / tot), 2),
            "Soc_Inertia_%": round(float(100.0 * s_soc / tot), 2),
            "WithinSoc_Song_%": round(float(100.0 * s_song / tot), 2),
            "OU_HalfLife_kyr": round(float(np.clip(np.log(2.0) / alpha_ou, 0.01, 50.0)), 3),
            "Spatial_Scale_km": round(float(np.clip(ell_geo * 1000.0, 50.0, 20000.0)), 0),
        }

    ou_rows = []
    for c in line_cols:
        yv = songs_valid[c].values.astype(np.float64)
        yv = (yv - yv.mean()) / (yv.std() + 1e-8)
        st = fit_ou_spatial(yv)
        st["Trait"] = c
        ou_rows.append(st)

    ou_df = pd.DataFrame(ou_rows).sort_values("OU_Phylo_%", ascending=False).merge(cb, on="Trait", how="left")
    ou_df.to_csv("results/annotated_extC_ou_halflife_37lines.csv", index=False)

    clean_ou = ou_df[ou_df["Trait"] != "line_8"].dropna(subset=["Kappa_Set1"])
    r_ou, p_ou = spearmanr(clean_ou["Kappa_Set1"], clean_ou["OU_Phylo_%"])
    r_hl, p_hl = spearmanr(clean_ou["Kappa_Set1"], clean_ou["OU_HalfLife_kyr"])
    print(f"Kappa vs. OU_Phylo_% Spearman rho = {r_ou:+.3f} (p = {p_ou:.4f}); vs. HalfLife rho = {r_hl:+.3f} (p = {p_hl:.4f})")

    # 3. 3D Spherical Spatial GP Sensitivity Check (S^2 Chord Distance on Kappa >= 0.40)
    hr_gp_rows = []
    for tr in ["HR_Song_PC1", "HR_Song_PC2", "HR_Song_PC3", "line_22", "line_21", "line_10", "line_32", "line_37"]:
        yv = songs_valid[tr].values.astype(np.float64)
        yv = (yv - yv.mean()) / (yv.std() + 1e-8)
        pct, _ = fit_song_gp(yv, K_geo3d_j)
        hr_gp_rows.append({
            "Trait": tr,
            "Var_Phylo_B26_%": round(float(pct[0]), 2),
            "Var_Family_%": round(float(pct[1]), 2),
            "Var_Spatial_3D_%": round(float(pct[2]), 2),
            "Var_Soc_Inertia_%": round(float(pct[3]), 2),
            "Var_WithinSoc_Song_%": round(float(pct[4]), 2),
        })
    pd.DataFrame(hr_gp_rows).to_csv("results/gpu_sens2_3d_spherical_hr_gp.csv", index=False)

    # 4. Generate Figure 2
    plot_fig2(ou_df)
    print(f"Completed 04_full_corpus_gp_and_ou.py in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
