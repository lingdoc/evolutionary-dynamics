"""
passmore_jordan_2020/03_sensitivity_reanalysis.py - self-contained pooled audit
across all data/co-evo/*.btdata files with quasi-separation flagging and
normalized intra-family patristic + 1,000 km spatial kernels.
"""
import glob
import os
import re
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm

REPO = "."
ANC_DIR = os.path.join(REPO, "data", "anc-state")
COEVO_DIR = os.path.join(REPO, "data", "co-evo")
os.makedirs("results", exist_ok=True)

FAM_META = {
    "austronesian": ("austronesian", "AN_"),
    "bantu": ("bantu", "BT_"),
    "uto": ("utoaztecan", "UA_"),
}
SEP_COEF_THRESHOLD = 10.0


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def norm_tip(raw, prefix):
    return prefix + re.sub(r"[^A-Za-z0-9_]", "_", str(raw).strip().strip("'\""))


def compute_patristic_matrix(nwk_path, tip_names):
    with open(nwk_path, "r", encoding="utf-8") as fh:
        nwk = fh.read().strip().rstrip(";")
    parent, branch_len, node_counter = {}, {}, 0

    def new_internal():
        nonlocal node_counter
        node_counter += 1
        return f"__node_{node_counter}__"

    stack, token, i = [[]], "", 0
    while i < len(nwk):
        ch = nwk[i]
        if ch == "(":
            stack.append([])
            token = ""
        elif ch in [",", ")"]:
            if token:
                parts = token.split(":")
                name = parts[0].strip()
                blen = float(parts[1]) if len(parts) > 1 and parts[1].strip() else 1.0
                stack[-1].append((name, blen))
                token = ""
            if ch == ")":
                children = stack.pop()
                j, lbl_tok = i + 1, ""
                while j < len(nwk) and nwk[j] not in [",", ")", ";"]:
                    lbl_tok += nwk[j]
                    j += 1
                parts = lbl_tok.split(":")
                iname = parts[0].strip() if parts[0].strip() else new_internal()
                iblen = float(parts[1]) if len(parts) > 1 and parts[1].strip() else 1.0
                for cname, cblen in children:
                    parent[cname] = iname
                    branch_len[cname] = cblen
                stack[-1].append((iname, iblen))
                i = j - 1
        else:
            token += ch
        i += 1

    def ancestors(node):
        anc, curr, dist = {node: 0.0}, node, 0.0
        while curr in parent:
            dist += branch_len.get(curr, 1.0)
            curr = parent[curr]
            anc[curr] = dist
        return anc

    anc_cache = {t: ancestors(t) for t in tip_names}
    n = len(tip_names)
    dmat = pd.DataFrame(np.full((n, n), np.nan), index=tip_names, columns=tip_names)
    np.fill_diagonal(dmat.values, 0.0)
    for a in range(n):
        aa = anc_cache[tip_names[a]]
        for b in range(a + 1, n):
            ab = anc_cache[tip_names[b]]
            common = set(aa.keys()) & set(ab.keys())
            if common:
                d = min(aa[c] + ab[c] for c in common)
                dmat.iat[a, b] = d
                dmat.iat[b, a] = d
    return dmat


def parse_btdata(path, prefix):
    """Parses 3-column whitespace/tab BayesTraits .btdata (tip, trait1, trait2)."""
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            tip_raw, t1_raw, t2_raw = parts[0], parts[1], parts[2]
            t1 = float(t1_raw) if t1_raw in ("0", "1") else np.nan
            t2 = float(t2_raw) if t2_raw in ("0", "1") else np.nan
            rows.append((norm_tip(tip_raw, prefix), t1, t2))
    return pd.DataFrame(rows, columns=["TreeTip", "KinType", "SocialNorm"])


if __name__ == "__main__":
    loc_frames = []
    norm_pmat = {}
    for _, (fam_name, prefix) in FAM_META.items():
        loc = pd.read_csv(os.path.join(ANC_DIR, f"{fam_name}_locations.csv"))
        loc["TreeTip"] = loc["Name_on_tree_tip"].apply(lambda x: norm_tip(x, prefix))
        loc["MacroFamily"] = fam_name
        loc = loc.dropna(subset=["Lat", "Long"]).drop_duplicates(subset=["TreeTip"])
        loc_frames.append(loc[["TreeTip", "MacroFamily", "Lat", "Long"]])

        tips = list(loc["TreeTip"])
        pmat = compute_patristic_matrix(os.path.join("results", f"{fam_name}_tree1.nwk"), tips)
        max_d = np.nanmax(pmat.values)
        norm_pmat[fam_name] = pmat / max_d if (np.isfinite(max_d) and max_d > 0) else pmat

    meta_df = pd.concat(loc_frames, ignore_index=True)

    hyp_files = {}
    for fp in sorted(glob.glob(os.path.join(COEVO_DIR, "*.btdata"))):
        base = os.path.basename(fp).replace(".btdata", "")
        file_key, hyp_slug = base.split("-", 1)
        if file_key in FAM_META:
            hyp_files.setdefault(hyp_slug, []).append((file_key, fp))

    results = []
    for hyp_slug, entries in sorted(hyp_files.items()):
        parts = []
        fams_present = []
        for file_key, fp in entries:
            fam_name, prefix = FAM_META[file_key]
            fams_present.append(fam_name)
            bt = parse_btdata(fp, prefix)
            bt["MacroFamily"] = fam_name
            parts.append(bt)

        raw = pd.concat(parts, ignore_index=True)
        merged = pd.merge(raw, meta_df, on=["TreeTip", "MacroFamily"], how="inner")
        obs = merged.dropna(subset=["KinType", "SocialNorm"]).reset_index(drop=True)

        n_tot = len(merged)
        n_obs = len(obs)
        zero_cell = int((pd.crosstab(obs["KinType"], obs["SocialNorm"]).values == 0).any()) if n_obs else 1
        status = "ok"
        coef_norm, p_norm, coef_space, coef_phylo = np.nan, np.nan, np.nan, np.nan

        if n_obs < 12 or obs["KinType"].nunique() < 2 or obs["SocialNorm"].nunique() < 2:
            status = "invariant_or_sparse"
        else:
            lats, lons = obs["Lat"].astype(float).values, obs["Long"].astype(float).values
            smat = haversine_km(lats[:, None], lons[:, None], lats[None, :], lons[None, :])
            space_k = np.zeros(n_obs)
            phylo_k = np.zeros(n_obs)

            for i in range(n_obs):
                mask = np.arange(n_obs) != i
                sw = np.exp(-smat[i, mask] / 1000.0)
                if sw.sum() > 0:
                    space_k[i] = np.sum(sw * obs.loc[mask, "KinType"].values) / sw.sum()

                fam_i = obs.loc[i, "MacroFamily"]
                tip_i = obs.loc[i, "TreeTip"]
                pm = norm_pmat[fam_i]
                same = (obs["MacroFamily"] == fam_i) & mask
                if same.any() and tip_i in pm.index:
                    valid_tips = [t for t in obs.loc[same, "TreeTip"] if t in pm.columns]
                    if valid_tips:
                        dists = pm.loc[tip_i, valid_tips].astype(float).values
                        pw = np.exp(-dists / 0.25)
                        yk = obs.set_index("TreeTip").loc[valid_tips, "KinType"].values
                        if np.isfinite(pw).any() and np.nansum(pw) > 0:
                            phylo_k[i] = np.nansum(pw * yk) / np.nansum(pw)

            X_parts = [
                pd.DataFrame(
                    {"SocialNorm": obs["SocialNorm"], "Space_K": space_k, "Phylo_Norm_K": phylo_k}
                )
            ]
            if obs["MacroFamily"].nunique() > 1:
                X_parts.append(
                    pd.get_dummies(obs["MacroFamily"], drop_first=True, dtype=float)
                )
            X = sm.add_constant(pd.concat(X_parts, axis=1))
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    fit = sm.Logit(obs["KinType"], X).fit(method="bfgs", maxiter=200, disp=False)
                coef_norm = float(fit.params["SocialNorm"])
                se_norm = float(fit.bse["SocialNorm"])
                p_norm = float(fit.pvalues["SocialNorm"])
                coef_space = float(fit.params["Space_K"])
                coef_phylo = float(fit.params["Phylo_Norm_K"])
                if (
                    not np.isfinite(coef_norm)
                    or not np.isfinite(se_norm)
                    or abs(coef_norm) > SEP_COEF_THRESHOLD
                ):
                    status = "quasi_separated"
            except Exception:
                status = "quasi_separated"

        results.append({
            "Hypothesis": hyp_slug,
            "Families": ",".join(fams_present),
            "N_Total": n_tot,
            "N_Observed": n_obs,
            "N_Dropped_Missing": n_tot - n_obs,
            "Zero_Cell_2x2": bool(zero_cell),
            "SocialNorm_Coef": coef_norm,
            "p_value": p_norm,
            "Space_K_Coef": coef_space,
            "Phylo_Norm_Coef": coef_phylo,
            "Status": status,
        })

    out = pd.DataFrame(results)
    out.to_csv("results/passmore_pooled_hypothesis_audit.csv", index=False)
    print(f"Audited {len(out)} unique .btdata hypothesis pairs:")
    print(out["Status"].value_counts().to_string())
    print()
    print(out.to_string(index=False))
