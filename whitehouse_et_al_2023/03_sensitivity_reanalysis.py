import os
import re
import numpy as np
import pandas as pd
import pyreadr
import statsmodels.api as sm

os.makedirs("results", exist_ok=True)

def compute_patristic_matrix(nwk_path, tip_names, default_dist=20.0):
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
    dmat = pd.DataFrame(np.zeros((n, n)), index=tip_names, columns=tip_names)
    for a in range(n):
        aa = anc_cache[tip_names[a]]
        for b in range(a + 1, n):
            ab = anc_cache[tip_names[b]]
            common = set(aa.keys()) & set(ab.keys())
            d = min(aa[c] + ab[c] for c in common) if common else default_dist
            dmat.iat[a, b] = d
            dmat.iat[b, a] = d
    return dmat

if __name__ == "__main__":
    msp = pyreadr.read_r("data/MSP_TableData.Rdata")
    pv = pyreadr.read_r("data/PolsVars.Rdata")
    aggr = msp["AggrDat"].copy()
    dist_matrix = pv["DistMatrix"].copy()

    aggr_mhg = aggr[aggr["MHG"].notna() & (aggr["MHG_approv"] == 1)].copy()
    table_mhg = aggr_mhg[["NGA", "PolID", "Time", "MHG", "SPC1"]].copy()
    table_mhg["MHG"] = np.round(table_mhg["MHG"])

    regr_list = []
    for nga, dat in table_mhg.groupby("NGA", sort=False):
        dat = dat.reset_index(drop=True)
        if len(dat) > 1:
            p1 = dat.iloc[1:, :4].reset_index(drop=True)
            p1.columns = ["NGA", "PolID", "Time", "MHG_next"]
            p0 = dat.iloc[:-1, 3:].reset_index(drop=True)
            regr_list.append(pd.concat([p1, p0], axis=1))
    df = pd.concat(regr_list, ignore_index=True)
    df["Time"] = df["Time"] - 100
    df["TreeTip"] = df["PolID"].apply(lambda x: re.sub(r"[^A-Za-z0-9_]", "_", str(x).strip()))

    # Global Glottolog Patristic Tree Kernel (requires 01_run_tsi_audit.py run first)
    tips = sorted(df["TreeTip"].unique())
    patristic_glob = compute_patristic_matrix("results/seshat_global_glottolog.nwk", tips, default_dist=20.0)

    space_k, phylo_k = np.zeros(len(df)), np.zeros(len(df))
    for i in range(len(df)):
        t_i, nga_i, tip_i = df.loc[i, "Time"], df.loc[i, "NGA"], df.loc[i, "TreeTip"]
        others = df[df["NGA"] != nga_i]
        tw = np.exp(-np.abs(others["Time"].values - t_i) / 500.0)
        sw = np.array([
            np.exp(-float(dist_matrix.loc[nga_i, r["NGA"]]) / 1000.0)
            if (nga_i in dist_matrix.index and r["NGA"] in dist_matrix.columns) else 0.0
            for _, r in others.iterrows()
        ]) * tw
        if sw.sum() > 0:
            space_k[i] = np.sum(sw * others["MHG"].values) / sw.sum()

        pw = np.array([
            np.exp(-float(patristic_glob.loc[tip_i, r["TreeTip"]]) / 4.0)
            if (tip_i in patristic_glob.index and r["TreeTip"] in patristic_glob.columns) else 0.0
            for _, r in others.iterrows()
        ]) * tw
        if pw.sum() > 0:
            phylo_k[i] = np.sum(pw * others["MHG"].values) / pw.sum()

    df["Space_Kernel"] = space_k
    df["Phylo_Tree_Kernel"] = phylo_k

    Y = df["MHG_next"]
    X = sm.add_constant(df[["MHG", "SPC1", "Space_Kernel", "Phylo_Tree_Kernel"]])
    res = sm.Logit(Y, X).fit(cov_type="cluster", cov_kwds={"groups": df["NGA"]}, disp=False)
    print(res.summary())

    out_tbl = pd.DataFrame({
        "Variable": res.params.index,
        "Coef": res.params.values,
        "Clustered_SE": res.bse.values,
        "z": res.tvalues.values,
        "p_value": res.pvalues.values,
    })
    out_tbl.to_csv("results/regression_replication_summary.csv", index=False)
