"""
05_kinbank_kintype_agreement.py - case-sensitive Kinbank v1.2 structural
sibling/cousin merging coder (male-speaking ego, slot-matched) cross-checked
against Murdock EA027 and summarized by language family for Phlorest tree pairing.
"""
import os
import re
import pandas as pd

KINBANK_CLDF = "data/kinbank_cldf"
JOINED_CSV = "results/kinbank_ea_joined_societies.csv"
OUT_CSV = "results/kinbank_structural_vs_ea027.csv"

# Case-sensitive Kinbank kintype codes (lowercase m = male ego; uppercase = kin)
SIB_SLOTS = {
    "M": ["mB", "meB", "myB"],
    "F": ["mZ", "meZ", "myZ"],
}
# Paired (parallel, cross) cousin slots matched on alter sex and relative age
COUSIN_PAIRS = [
    ("mFBS", "mFZS"),
    ("mFBeS", "mFZeS"),
    ("mFByS", "mFZyS"),
    ("mFBD", "mFZD"),
    ("mFBeD", "mFZeD"),
    ("mFByD", "mFZyD"),
    ("mMZS", "mMBS"),
    ("mMZeS", "mMBeS"),
    ("mMZyS", "mMByS"),
    ("mMZD", "mMBD"),
    ("mMZeD", "mMBeD"),
    ("mMZyD", "mMByD"),
]


def norm_form(val):
    if pd.isna(val):
        return ""
    return re.sub(r"[\s\-_'’/.,()]+", "", str(val).strip().lower())


def match_exact_case(params_df, token):
    # Match exact Parameter_ID or trailing '_<token>' without lowercasing
    pat = re.compile(rf"(?:^|_){re.escape(token)}$")
    return params_df.loc[
        params_df["ID"].astype(str).str.strip().str.match(pat), "ID"
    ].astype(str).tolist()


if __name__ == "__main__":
    langs = pd.read_csv(os.path.join(KINBANK_CLDF, "languages.csv"))
    params = pd.read_csv(os.path.join(KINBANK_CLDF, "parameters.csv"))
    forms = pd.read_csv(os.path.join(KINBANK_CLDF, "forms.csv"), low_memory=False)
    joined = pd.read_csv(JOINED_CSV)

    slot_to_pids = {}
    all_tokens = set(SIB_SLOTS["M"] + SIB_SLOTS["F"])
    for p_tok, c_tok in COUSIN_PAIRS:
        all_tokens.update([p_tok, c_tok])
    for tok in sorted(all_tokens):
        slot_to_pids[tok] = match_exact_case(params, tok)

    pid_to_tok = {pid: tok for tok, pids in slot_to_pids.items() for pid in pids}
    print("Matched exact male-ego tokens:", {k: len(v) for k, v in slot_to_pids.items() if v})

    langs["Glottocode"] = langs["Glottocode"].astype(str).str.strip()
    target_gcs = set(
        joined.dropna(subset=["EA027"])
        .loc[joined["EA027"] != "Missing data", "Glottocode"]
        .astype(str)
        .str.strip()
    )
    lang_gc = langs[langs["Glottocode"].isin(target_gcs)][["ID", "Glottocode"]].rename(
        columns={"ID": "Language_ID"}
    )

    sub = forms[
        forms["Language_ID"].isin(set(lang_gc["Language_ID"]))
        & forms["Parameter_ID"].astype(str).isin(pid_to_tok)
    ].merge(lang_gc, on="Language_ID", how="inner")
    sub["tok"] = sub["Parameter_ID"].astype(str).map(pid_to_tok)
    sub["norm"] = sub["Form"].map(norm_form)
    sub = sub[sub["norm"] != ""]

    records = []
    for gc, grp in sub.groupby("Glottocode"):
        by_tok = grp.groupby("tok")["norm"].apply(set).to_dict()
        sib_m = set().union(*(by_tok.get(t, set()) for t in SIB_SLOTS["M"]))
        sib_f = set().union(*(by_tok.get(t, set()) for t in SIB_SLOTS["F"]))
        sib_all = sib_m | sib_f

        para_all, cross_all = set(), set()
        pair_diffs = []
        for p_tok, c_tok in COUSIN_PAIRS:
            pf, cf = by_tok.get(p_tok, set()), by_tok.get(c_tok, set())
            para_all |= pf
            cross_all |= cf
            if pf and cf:
                pair_diffs.append(0.0 if (pf & cf) else 1.0)

        sib_eq_para = int(bool(sib_all & para_all)) if (sib_all and para_all) else pd.NA
        sib_eq_cross = int(bool(sib_all & cross_all)) if (sib_all and cross_all) else pd.NA
        para_neq_cross_prop = (sum(pair_diffs) / len(pair_diffs)) if pair_diffs else pd.NA

        records.append({
            "Glottocode": gc,
            "N_Matched_Pairs": len(pair_diffs),
            "KB_Sib_Eq_Para": sib_eq_para,
            "KB_Sib_Eq_Cross": sib_eq_cross,
            "KB_Para_Neq_Cross_Prop": para_neq_cross_prop,
        })

    struct_df = pd.DataFrame(records)
    ea_unique = (
        joined[joined["EA027"].notna() & (joined["EA027"] != "Missing data")]
        .drop_duplicates(subset=["Glottocode"])[["Glottocode", "Name", "Family", "EA027"]]
    )
    merged = ea_unique.merge(struct_df, on="Glottocode", how="left")
    merged.to_csv(OUT_CSV, index=False)

    coded = merged.dropna(subset=["KB_Para_Neq_Cross_Prop"])
    print(f"\nEA027 Glottocodes: {len(merged)} | With paired male-ego cousin slots: {len(coded)}")
    if len(coded):
        print("\n=== CASE-SENSITIVE SLOT-MATCHED MERGING BY MURDOCK EA027 ===")
        print(
            coded.groupby("EA027")[
                ["KB_Sib_Eq_Para", "KB_Sib_Eq_Cross", "KB_Para_Neq_Cross_Prop"]
            ]
            .agg(["count", "mean"])
            .to_string()
        )
        print("\n=== TOP FAMILIES READY FOR PHLOREST POSTERIOR TREES ===")
        print(coded["Family"].value_counts().head(12).to_string())
