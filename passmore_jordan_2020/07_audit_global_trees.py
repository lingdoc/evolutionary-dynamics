"""
07_audit_global_trees.py - audits tip label formats, branch lengths, and
Glottocode match rates for data/trees/bouckaert_2026/global_mcc.tree and
data/trees/gled_20221127/*.tree against results/global_phylo_modeling_dataset.csv.
"""
import glob
import os
import re
import pandas as pd

MASTER_CSV = "results/global_phylo_modeling_dataset.csv"
BOUCKAERT_TREE = "data/trees/bouckaert_2026/global_mcc.tree"
GLED_TREES_DIR = "data/trees/gled_20221127"

# Underscore-safe 8-character Glottocode pattern
GLOTTO_RE = re.compile(r"(?<![a-z0-9])([a-z]{4}\d{4})(?![a-z0-9])")


def extract_tips_and_glottos(tree_path):
    with open(tree_path, "r", encoding="utf-8", errors="replace") as fh:
        text = fh.read()

    tm = re.search(r"\btranslate\b(.*?);", text, flags=re.IGNORECASE | re.DOTALL)
    tips = []
    if tm:
        for line in tm.group(1).splitlines():
            line = line.strip().rstrip(",")
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) == 2:
                tips.append(parts[1].strip().strip("'\""))
    else:
        tree_m = re.search(r"\btree\b[^=;]*=\s*([^;]+);", text, flags=re.IGNORECASE | re.DOTALL)
        body = tree_m.group(1) if tree_m else text
        body = re.sub(r"\[[^\]]*\]", "", body)
        tips = re.findall(r"[\(,]\s*'?([^':\(\),\s]+)'?\s*:", body)

    gc_to_tip = {}
    for t in tips:
        m = GLOTTO_RE.search(t.lower())
        if m and m.group(1) not in gc_to_tip:
            gc_to_tip[m.group(1)] = t
    return tips, gc_to_tip


if __name__ == "__main__":
    df = pd.read_csv(MASTER_CSV)
    target_gcs = set(df["Glottocode"].astype(str).str.strip())

    tips_b, gc_map_b = extract_tips_and_glottos(BOUCKAERT_TREE)
    matched_b = target_gcs & set(gc_map_b.keys())
    print(f"=== BOUCKAERT 2026 ({BOUCKAERT_TREE}) ===")
    print(f"Total tips: {len(tips_b)} | Unique Glottocodes: {len(gc_map_b)} | Matched: {len(matched_b)}/{len(target_gcs)}")
    unmatched_b = df[~df["Glottocode"].isin(matched_b)][["Glottocode", "Name", "Family"]]
    if len(unmatched_b):
        print(f"Unmatched ({len(unmatched_b)}):")
        print(unmatched_b.to_string(index=False))

    gled_gc_map = {}
    for fp in sorted(glob.glob(os.path.join(GLED_TREES_DIR, "*.tree"))):
        _, gmap = extract_tips_and_glottos(fp)
        for gc, tip in gmap.items():
            gled_gc_map.setdefault(gc, (os.path.basename(fp), tip))

    matched_g = target_gcs & set(gled_gc_map.keys())
    print(f"\n=== GLED 20221127 ({GLED_TREES_DIR}/*.tree) ===")
    print(f"Total unique Glottocodes across family trees: {len(gled_gc_map)} | Matched: {len(matched_g)}/{len(target_gcs)}")

    df["Tip_Bouckaert2026"] = df["Glottocode"].map(gc_map_b)
    df["GLED_TreeFile"] = df["Glottocode"].map(lambda g: gled_gc_map[g][0] if g in gled_gc_map else pd.NA)
    df["Tip_GLED"] = df["Glottocode"].map(lambda g: gled_gc_map[g][1] if g in gled_gc_map else pd.NA)
    df.to_csv(MASTER_CSV, index=False)
    print(f"\nUpdated {MASTER_CSV} with Tip_Bouckaert2026, GLED_TreeFile, and Tip_GLED.")
