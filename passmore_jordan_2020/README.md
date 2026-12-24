# Passmore & Jordan (2020) — Cultural Evolution of Kinship Terminology

* **Domain:** Cultural Evolution / Austronesian, Bantu & Uto-Aztecan (*n* = 176 societies: 85 AN, 69 BT, 22 UA)
* **Primary Target Study:** Passmore & Jordan (2020), *No universals in the cultural evolution of kinship terminology*, *Evolutionary Human Sciences*, 2:e42 ([DOI: 10.1017/ehs.2020.41](https://doi.org/10.1017/ehs.2020.41))
* **Archive Source:** Zenodo v1.1 (`SamPassmore/PassmoreJordan2018`, published January 14, 2020; [zenodo.org/records/3607407](https://zenodo.org/records/3607407); [DOI: 10.5281/zenodo.3607407](https://doi.org/10.5281/zenodo.3607407))

---

## Key Findings

1. **Above the Danger Horizon, Without Global Graph Collapse (`pytstability`):**
   * Matching exact tip labels (`Name_on_tree_tip`: `85/85` AN, `69/69` BT, `22/22` UA) places all three macro-families and the combined 3-family forest above `Γ` (`15.5×` to `75.1× Γ` within families; **`4.04× Γ`** pooled at `TSI = 0.0290`). Unlike the global Seshat Glottolog supertree (`TSI = 0.0030`, `0.17× Γ`), Passmore & Jordan's null verdict is not caused by catastrophic topological collapse.
2. **Testability & Clade-Size Bottlenecks Shrink 34 Rows to 11 Three-Way Tests:**
   * Across all **34 rows** in `results/co-evolutionary/table-1.csv`, **29** are evaluated in Austronesian (`16` with `BF ≥ 2`, `11` with `BF ≥ 5`), **21** in Bantu (`4` with `BF ≥ 2`, `2` with `BF ≥ 5`), and **12** in Uto-Aztecan (`2` with `BF ≥ 2`, `2` with `BF ≥ 5`).
   * Only **11 of 34 rows** (5 Hawaiian, 6 Iroquois) are testable across all three families simultaneously because Crow, Eskimo, and Omaha terminologies are missing from one or two macro-families.
3. **Two-of-Three Support With Lineage-Specific Reversals:**
   * None of the 11 three-family hypotheses achieve `BF ≥ 2` in all three families, but three Iroquois predictions receive strong support (`BF > 5`) in two families while turning negative in the third (`Cross Cousinmarriage Preferred`: AN `9.785`, BT `13.850`, UA `-1.189`; `Uni Linealdescent`: AN `7.101`, BT `-1.586`, UA `9.705`; `Uni Localresidence`: AN `6.441`, BT `-2.486`, UA `5.290`).
4. **Heterogeneous Branch-Length Scaling in `data/anc-state/*.bttrees`:**
   * Intra-family median patristic distances in `data/anc-state/*.bttrees` differ by over four orders of magnitude (`0.079` raw in AN, `65.25` raw in BT, `0.0015` raw in UA), alongside median great-circle distances of `4,028.0 km` (AN), `1,392.0 km` (BT), and `866.2 km` (UA).
5. **Pooled Synchronic Sensitivity Recovers Cross-Family Associations (`31` Unique `.btdata` Pairs):**
   * Pooling raw `data/co-evo/*.btdata` files with macro-family fixed effects, `1,000 km` spatial kernels, and within-tree `[0, 1]`-normalized patristic kernels produces **27 well-behaved logit models** and **4 empty-cell `quasi_separated` models** (`Zero_Cell_2x2 == True`, `|coef| > 10`). Ten models reach `p < 0.05` (9 positive in the predicted direction), led by `iroquois-cross.cousinmarriage.preferred` (`coef = +1.891`, `p = 0.000057`, `n = 163`), `iroquois-cross.cousinmarriage.permitted` (`coef = +2.550`, `p = 0.000370`, `n = 163`), `crow-matri.anvunclocalresidence` (`coef = +2.498`, `p = 0.003518`, `n = 152`), `hawaiian-bi.linealdescent` (`coef = +1.140`, `p = 0.009044`, `n = 175`), and `iroquois-uni.linealdescent` (`coef = +1.217`, `p = 0.010149`, `n = 175`), alongside a sign reversal on `hawaiian-absenceofcousinmarriage.preference` (`coef = -2.201`, `p = 0.005521`, `n = 163`). Because logistic regression tests synchronic tip co-occurrence (with unclustered standard errors) rather than correlated branch transitions in BayesTraits, this qualifies the strict intersection rule without claiming uniform coevolutionary transition rates across all three clades.

---

## Summary Diagnostics

| Audit Specification | Sample Size | Spatial Comp (`1,000 km`) | Struct Comp | `TSI` | Horizon (`Γ`) | Status / Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Austronesian (`austronesian.bttrees`)** | 85 societies | 10 | 9 | `0.1225` | `0.0054` | **`PASS`** (`22.7× Γ`) |
| **Bantu (`bantu.bttrees`)** | 69 societies | 2 | 4 | **`0.3080`** | `0.0041` | **`PASS`** (`75.1× Γ`) |
| **Uto-Aztecan (`utoaztecan.bttrees`)** | 22 societies | 1 | 5 | `0.0855` | `0.0055` | **`PASS`** (`15.5× Γ`; smallest clade) |
| **3-Family Forest (Pooled)** | 176 societies | 13 | 8 | `0.0290` | `0.0072` | **`PASS`** (`4.04× Γ`) |

![Topological Stability Comparison](figures/tsi_passmore_jordan_2020.png)

## Usage

```bash
python 01_run_tsi_audit.py
python 02_plot_results.py
python 03_sensitivity_reanalysis.py
```

## Data Attribution

* Original data, BayesTraits inputs, and posterior logs downloaded from Zenodo v1.1 (`SamPassmore/PassmoreJordan2018-1.1.zip`, 362.7 MB, MD5 `86218a4253f7b36d101a9715a6ba43a1`, published January 14, 2020; [zenodo.org/records/3607407](https://zenodo.org/records/3607407), which rescales coevolutionary branch lengths to `1 unit = 100 years` prior to BayesTraits estimation.
* Local `data/` retains the three location tables (`data/anc-state/*_locations.csv`), the first posterior tree per macro-family (`data/anc-state/*.bttrees`), and the 50 binary trait tables (`data/co-evo/*.btdata`) needed to reproduce the scripts above without storing the full multi-thousand-tree MCMC archive.
