# Passmore & Jordan (2020) — Cultural Evolution of Kinship Terminology

* **Domain:** Cultural Evolution / Global & Multi-Clade Kinship Systems (*n* = 176 in original 3-family sample → *n* = 337 global EA sample across 31 families → *n* = 250 structurally coded across 27 families)
* **Primary Target Study:** Passmore & Jordan (2020), *No universals in the cultural evolution of kinship terminology*, *Evolutionary Human Sciences*, 2:e42 ([DOI: 10.1017/ehs.2020.41](https://doi.org))
* **Original Archive Source:** Zenodo v1.1 (`SamPassmore/PassmoreJordan2018`, published January 14, 2020; [zenodo.org/records/3607407](https://zenodo.org/records/3607407); [DOI: 10.5281/zenodo.3607407](https://doi.org/10.5281/zenodo.3607407))
* **Global Expansion & Phylogenetic Sources:** Kinbank v1.2 ([DOI: 10.5281/zenodo.18501543](https://doi.org/10.5281/zenodo.18501543)), D-PLACE Ethnographic Atlas v3.3 ([DOI: 10.5281/zenodo.18229037](https://doi.org/10.5281/zenodo.18229037); specifically Murdock's *Ethnographic Atlas* [DOI: 10.5281/zenodo.17984267](https://doi.org/10.5281/zenodo.17984267)), Bouckaert (2026) [global phylogeny](https://github.com/rbouckaert/global-language-tree-pipeline/releases) (`global_mcc.tree`), and GLED (2022) [family trees](https://github.com/tresoldi/gled/tree/r20221127) (`20221127`).

---

## TL;DR: The Study and Current Analysis

* **The Big Question:** Why do different cultures organize family words differently - for example, calling a father's brother "father" while giving a mother's brother a separate name, or lumping cousins together with brothers and sisters? Anthropologists have long argued that family rules — like whether inheritance follows the mother's or father's line (descent) or who a newlywed couple lives with (post-marital residence) — shape how people talk about relatives. In 2020, Passmore & Jordan tested this across three language families (Austronesian, Bantu, and Uto-Aztecan) and concluded there are **"no universals"** linking social rules to kinship words.

* **The Statistical Catch:** Passmore & Jordan did not actually fit a single cross-cultural model. Instead, they ran separate tests inside each of the three families and demanded that a hypothesis succeed in **all three families independently** to count as a universal. Because many kinship systems are completely absent from one or two of those families (leaving only 11 of 34 hypotheses testable across all three, with small sample sizes like *n* = 22 in Uto-Aztecan and empty 2×2 cells), their "strict intersection" rule missed global patterns - while collapsing rich kinship vocabularies into six coarse typological labels (`Crow`, `Omaha`, `Iroquois`, `Hawaiian`, `Eskimo`, `Descriptive`).

* **What Happens When We Fix the Math and Expand Globally:**
  1. **Original trees are topologically valid, just underpowered:** All three original language families pass the `pytstability` danger horizon (`TSI > Γ`), so Passmore & Jordan's null result wasn't caused by broken phylogenetic trees — it came from testing 3 families separately with coarse binary labels and missing categories.
  2. **Post-marital residence really doesn't drive kinship words:** When we expand to **27 language families** (*n* = 226 societies) and measure directly whether a language distinguishes parallel cousins (e.g., father's brother's child) from cross cousins (e.g., mother's brother's child) in Kinbank, living with the husband's or wife's family (`patrilocal`, `matrilocal`, `ambilocal`) still shows **no clear effect**, confirming half of Passmore & Jordan's conclusion.
  3. **Lineage (descent) rules strongly shape kinship vocabulary worldwide:** Once we pool across 23–27 language families while strictly controlling for shared family ancestry and geographic proximity (Galton's problem) using hierarchical Bayesian GP-GLMMs, **unilineal descent** (tracing lineage through one parent's side) and **patrilineal descent** (tracing through the father's side) strongly predict distinguishing cross from parallel cousins (`β = +4.39` and `+3.54` log-odds, `P(β > 0) ≥ 99.8%`). This holds independently across two completely different global language trees (**Bouckaert 2026** and **GLED 2022**).

* **Why It Matters:** Requiring every individual language family to show an independently significant result — especially when some families lack the trait entirely — can hide strong cross-cultural evolutionary patterns. Measuring actual lexical distinctions directly from Kinbank and pooling across dozens of families with proper phylogenetic and spatial controls reveals that **descent rules reliably structure human kinship vocabularies**, whereas post-marital living arrangements do not.

---

## Overview & Key Findings

1. **Topological Stability Audit (`01`–`02`):**
   * Exact tip-label matching (`85/85` Austronesian, `69/69` Bantu, `22/22` Uto-Aztecan) places all three macro-families and the pooled 3-family forest above the `pytstability` danger horizon (`15.5×` to `75.1× Γ` within families; `4.04× Γ` pooled at `TSI = 0.0290`), ruling out topological graph collapse as the cause of the null verdict.
2. **Testability Bottlenecks & Quasi-Separation (`03`):**
   * Only **11 of 34 rows** in the original study are testable across all three macro-families simultaneously because Crow, Eskimo, and Omaha systems are absent in one or two clades.
   * Auditing all **31 unique `.btdata` hypothesis pairs** reveals **4 empty-cell `quasi_separated` pairs** (`Zero_Cell_2x2 == True`, `|coef| > 10`), whereas non-separated pairs recover strong cross-family associations (`iroquois-cross.cousinmarriage.preferred` *p* = 0.000057; `crow-matri.anvunclocalresidence` *p* = 0.0035; `iroquois-uni.linealdescent` *p* = 0.0101).
3. **Global Multi-Family Expansion (`04`–`06`):**
   * Joining **Kinbank v1.2** with **D-PLACE Ethnographic Atlas v3.3** expands coverage to **337 unique Glottocodes across 31 families** with zero quasi-separated 2×2 tables across all 11 Murdock `EA027` hypotheses (recovering strong associations for Crow–matrilineal *p* = 1.1e-8, Omaha–patrilineal *p* = 2.6e-5, Eskimo–bilateral *p* = 4.3e-6, and Iroquois–cross-cousin marriage *p* = 5.0e-6).
   * Extracting **case-sensitive, slot-matched male-ego sibling and cousin terms** (`mB/meB/myB`, `mZ/meZ/myZ` vs. parallel cousins `mFBC/mMZC` and cross-cousins `mFZC/mMBC`) directly from Kinbank lexemes yields **250 unique Glottocodes across 27 families** without collapsing distinct terminological structures into coarse typological labels.
4. **Hierarchical Bayesian Phylogenetic & Spatial GP-GLMMs (`07`–`10`):**
   * We fit hierarchical Bayesian GP-GLMMs in PyMC (`4 chains`, `Rhat_max ≤ 1.01`, zero divergences) combining family-level random intercepts and slopes, within-family patristic exponential GP kernels (`ℓ = 0.25`), and global great-circle spatial exponential GP kernels (`ℓ = 1,000 km`) across **Bouckaert (2026)** (*n* = 226 across 27 families) and **GLED (2022)** (*n* = 136 across 23 families):
     * **Unilineal descent → Parallel ≠ Cross:** `β = +4.39` (`[+2.43, +6.34]`, `P(β > 0) = 100.0%`) on Bouckaert (2026); `β = +3.92` (`[+1.94, +5.93]`, `P(β > 0) = 100.0%`) on GLED (2022).
     * **Patrilineal descent → Parallel ≠ Cross:** `β = +3.54` (`[+1.40, +5.60]`, `P(β > 0) = 99.98%`) on Bouckaert (2026); `β = +2.28` (`[+0.18, +4.43]`, `P(β > 0) = 97.9%`) on GLED (2022).
     * **Matrilineal descent & cross-cousin marriage:** Positive trends on Bouckaert (2026) (`β = +1.96`, `P(β > 0) = 94.3%`; and `β = +1.68`, `P(β > 0) = 92.4%`).
     * **Post-marital residence (null / uncertain, matching Passmore & Jordan 2020):** Matrilocal (`β = +1.07`, `P(β > 0) = 79.0%`), ambilocal/bilocal (`β = +0.83`, `P(β > 0) = 85.9%`), patrilocal (`β = +0.60`, `P(β > 0) = 71.2%`), and neolocal on GLED (`β = -1.16`, `P(β > 0) = 17.0%`).

---

## Summary Diagnostics & Visuals

* **Original 3-Family Audit (`passmore_tsi_audit_summary.csv`):** Austronesian (*n* = 85, `TSI = 0.1225`, `22.7× Γ`), Bantu (*n* = 69, `TSI = 0.3080`, `75.1× Γ`), Uto-Aztecan (*n* = 22, `TSI = 0.0855`, `15.5× Γ`), Pooled 3-Family Forest (*n* = 176, `TSI = 0.0290`, `4.04× Γ`).
* **Global Multi-Clade Forest (`N >= 5` clades in Bouckaert 2026):** *n* = 147 across 7 major clades (`TSI = 0.7615`, `Γ = 0.0113`, `67.15× Γ`).
* **Global GP-GLMM (`pymc_gpglmm_global_summary.csv` & `pymc_gpglmm_residence_and_gled.csv`):** Strong positive effects for unilineal and patrilineal descent across both Bouckaert (2026) (*n* = 226) and GLED (2022) (*n* = 136); null/uncertain effects across all post-marital residence predictors (*n* = 132–223).

![Topological Stability Comparison](figures/tsi_passmore_jordan_2020.png)

![Descent vs. Residence Forest Plot](figures/descent_vs_residence_forest.png)

---

## Repository Structure & Usage

* `data/` — local copies of Passmore & Jordan (2020) location tables, trees, and `.btdata` files, plus Kinbank v1.2 CLDF tables (`data/kinbank_cldf/`), D-PLACE EA v3.3 CLDF tables (`data/ea_cldf/`), Bouckaert (2026) `global_mcc.tree` (`data/trees/bouckaert_2026/`), and GLED 2022 family trees (`data/trees/gled_20221127/`).
* `01_run_tsi_audit.py` — Runs `pytstability` across the 3 original families and pooled forest (`results/passmore_tsi_audit_summary.csv`).
* `02_plot_results.py` — Generates topological stability comparison plots (`figures/tsi_passmore_jordan_2020.png`).
* `03_sensitivity_reanalysis.py` — Audits all 31 `.btdata` pairs for zero cells and spatial-phylogenetic confounding (`results/passmore_pooled_hypothesis_audit.csv`).
* `04_expanded_global_reanalysis.py` — Joins Kinbank v1.2 + D-PLACE EA v3.3 (*n* = 337 across 31 families) and tests 11 Murdock `EA027` hypotheses (`results/expanded_global_ea_audit.csv`).
* `05_kinbank_kintype_agreement.py` — Computes case-sensitive, slot-matched male-ego cousin-merging proportions directly from Kinbank forms (`results/kinbank_structural_vs_ea027.csv`).
* `06_build_phylo_dataset.py` — Assembles the modeling dataset (*n* = 250 across 27 families) (`results/global_phylo_modeling_dataset.csv`).
* `07_audit_global_trees.py` — Matches Glottocodes against Bouckaert (2026) (`226/250`) and GLED 2022 (`136/250`).
* `08_pymc_phylo_spatial_gpglmm.py` — Fits 7 hierarchical Bayesian GP-GLMMs on Bouckaert (2026) (`results/pymc_gpglmm_global_summary.csv`).
* `09_gled_robustness_and_residence.py` — Tests post-marital residence on Bouckaert (2026) and replicates core models on GLED (2022) (`results/pymc_gpglmm_residence_and_gled.csv`).
* `10_plot_forest_summary.py` — Generates the Descent vs. Residence summary forest plot (`figures/descent_vs_residence_forest.png`).

```bash
python 01_run_tsi_audit.py
python 02_plot_results.py
python 03_sensitivity_reanalysis.py
python 04_expanded_global_reanalysis.py
python 05_kinbank_kintype_agreement.py
python 06_build_phylo_dataset.py
python 07_audit_global_trees.py
python 08_pymc_phylo_spatial_gpglmm.py
python 09_gled_robustness_and_residence.py
python 10_plot_forest_summary.py
```

## Attribution

* Original kinship data and trees from Passmore & Jordan (2020; Zenodo v1.1 [zenodo.org/records/3607407](https://zenodo.org/records/3607407)).
* Global lexical kinship forms from Kinbank v1.2 ([zenodo.org/records/18501543](https://zenodo.org/records/18501543)) and ethnographic variables from D-PLACE Ethnographic Atlas v3.3 ([zenodo.org/records/18229037](https://zenodo.org/records/18229037) [zenodo.org/records/17984267](https://zenodo.org/records/17984267)).
* Global language phylogenies from Bouckaert et al. (2026) ([github](https://github.com/rbouckaert/global-language-tree-pipeline/releases)) and GLED ([zenodo.org/records/7368116](https://zenodo.org/records/7368116)).
