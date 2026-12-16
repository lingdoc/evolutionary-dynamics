Topological Stability Audit: Blasi et al. (2019)

**Target Study:** Blasi, D. E., Moran, S., Moisik, S. R., Widmer, P., Dediu, D., & Bickel, B. (2019). Human sound systems are shaped by post-Neolithic changes in bite configuration. *Science*, 363(6432), eaav3218. https://doi.org/10.1126/science.aav3218  
**Methodological Debate:** Tarasov, S., & Uyeda, J. C. (2020). Comment on "Human sound systems are shaped by post-Neolithic changes in bite configuration". *Science*, 368(6487), eaba5574; Response by Blasi et al. (2020), *Science*, 368(6487), eaba8835.  
**Audit Tool:** [`pytstability`](https://github.com/lingdoc/pytstability)

> **Audit Verdict (Partial Overclaim of Global Universality):** Blasi et al.’s core biomechanical mechanism and Indo-European diachronic trajectory (`TSI > 20x Γ`, `0/200` alerts) are topologically sound, and the global subsistence effect **strengthens** (`OR = 2.72–2.74`, `p < 0.001`) when restricted to well-connected language families (`Size ≥ 5`, `TSI = 2.01x PASS`). However, framing the pattern as a **universal global law** overclaims what the data topology supports: hierarchical random effects over-smooth sparse New World lineages (`South America TSI = 0.82x ALERT`), masking a completely null effect in South America (`8.4%` AGR vs. `9.0%` HG, `OR = 1.02`, `p = 0.9331`) and mixed within-family transitions (`6/13` positive).

---

## 1. Overview & Motivation

Blasi et al. (2019) argue that the transition from hunting and gathering to agriculture and softer, processed foods altered human dental occlusion (reducing edge-to-edge bite wear), facilitating the global spread of labiodental consonants (`/f/`, `/v/`). Their evidence rests on two pillars:
1. **Global Cross-Family Regressions (n = 2,002 languages):** Testing labiodental prevalence across agriculturalists (`AGR`) vs. hunter-gatherers (`HG`) under `AUTOTYP` and expanded `TOM` subsistence codings while controlling for language family and macroarea.
2. **Indo-European Diachronic Phylogenetics (n = 52 languages):** Modeling the historical emergence of labiodentals from Proto-Indo-European to modern daughter languages across competing Bayesian tree topologies (**Tree B**: Bouckaert et al. 2012; **Tree C**: Chang et al. 2015).

Because Tarasov & Uyeda (2020) argued that phylogenetic and areal non-independence inflated the global signal, this audit evaluates the underlying spatial-phylogenetic connectivity of both datasets prior to statistical inference.

---

## 2. Key Audit Findings

![Topological Stability Audit Summary](figures/tsi_audit_summary.png)

### A. Global Cross-Family Dataset (n = 2,002 unique `Glottocode` languages, 238 families)

| Dataset / Subset | n | Families | Labiodental % | TSI | Danger Horizon (Γ) | TSI / Γ | Struct. \(P_{\text{isolated}}\) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Global Full Sample (500 km)** | 2,002 | 238 | 49.2% | 0.012641 | 0.013881 | 0.91x | 6.19% | **ALERT** |
| **Global Full Sample (1,000 km)** | 2,002 | 238 | 49.2% | 0.012641 | 0.013881 | 0.91x | 6.19% | **ALERT** |
| **TOM: Agriculturalists (`AGR`)** | 1,535 | 126 | 61.1% | 0.021494 | 0.011994 | 1.79x | 3.97% | **PASS** |
| **TOM: Hunter-Gatherers (`HG`)** | 467 | 134 | 10.1% | 0.024035 | 0.011155 | 2.15x | 15.42% | **PASS** |
| **AUTOTYP: Agriculturalists (`AGR`)** | 149 | 72 | 40.9% | 0.002658 | 0.018586 | 0.14x | 30.20% | **ALERT** |
| **AUTOTYP: Hunter-Gatherers (`HG`)** | 256 | 91 | 12.9% | 0.016391 | 0.013408 | 1.22x | 19.92% | **PASS** |
| **Labiodentals Present (`TRUE`)** | 985 | 98 | 100.0% | 0.039335 | 0.009322 | 4.22x | 5.18% | **PASS** |
| **Labiodentals Absent (`FALSE`)** | 1,017 | 191 | 0.0% | 0.008399 | 0.016071 | 0.52x | 10.03% | **ALERT** |

* **Structural Bottleneck Across Families:** Widening the spatial threshold from `500 km` to `1,000 km` collapses spatial components from `99` to `34`, yet **TSI remains identical (`0.012641 < 0.013881`)**. The global `ALERT` is driven by phylogenetic fragmentation across `238` separate language families rather than geographic distance.
* **Trait Asymmetry (`TRUE` vs. `FALSE`):** Languages with labiodentals (`n = 985`) cluster densely inside `98` large families (`TSI = 0.0393`, `4.22x` above Γ). Languages *without* labiodentals (`n = 1,017`) are dispersed across `191` fragmented families (`TSI = 0.0084`, `0.52x` of Γ), forcing family-level random effects to over-smooth sparse lineages.
* **Subsistence Coding Fragility (`AUTOTYP` vs. `TOM`):** Under Blasi et al.'s primary `AUTOTYP` coding (`1,597` `NaN`s), the `AGR` subgraph drops to `149` languages across `72` families (`30.2%` structural isolates, `TSI = 0.0027`, `0.14x` of Γ), leaving family-level variance components severely under-identified.
* **Macroarea Hotspots:** Eight of ten macroareas pass (`Pacific = 35.9x`, `Australia = 24.4x`, `W & SW Eurasia = 21.3x`, `Africa = 15.8x`), whereas **North America (`0.64x`, n=90, 35 families)** and **South America (`0.82x`, n=326, 73 families)** trigger `ALERT`s due to high family diversity combined with low labiodental prevalence (`24.4%` and `8.6%`).

### B. Indo-European Diachronic Dataset (n = 52 languages, 100 posterior trees per set)

| Topology / Subgraph | n | Mean TSI | 95% CI | Mean Γ | Crash Alerts (TSI < Γ) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tree B Posterior (Bouckaert et al.)** | 52 | 0.150213 | [0.0626, 0.2449] | 0.006453 | 0 / 100 | **PASS** |
| **Tree C Posterior (Chang et al.)** | 52 | 0.132600 | [0.0469, 0.1936] | 0.006622 | 0 / 100 | **PASS** |
| **IE Full Sample (Tree Only)** | 52 | 0.150579 | — | 0.006302 | — | **PASS** |
| **IE Alive Languages** | 33 | 0.037859 | — | 0.010646 | — | **PASS** |
| **IE Extinct / Historical Languages** | 19 | 0.141086 | — | 0.007843 | — | **PASS** |
| **IE Labiodental Present (Y ≥ 1)** | 35 | 0.259317 | — | 0.005579 | — | **PASS** |
| **IE Labiodental Absent (Y = 0)** | 17 | 0.083879 | — | 0.009323 | — | **PASS** |

* **High Diachronic Stability:** Unlike the global cross-family sample, the Indo-European phylogeny is a single continuous evolutionary tree with dense temporal calibration (`TSI > 20x` Γ across all 200 sampled posterior trees). Neither extinct/ancient languages (`Hittite`, `Luwian`, `Tocharian_B`, `Vedic_Sanskrit`, `Latin`, `Ancient_Greek`) nor tree-choice differences (`Tree B` vs. `Tree C`) introduce topological instability.

---

## 3. Repository Structure & Reproduction

```text
blasi_et_al_2019/
├── data/
│   ├── data_labiodentals_worldwide.csv         # Global PHOIBLE + subsistence table (n = 2,002)
│   ├── ie_labiodental_data_d.csv               # Indo-European cognate reflexes (n = 52)
│   ├── indoeuropean-B.tre                      # Posterior trees (Bouckaert et al. topology)
│   └── indoeuropean-C.tre                      # Posterior trees (Chang et al. topology)
├── figures/
│   └── tsi_audit_summary.png                   # 4-panel diagnostic summary figure
├── results/
│   ├── global_tsi_audit.csv                    # Global, subsistence & macroarea TSI metrics
│   ├── ie_posterior_tsi_audit.csv              # 200-tree posterior TSI sweep (Tree B vs. C)
│   ├── ie_subgraph_tsi_audit.csv               # IE alive/extinct & trait subgraph metrics
│   ├── sensitivity_glmm_reanalysis.csv         # Crossed random-effects GLMM sensitivity runs
│   └── within_family_matched_subsistence.csv   # Paired AGR vs. HG rates in 13 mixed families
├── 01_run_tsi_audit.py                         # Main pytstability audit pipeline
├── 02_plot_results.py                          # Diagnostic figure generator
├── 03_sensitivity_reanalysis.py                # Crossed random-effects GLMM sensitivity check
└── README.md
```

### Data Sources
* Global dataset (`data_labiodentals_worldwide.csv`): [sergeitarasov/Tarasov_Uyeda_SupplementaryMaterials_2019](https://github.com/sergeitarasov/Tarasov_Uyeda_SupplementaryMaterials_2019) (`R_inference/data/`).
* Indo-European dataset (`ie_labiodental_data_d.csv`, `indoeuropean-B.tre`, `indoeuropean-C.tre`): [IVS-UZH/response2TU](https://github.com/IVS-UZH/response2TU) (`phylogenetics/data/`).

---

## 4. Sensitivity Reanalysis: Testing Topological Bottlenecks (`03_sensitivity_reanalysis.py`)

To test whether the global `ALERT`s (`AUTOTYP` subset `0.48x`, `South America` `0.82x`, and singleton families) invalidate Blasi et al.'s main conclusion or cause random-effect over-smoothing, we re-estimated crossed random-effects logistic regressions (`has.labiodentals ~ Subsistence + (1 | Family) + (1 | Area)`) across topologically filtered subsets:

| Model / Analytic Subset | n | Families | TSI Status | TSI / Γ | AGR f/v % | HG f/v % | β (AGR) | Odds Ratio | p-value | SD (Family) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Full Global Sample (`TOM`)** | 2,002 | 238 | **ALERT** | 0.91x | 61.1% | 10.1% | +0.794 | 2.21 | < 0.001 | 1.389 |
| **2. Sparse Primary Sample (`AUTOTYP`)** | 405 | 150 | **ALERT** | 0.48x | 40.9% | 12.9% | +0.853 | 2.35 | 2.25e-5 | **0.897** *(shrunk)* |
| **3. Connected Families (`Size ≥ 5`)** | 1,697 | 50 | **PASS** | 2.01x | 62.9% | 7.4% | **+1.001** | **2.72** | < 0.001 | 1.463 |
| **4. Major Macro-Families (`Size ≥ 10`)** | 1,584 | 31 | **PASS** | 2.67x | 63.1% | 6.8% | +0.836 | 2.31 | < 0.001 | 1.341 |
| **5. Exclude South America (`ALERT`)** | 1,676 | 168 | **PASS** | 1.46x | 70.2% | 10.4% | **+1.009** | **2.74** | < 0.001 | 1.451 |
| **6. Old World + Pacific Only** | 1,586 | 135 | **PASS** | 1.76x | 70.8% | 8.0% | **+1.007** | **2.74** | < 0.001 | 1.418 |
| **7. South America Only (`ALERT`)** | 326 | 73 | **ALERT** | 0.82x | 8.4% | 9.0% | **+0.021** | **1.02** | **0.9331** *(null)* | 0.871 |
| **8. Africa Only (`High-TSI`)** | 700 | 39 | **PASS** | 15.78x | 86.3% | 55.6% | **+1.396** | **4.04** | < 0.001 | 2.128 |

### Interpretation: Over-Smoothing vs. Substantive Robustness
1. **The Core Biomechanical Signal Survives Topological Filtering:** Removing isolated singleton families (`Size ≥ 5`, `TSI = 2.01x PASS`) or excluding the `ALERT` macroareas (`Old World + Pacific`, `TSI = 1.76x PASS`) **increases** the agriculturalist odds ratio from `2.21` to **`2.74`**, confirming the global result is not a New World areal artifact.
2. **Where Over-Smoothing & Regional Overclaiming Occur:** In **South America (`TSI = 0.82x ALERT`)**, the subsistence effect is completely absent (`8.4%` vs. `9.0%`, `OR = 1.02`, `p = 0.9331`), and in the sparse **`AUTOTYP` subset (`TSI = 0.48x ALERT`)**, family random-effect variance shrinks (`SD_Family = 0.897` vs. `1.389`) due to under-sampled singleton families. Furthermore, among the **13 mixed families** containing both `AGR` and `HG` languages (`results/within_family_matched_subsistence.csv`), only 6 show positive `AGR − HG` differences (led by `Uralic +81.0%` and `Turkic +34.2%`), while 5 show negative differences (`Tupian -11.9%`, `Uto-Aztecan -21.4%`, `Arawakan -42.7%`), indicating that the global signal is driven by macro-regional and between-family shifts rather than universal within-family transitions.
3. **Absence of Evidence vs. Evidence of Absence in South America:** The null result in South America (`OR = 1.02`, `p = 0.9331`) does not falsify the underlying biomechanical mechanism of overbite/overjet articulation; rather, high phylogenetic fragmentation (`73` families), low baseline labiodental prevalence (`8.6%`), and coarse binary subsistence labels (`AGR` vs. `HG`, which ignore differences in food processing and dental wear) leave no statistical evidence for a subsistence-driven shift there, demonstrating that broad agricultural classification alone is not a universal predictor of labiodental emergence.
