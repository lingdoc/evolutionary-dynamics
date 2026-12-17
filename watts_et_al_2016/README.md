# Topological Stability Audit: Watts et al. (2016)

This directory contains a replication and topological stability audit of:

> ** Watts, J., Sheehan, O., Atkinson, Q. D., Bulbulia, J., & Gray, R. D. (2016). *Ritual human sacrifice promoted and sustained the evolution of stratified societies*. Nature, 532(7598), 228–231. https://doi.org/10.1038/nature17159

Using the [`pytstability`](https://github.com/lingdoc/pytstability) package, this audit tests whether the geographic and historical (phylogenetic) network of the **93 Austronesian societies** analyzed by Watts et al. is densely connected enough to support reliable evolutionary inferences.

**Phylogenetic Reference:** Gray, R. D., Drummond, A. J., & Greenhill, S. J. (2009). *Language phylogenies reveal expansion pulses and pauses in Pacific settlement*. Science, 323(5913), 479–483 (Phlorest release `v1.1.1-1-g550b58d`). https://github.com/phlorest/gray_et_al2009

---

## Plain-English Summary: What Did We Find?

Comparative studies of human history often face a hidden trap: if the sampled societies are too isolated from one another across space or linguistic ancestry, statistical models can struggle to estimate how cultural traits evolve—producing unstable results or parameters that collapse to zero.

The **Topological Stability Index (TSI)** measures how well-connected a dataset is across both geography and language history, comparing that score against a minimum safety threshold called the **Dynamic Danger Horizon (Γ)**.

* **The Good News (The Overall Dataset Is Solid):** Across all 93 societies, the dataset easily passes the stability check (**TSI = 0.1258** vs. danger threshold **Γ = 0.0045**—nearly **28× above the minimum threshold**). Even when tested across 100 different versions of the Austronesian language family tree and 20 random 50% sub-samples, **zero models crossed into the danger zone**.
* **The Catch (Specific Cultural Subgroups Are Sparse):** While the full dataset is well-connected, societies with **high social stratification** (*n* = 28) and **ritual human sacrifice** (*n* = 40) are scattered across isolated branches of the family tree rather than clustered in dense groups. Because these subsets are so sparse (**TSI** drops by over **75%** to **0.0280**), statistical models lack enough closely related comparisons to reliably estimate certain transition rates—explaining why key evolutionary rates collapsed to zero in the original study's models.
* **Geography Depends on Long-Distance Links:** On a map, the dataset only forms a connected network when societies up to **1,000 km** apart are linked. Below 1,000 km, open-ocean distances fragment the sample into disconnected islands.

![TSI Replication Audit Summary](figures/tsi_audit_summary.png)

---

## Folder Structure

```text
watts_et_al_2016/
├── data/
│   ├── phlorest-gray_et_al2009-958d17b/  # Gray et al. (2009) Austronesian phylogenies (CLDF)
│   ├── abvd_languages.json               # Austronesian Basic Vocabulary Database coordinates
│   └── watts_2016_data.csv               # Cultural trait dataset (93 Austronesian societies)
├── figures/
│   └── tsi_audit_summary.png             # 4-panel summary visualization
├── results/
│   └── posterior_tsi_audit.csv           # TSI metrics across 100 sampled posterior trees
├── 01_run_tsi_audit.py                   # Data alignment & 5-stage pytstability audit
├── 02_plot_results.py                    # Script to generate summary figures
├── 03_sensitivity_reanalysis.py          # Sensitivity analysis
└── README.md
```

---

## How to Reproduce

1. **Install dependencies:**
   ```bash
   pip install pandas numpy matplotlib tqdm openpyxl
   pip install git+https://github.com/lingdoc/pytstability
   ```

2. **Run the 5-stage TSI audit** (aligns the 93 societies to the phylogeny, runs spatial/subset/sub-sampling checks, and evaluates 100 posterior trees):
   ```bash
   python 01_run_tsi_audit.py
   ```

3. **Generate the summary figure:**
   ```bash
   python 02_plot_results.py
   ```

---

## Detailed Audit Results

* **Audit Configuration:** `tree_type="adaptive"`, `struct_depth="auto"`, `spatial_cats="macroarea"`, baseline `spatial_km=1000.0`.
* **Sample Alignment:** All 93 societies were matched uniquely to leaf nodes in the Gray et al. (2009) phylogeny after updating three legacy ABVD language codes (`261` → `1119` West Futuna; `349` → `175` Chuukese; `360` → `154` Ngaju).

### 1. Consensus & Posterior Tree Uncertainty (*n* = 93, `spatial_km` = 1000.0)

| Phylogenetic Input | TSI Score | Danger Horizon (Γ) | Safety Ratio (TSI / Γ) | Spatial Components | Structural Clades | Crash Alerts (TSI < Γ) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Consensus Tree (`summary.trees`)** | `0.125769` | `0.004518` | `27.83×` | 13 | 7 *(Ratio 0.50)* | `0 / 1` |
| **Posterior Sample (100 trees, Mean)** | `0.125505` | `0.005409` | `23.20×` | 13 | 11.46 *(Range: 4–17)* | `0 / 100` |
| **Posterior Sample (95% CI)** | `[0.075394, 0.213387]` | `[0.004517, 0.006968]` | `> 10.8×` | 13 | — | `0 / 100` |

### 2. Spatial Distance Threshold Sweep (*n* = 93, `summary.trees`)

| Spatial Threshold (`spatial_km`) | TSI Score | Danger Horizon (Γ) | Safety Ratio (TSI / Γ) | Spatial Components | Isolated Societies (<i>P</i><sub>isolated</sub>) | Largest Cluster (<i>S</i><sub>giant</sub>) | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **500 km** | `0.037436` | `0.012194` | `3.07×` | 33 | `25.8%` | `21.5%` | PASS (Fragile) |
| **750 km** | `0.037436` | `0.008975` | `4.17×` | 20 | `12.9%` | `33.3%` | PASS (Fragile) |
| **1,000 km** | `0.125769` | `0.004518` | `27.83×` | 13 | `11.8%` | `86.0%` | PASS (Percolated) |
| **1,500 km** | `0.125769` | `0.004518` | `27.83×` | 7 | `6.5%` | `93.5%` | PASS (Percolated) |
| **2,000 km** | `0.125769` | `0.004518` | `27.83×` | 6 | `5.4%` | `94.6%` | PASS (Percolated) |
| **2,500 km** | `0.125769` | `0.004518` | `27.83×` | 5 | `4.3%` | `95.7%` | PASS (Percolated) |

### 3. Cultural Trait Subgroups (`summary.trees`, `spatial_km` = 1000.0)

| Cultural Trait Subset | Societies (*n*) | TSI Score | Danger Horizon (Γ) | Spatial Comp. | Structural Clades | Tree Density (κ) | Isolated Lineages (<i>P</i><sub>isolated</sub>) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **High Stratification (`Level 3`)** | 28 | `0.028012` | `0.009144` | 13 | 11 | `0.0847` | `25.0%` | PASS |
| **Egalitarian / Moderate (`Level 1–2`)** | 65 | `0.119739` | `0.006835` | 12 | 7 | `0.3712` | `6.2%` | PASS |
| **Egalitarian Only (`Level 1`)** | 20 | `0.051260` | `0.007530` | 3 | 7 | `0.2263` | `20.0%` | PASS |
| **Human Sacrifice Present (`1`)** | 40 | `0.038886` | `0.009461` | 15 | 14 | `0.1128` | `22.5%` | PASS |
| **Human Sacrifice Absent (`0`)** | 53 | `0.095645` | `0.006389` | 8 | 8 | `0.3164` | `9.4%` | PASS |

### 4. 50% Random Sub-Sampling Stress Test (*n* = 46, 20 Replicates)

| Statistic Across 20 Seeds | TSI Score | Danger Horizon (Γ) | Spatial Components | Structural Clades | Isolated Lineages (<i>P</i><sub>isolated</sub>) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Mean** | `0.112222` | `0.007108` | `10.90` | `7.35` | `7.6%` |
| **Minimum (Worst Draw: `Seed 9`)** | `0.036391` | `0.008010` | `13` | `16` | `21.7%` |
| **Maximum (Best Draw: `Seed 10`)** | `0.159148` | `0.004812` | `10` | `5` | `4.4%` |
| **Crash Alerts (TSI < Γ)** | **`0 / 20`** | — | — | — | — |

---

## Key Methodological Takeaways

1. **Language History Bridges Open-Ocean Gaps:** At `1,000 km`, 11 of the 93 societies (11.8%) have no geographic neighbors, splitting the map into 13 disconnected clusters (κ<sub>spatial</sub> = 0.0921). However, the Gray et al. (2009) phylogeny provides a dense evolutionary backbone (κ<sub>struct</sub> = 0.3434, <i>S</i><sub>giant</sub> = 81.7%), keeping the unified TSI well above Γ across all 100 posterior trees.
2. **Why Transition Rates Collapsed in Reversible-Jump MCMC:** In Watts et al. (2016), transition rate *b* (gaining high stratification without human sacrifice) collapsed to < 0.01 and was zeroed out in 87% of models, while rate *g* (losing stratification under human sacrifice) was zeroed out in 72% of models. Table 3 shows why: **High Stratification (`Level 3`)** is split across **11 structural clades** with **25.0% isolated lineages** (κ<sub>struct</sub> = 0.0847), and **Human Sacrifice Present (`1`)** splits across **14 clades** with **22.5% isolated lineages**. Without dense pairs of closely related societies in those states, Markov models cannot reliably estimate independent transitions.
3. **Why Half-Sample Replications Fluctuated:** Across 20 random 50% sub-samples (*n* = 46), average stability remained strong (TSI = 0.1122), confirming overall robustness. However, random draws that happened to drop key bridge societies (`Seed 9`: TSI = 0.0364; `Seed 1`: TSI = 0.0460) lost ~70% of their stability—explaining why roughly 1 in 10 half-sample replicates in the original supplementary materials yielded inconclusive Bayes Factors (< 1.1).

---

## Data Attribution & Licenses

* **Cultural Dataset (`data/watts_2016_data.csv`):** Derived from Watts et al. (2016), *Nature* 532, 228–231 (Supplementary Information).
* **Phylogenetic Trees (`data/phlorest-gray_et_al2009-958d17b/`):** Derived from Gray, Drummond, & Greenhill (2009), *Science* 323, 479–483, packaged via [Phlorest (`gray_et_al2009`, v1.1.1)](https://github.com/phlorest/gray_et_al2009) under a [CC-BY-4.0 License](https://creativecommons.org/licenses/by/4.0/).
* **Language Metadata (`data/abvd_languages.json`):** Derived from the [Austronesian Basic Vocabulary Database (ABVD)](https://zenodo.org/records/24302782) / Lexibank (`abvd`) under a [CC-BY-4.0 License](https://creativecommons.org/licenses/by/4.0/).
* **Replication Code:** Licensed under the MIT License (see repository root `LICENSE`).
