# Skirgård et al. (2023) — Genealogical & Spatial Constraints on Global Grammar

* **Scope:** Global & Macroarea Structural Diversity (*n* = 1,404 languages across 153 Glottolog v4.4 / 154 Glottolog v5.4 families and 113 binarized Grambank features; *n* = 1,403 matched onto Bouckaert 2026)
* **Primary Target Study:** Skirgård, H., Haynie, H. J., Blasi, D. E., Hammarström, H., Collins, J., Latarche, J. J., Lesage, J., Weber, T., Witzlack-Makarevich, A., et al. (2023), *Grambank reveals the importance of genealogical constraints on linguistic diversity and highlights the impact of language loss*, *Science Advances*, 9(16): eadg6175 ([DOI: 10.1126/sciadv.adg6175](https://doi.org/10.1126/sciadv.adg6175))
* **Data & Phylogeny Sources:** Grambank v1.0 (`grambank/grambank`), Glottolog v4.4 & v5.4 (`glottolog/glottolog-cldf`), the pruned `EDGE6635` global phylogeny (`grambank-analysed`), and the time-calibrated Bouckaert (2026) `global_mcc.tree`

---

## TL;DR: The Study and Current Analysis

* **The Big Question:** How strongly do shared ancestry and geographic contact shape the grammatical rules of the world's languages? Skirgård et al. (2023) modeled 113 binary structural features across 1,404 languages using a global linguistic supertree (`EDGE6635`) and a spatial Matérn kernel, concluding that **genealogical inheritance accounts for substantially more grammatical variation than geographic diffusion**.
* **The Topological Catch (Glottolog v4.4 / v5.4 vs. Global Supertrees):** Auditing the sample with `pytstability` reveals a sharp structural contrast that holds across both Glottolog v4.4 (153 families) and Glottolog v5.4 (154 families), as well as across both `EDGE6635` and Bouckaert (2026):
  1. **Discrete Glottolog Families Clear the Danger Horizon (`TSI = 0.0161 > Γ = 0.0128`, `1.25× Γ` in v4.4; `TSI = 0.0160 > Γ = 0.0128`, `1.25× Γ` in v5.4):** Modeling genealogical structure via discrete language families passes topological stability globally across every spatial radius (250–1,000 km) and in 5 of 6 macroareas (only South America enters `ALERT` at `0.67× Γ` due to 35 small/isolate families).
  2. **Continuous Global Supertrees Trigger a Global `ALERT` (`EDGE6635 TSI = 0.0016 < Γ = 0.0120`, `0.13× Γ`; `Bouckaert 2026 TSI = 0.0016 < Γ = 0.0121`, `0.14× Γ` at 500 km):** Grafting 153–154 families onto a single global tree collapses structural components from 153 down to 48–51 (at 500 km) and 8–9 (at 1,000 km), pushing `TSI` below `Γ` globally and across Eurasia (`0.13× Γ`), North America (`0.72× Γ`), and Papunesia (`0.38× Γ`), while Africa (`1.96× Γ`), Australia (`7.12× Γ`), and South America (`4.73× Γ`) remain stable.
* **What Happens Under Specification, OU Time-Depth & Bayesian Reanalysis:**
  1. **Variance Decomposition Holds Across Covariance & Tree Specifications:** Across all 113 features on `EDGE6635`, phylogenetic variance averages **63.8%** vs. **7.3%** spatial diffusion (28.9% residual), remaining invariant when replacing raw Euclidean degrees with spherical Haversine distance (`63.4%` phylo / `7.5%` spatial). On the time-calibrated Bouckaert (2026) tree (*n* = 1,403), continuous-time Ornstein–Uhlenbeck (OU) Gaussian Processes yield **55.5%** phylogenetic variance (vs. **8.3%** spatial diffusion) and a **median evolutionary half-life of `t₁/₂ = 13.22 kyr`** (mean `16.79 kyr`, IQR `10.01–19.63 kyr`), confirming deep multi-millennial vertical conservation of core grammatical features.
  2. **Joint Spatiophylogenetic Ancestry Decisively Improves Out-of-Sample Fit (`ΔELPD_WAIC = +5,172.3` over Geography Only):** Fitting a GPU-accelerated Bayesian multi-membership dyadic LMM across 101,025 language pairs confirms strong macro-family grammatical similarity (`β_fam = -0.772`, 94% HDI `[-0.785, -0.757]`) alongside steady within-family divergence over `EDGE6635` patristic split time (`β_phylo = +0.230`, 94% HDI `[+0.218, +0.241]`) and geographic isolation (`β_geo = +0.110`, `[+0.107, +0.114]`).

---

## Diagnostic & Model Figures

![Topological Stability Summary](figures/tsi_audit_summary.png)

![Grammatical Feature Variance Decomposition and OU Half-Lives](figures/fig2_variance_and_modularity.png)

![Bayesian Dyadic WAIC Comparison and Posterior Effects](figures/fig3_bayesian_glmm_and_sensitivity.png)

---

## Repository Structure & Usage

* `data/` — Aligned 1,404 × 113 binarized feature matrix (`Y_aligned.tsv`), precomputed phylogenetic & spatial covariance matrices (`cov_matrices.npz`), pruned `EDGE6635` (`EDGE_pruned_1404.nwk`) and Bouckaert (2026) (`Bouckaert2026_pruned.nwk`, `global_mcc.tree`) phylogenies, Glottolog v4.4/v5.4 metadata (`languages_meta.tsv`, `glottolog_v5.4_languages.csv`), and parameter descriptions (`parameters_binary.tsv`).
* `results/` — Topological stability tables (`categorical_tsi_audit.csv`, `phylo_tsi_audit.csv`), feature-level variance and Bouckaert (2026) OU half-life outputs (`sensitivity_reanalysis_summary.csv`), and Bayesian dyadic model summaries (`bayesian_waic_comparison.csv`, `bayesian_dyadic_posterior.csv`).
* `figures/` — 300-DPI diagnostic and model figures (`tsi_audit_summary.png`, `fig2_variance_and_modularity.png`, `fig3_bayesian_glmm_and_sensitivity.png`).
* `01_run_tsi_audit.py` — Runs `pytstability` across Glottolog v4.4 vs. v5.4 categorical families, `EDGE6635` vs. Bouckaert (2026) phylogenies, macroareas, and spatial thresholds.
* `02_plot_results.py` — Generates the 4-panel topological stability figure (`figures/tsi_audit_summary.png`).
* `03_sensitivity_reanalysis.py` — Runs GPU-accelerated (JAX) variance-component specification checks (Euclidean degrees vs. Haversine km vs. tip-only scaling) and Bouckaert (2026) calendar-year OU half-life (`kyr`) estimation across all 113 Grambank features (`figures/fig2_variance_and_modularity.png`).
* `04_bayesian_glmm_and_modularity.py` — Runs GPU-accelerated (NumPyro NUTS) Bayesian multi-membership dyadic LMMs testing macro-family homology vs. within-family patristic divergence (`figures/fig3_bayesian_glmm_and_sensitivity.png`).

```bash
python 01_run_tsi_audit.py
python 02_plot_results.py
python 03_sensitivity_reanalysis.py
python 04_bayesian_glmm_and_modularity.py
```

## Attribution

* Original Grambank v1.0 dataset, binarization pipeline, and `EDGE6635` subtree from Skirgård et al. (2023; *Science Advances*, [DOI: 10.1126/sciadv.adg6175](https://doi.org/10.1126/sciadv.adg6175)) under CC-BY-4.0.
* Updated genealogical classifications from Glottolog v5.4 ([glottolog/glottolog-cldf](https://github.com/glottolog/glottolog-cldf/tree/v5.4)) under CC-BY-4.0, and time-calibrated global language phylogeny from Bouckaert (2026).
* Replication code licensed under the MIT License (see repository root `LICENSE`).
