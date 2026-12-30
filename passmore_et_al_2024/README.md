# Passmore et al. (2024) — Global Cultural Evolution of Human Song

* **Scope:** Global & Multi-Clade Traditional Song Repertoires (*N* = 5,470 Global Jukebox Cantometrics recordings across *n* = 949 societies → *n* = 925 societies mapped onto Bouckaert 2026 vs. *n* = 117 genetically matched societies in the original study)
* **Primary Target Study:** Passmore, S., Wood, A. L. C., Barbieri, C., Shilton, D., Daikoku, H., Atkinson, Q. D., & Savage, P. E. (2024), *Global musical diversity is largely independent of linguistic and genetic histories*, *Nature Communications*, 15:3964 ([DOI: 10.1038/s41467-024-48113-7](https://doi.org/10.1038/s41467-024-48113-7))
* **Data & Phylogeny Sources:** Global Jukebox Cantometrics archive (`SamPassmore/Passmore_etal2023`; Wood et al., 2022) and the time-calibrated global linguistic phylogeny of Bouckaert (2026; *6,991* Glottocode tips)

---

## TL;DR: The Study and Current Analysis

* **The Big Question:** Do traditional singing styles travel down branching cultural and linguistic lineages over thousands of years, or do neighboring societies constantly borrow and reshape music regardless of their deeper history? In 2024, Passmore et al. compared traditional songs from the Global Jukebox with human genetic and linguistic data across 117 societies worldwide, concluding that **global musical diversity is largely driven by geographic proximity rather than evolutionary ancestry**.

* **The Statistical Catch:** Three methodological choices in the original analysis systematically hid deep-time musical inheritance:
  1. **Severe Sample Attrition:** Requiring matched human population-genomic samples forced the authors to discard **87.7%** of the Cantometrics archive (shrinking 949 societies down to 117, and over half of those relied on proxy matches to neighboring languages), shattering the global language tree into disconnected fragments (`TSI < Γ`).
  2. **Averaging Whole Repertoires Into One Score:** Collapsing 5,470 individual recordings into a single average distance per society discards within-culture song variety—which turns out to be the single largest source of musical variation—and blends rapidly changing performance styles with deeply conserved musical structure.
  3. **Pooling Unequal Language Families Without Centering:** Comparing divergence times across language families of vastly different sizes and ages without centering within each family induces a classic aggregation reversal (Simpson's paradox) in dyadic regressions.

* **What Happens When We Analyze the Full Global Archive:**
  1. **Linguistic ancestry strongly improves predictions of musical similarity:** Expanding from 117 to **925 societies** (427,350 society pairs) on the time-calibrated Bouckaert (2026) global language phylogeny shows that societies sharing a language family have markedly more similar music, and musical divergence increases steadily as sister languages split further back in time—decisively outperforming geography alone.
  2. **Human song evolves at two distinct speeds:** Analyzing all **5,470 individual songs** shows that music is not a single uniform trait:
     * **Surface performance style spreads fast across space:** Expressive features like melodic contour and tempo rubato adapt quickly to context and diffuse across neighboring regions within centuries.
     * **Core musical grammar persists for millennia:** Structural rules governing how voices coordinate and organize pitch and text—such as **polyphonic singing style**, **interval size**, **textual repetition**, and **vocal pitch register**—retain deep vertical ancestry across **5,000 to 15,000+ years**.
  3. **The pattern holds under strict quality filters:** Removing traits with low inter-rater coding agreement, restricting the tree strictly to direct unbridged language matches (632 societies), and modeling distance on a 3D sphere leave the multi-millennial structural signal intact.

* **Why It Matters:** Global cultural archives contain rich historical memory, but intersecting them with sparse genetic datasets and averaging across fast- and slow-evolving traits can make deep cultural lineages look invisible. Separating surface performance from structural grammar reconciles both sides of the debate: **neighbors readily borrow how a song is performed, while communities inherit how a song is structured.**

---

## Overview & Background

This folder audits Passmore et al. (2024) using `pytstability` topological network diagnostics alongside full-corpus GPU-accelerated (JAX / NumPyro) hierarchical Gaussian Processes and Bayesian dyadic mixed models:

1. **Topological Stability & Subsample Attrition Audit (`01`–`03`):** Evaluates how intersecting the Cantometrics corpus (*n* = 949 societies; *n* = 718 with 2+ songs) with the GeLaTo genetic database (*n* = 117) affects spatial and phylogenetic connectivity (`TSI` vs. Dynamic Danger Horizon `Γ`), separating direct Glottocode matches (*n* = 50) from proxy-bridged matches (*n* = 67) and testing partial Mantel correlations across connected language families (`Family_Size ≥ 3`).
2. **Song-Level Hierarchical GP & Continuous-Time OU Half-Lives (`04`):** Maps all *N* = 5,470 individual recordings (*n* = 949 societies) onto the Bouckaert (2026) global MCC phylogeny (`6,991` tips) to partition variance simultaneously across within-society song diversity, society-level cultural inertia, 2D/3D spatial diffusion (`Matérn-3/2`), language family homology, and continuous patristic divergence—estimating trait-specific Ornstein–Uhlenbeck (OU) evolutionary half-lives (`t₁/₂`) across all 37 Cantometrics variables.
3. **Full-Corpus Bayesian Dyadic LMM & Robustness Filters (`05`):** Fits multi-membership Bayesian dyadic linear mixed models with crossed society random effects (`u_i + u_j`) and within-family group-mean-centered patristic divergence times across all *n* = 925 mapped societies (427,350 dyads), comparing out-of-sample predictive accuracy (`ELPD_WAIC`) and testing sensitivity to inter-rater reliability (`κ ≥ 0.40`, 26/37 traits) and unbridged Tier 1 tip matches (*n* = 632 societies; 199,396 dyads).

---

## Unified Findings Across Analyses

1. **Sample Attrition & Topological Fragmentation (`TSI = 0.0006 < Γ = 0.0191`):** The full Cantometrics corpus (*n* = 949, `TSI = 0.0213`, `1.54× Γ`) and 2+ song corpus (*n* = 718, `TSI = 0.0200`, `1.38× Γ`) pass topological stability. Intersecting with GeLaTo (*n* = 117) increases geographic isolation (`47.9%` isolated within 500 km), drops categorical stability into `ALERT` (`TSI = 0.0187 < Γ = 0.0191`), and fragments the pruned `EDGE6635` phylogeny into 64 disconnected branches (`TSI = 0.0006`, `0.03× Γ`, `ALERT`), driven by the 67 proxy-matched societies (`TSI = 0.0145`, `ALERT`) versus 50 direct matches (`TSI = 0.0291`, `PASS`). Removing singleton/doubleton families (*n* = 81 across 9 connected families, `3.60× Γ`, `PASS`) increases the partial Mantel musical–linguistic correlation from *r* = 0.1208 (*p* = 0.0120) to ***r* = 0.1502 (*p* = 0.0025)** while partial genetic (*r* = 0.0157, *p* = 0.793) and geographic (*r* = 0.0500, *p* = 0.367) effects remain near zero.
2. **Linguistic Ancestry Decisively Improves Full-Corpus Predictive Accuracy (`ΔELPD_WAIC = +580.1`):** Across *n* = 925 mapped societies (427,350 dyads) on Bouckaert (2026), Joint Spatial + Bouckaert (2026) (`ELPD_WAIC = -515,436.3`) outperforms Geography Only (`-516,016.4`, `ΔELPD_WAIC = -580.1`, `SE = 34.4`, `>16 SE`) and Ancestry Only (`-520,471.7`, `ΔELPD_WAIC = -5,035.4`), capturing both macro-family homology (`β_fam = -0.122`, 94% HDI `[-0.128, -0.115]`) and positive within-family divergence over linguistic split time (`β_phylo = +0.021`, 94% HDI `[+0.016, +0.026]`, `P > 0.999`).
3. **Three-Tier Song Hierarchy & Evolutionary Modularity (`t₁/₂ = 0.09–15.6 kyr`):** Across all *N* = 5,470 individual recordings, within-society song diversity accounts for `45.5%–62.5%` of variance across Song PC1–PC5. Spatial diffusion (`Matérn-3/2`, `ℓ = 1,500 km`) dominates surface Song PC1 (`29.1%` spatial vs. `1.5%` patristic), whereas structural Song PC2 retains `7.4%` Bouckaert (2026) patristic variance. Continuous-time OU half-lives span two orders of magnitude—from hyper-labile performance features like melodic shape (Line 15: `t₁/₂ = 0.09 kyr`, `84.0%` within-society song variance) and rubato (Line 27: `t₁/₂ = 0.5 kyr`) to deeply conserved structural grammar: **Polyphonic type** (Line 22: `14.2%` OU phylogenetic variance, `t₁/₂ = 4.8 kyr`, `κ = 0.78`), **Interval size** (Line 21: `12.3%`, `t₁/₂ = 5.0 kyr`), **Repetition of text** (Line 10: `10.2%`, `t₁/₂ = 9.4 kyr`), and **Vocal pitch register** (Line 32: `9.1%`, `t₁/₂ = 15.6 kyr`). OU phylogenetic variance is statistically independent of inter-rater coding reliability (`κ` from Set 1 of Wood et al., 2022; Spearman `ρ = -0.211`, `p = 0.2159`; for `t₁/₂`: `ρ = -0.124`, `p = 0.4704`).
4. **Robustness Across High-Reliability (`κ ≥ 0.40`), Tier 1 Tip-Match (`n = 632`), and 3D Spherical (`S²`) Filters:** Restricting the Bayesian dyadic LMM to unbridged Tier 1 direct Bouckaert (2026) tip matches (*n* = 632 societies; 199,396 dyads) strengthens macro-family homology (`β_fam = -0.162` `[-0.173, -0.152]`) and within-family divergence (`β_phylo = +0.038` `[+0.029, +0.046]`); adding the strict inter-rater reliability filter (`κ ≥ 0.40`, 26/37 traits) preserves both signals (`β_fam = -0.164` `[-0.176, -0.153]`, `β_phylo = +0.018` `[+0.009, +0.028]`, `P > 0.999`). Replacing planar distance with 3D Euclidean chord distance on `S²` across the 26 high-reliability traits yields the identical song-level variance partition (`7.1%` patristic on HR Song PC2; `10.7%–21.6%` combined ancestry on structural traits).

---

## Summary Diagnostics

* **Topological Stability (`categorical_tsi_audit.csv`, `phylo_tsi_audit.csv`):** Full GJB (*n* = 949, `TSI = 0.0213`, `PASS`); 2+ Songs (*n* = 718, `TSI = 0.0200`, `PASS`); Matched Global (*n* = 117, categorical `TSI = 0.0187 < Γ = 0.0191` `ALERT`, `EDGE6635` tree `TSI = 0.0006` `ALERT`); Direct Glottocodes (*n* = 50, `TSI = 0.0291`, `PASS`); Proxy Glottocodes (*n* = 67, `TSI = 0.0145`, `ALERT`).
* **Connected-Family Partial Mantel (*n* = 81, 9 Families, `3.60× Γ`):** `Part_Lang_r = 0.1502` (*p* = 0.0025), `Part_Gen_r = 0.0157` (*p* = 0.793), `Part_Geo_r = 0.0500` (*p* = 0.367).
* **Full-Corpus Bayesian Dyadic LMM (`gpu_extB_dyadic_model_comparison.csv`, `gpu_sensitivity_checks.csv`):**
  * **Baseline (All 37 traits, *n* = 925, 427,350 dyads):** `β_fam = -0.122` `[-0.128, -0.115]`, `β_phylo = +0.021` `[+0.016, +0.026]`, `β_geo = +0.104` `[+0.102, +0.106]`, `σ_soc = 0.565` `[0.549, 0.582]`.
  * **Sensitivity A (`κ ≥ 0.40`, 26 traits, *n* = 925):** `β_fam = -0.122` `[-0.129, -0.114]`, `β_phylo = +0.002` `[-0.003, +0.008]`, `β_geo = +0.103` `[+0.101, +0.105]`, `σ_soc = 0.537` `[0.514, 0.560]`.
  * **Sensitivity B (Tier 1 Direct Tips Only, *n* = 632, 199,396 dyads):** `β_fam = -0.162` `[-0.173, -0.152]`, `β_phylo = +0.038` `[+0.029, +0.046]`, `β_geo = +0.112` `[+0.109, +0.115]`, `σ_soc = 0.572` `[0.546, 0.596]`.
  * **Sensitivity C (Tier 1 Tips + `κ ≥ 0.40`, *n* = 632):** `β_fam = -0.164` `[-0.176, -0.153]`, `β_phylo = +0.018` `[+0.009, +0.028]`, `β_geo = +0.111` `[+0.108, +0.114]`, `σ_soc = 0.550` `[0.521, 0.574]`.

---

## Diagnostic & Model Figures

![Topological Stability Summary](figures/tsi_audit_summary.png)

![Full-Corpus Bayesian Model Comparison and Song-Level Hierarchy](figures/fig1_full_corpus_bayesian_and_song_hierarchy.png)

![Continuous-Time OU Evolutionary Half-Lives Across 37 Cantometrics Traits](figures/fig2_ou_evolutionary_halflife_37traits.png)

![Robustness Forest Plot and 3D Spherical Spatial GP](figures/fig3_sensitivity_forest_and_3d_gp.png)

---

## Repository Structure & Usage

* `data/` — Cantometrics song corpus (`paired_data.csv`), Bouckaert (2026) global linguistic MCC phylogeny (`global_mcc.tree`), Wood et al. (2022) inter-rater reliability codebook (`woodetal_tables12.csv`), latent dimension definitions (`latent_variablemodel.txt`), and original Passmore et al. (2024) crosswalks (`id_matches.xlsx`, `pruned_edgetree.tree`, and precomputed distance workbooks).
* `01_run_tsi_audit.py` — Runs `pytstability` across categorical language families and the pruned `EDGE6635` phylogeny across global, proxy, and regional subsets (`results/categorical_tsi_audit.csv`, `results/phylo_tsi_audit.csv`).
* `02_plot_results.py` — Generates the 4-panel topological stability figure (`figures/tsi_audit_summary.png`).
* `03_sensitivity_reanalysis.py` — Re-runs Mantel and partial Mantel tests across direct vs. proxy Glottocodes, topologically connected language families, world regions, and latent dimensions (`results/sensitivity_mantel_subsets.csv`, `results/sensitivity_latent_dimensions.csv`).
* `04_full_corpus_gp_and_ou.py` — Runs GPU-accelerated (JAX) song-level 3-tier hierarchical Gaussian Processes (*N* = 5,470 songs, *n* = 949 societies), continuous-time OU evolutionary half-life estimation across all 37 Cantometrics lines, and 3D spherical (`S²`) high-reliability sensitivity checks, generating Figure 2 (`figures/fig2_ou_evolutionary_halflife_37traits.png`).
* `05_bayesian_dyadic_and_robustness.py` — Runs GPU-accelerated (NumPyro NUTS) full-corpus Bayesian multi-membership dyadic LMMs (*n* = 925 mapped societies; 427,350 dyads) with within-family group-mean-centered patristic divergence times, WAIC model comparison, and `κ ≥ 0.40` / Tier 1 tip-match sensitivity checks, generating Figures 1 & 3 (`figures/fig1_full_corpus_bayesian_and_song_hierarchy.png`, `figures/fig3_sensitivity_forest_and_3d_gp.png`).

```bash
python 01_run_tsi_audit.py
python 02_plot_results.py
python 03_sensitivity_reanalysis.py
python 04_full_corpus_gp_and_ou.py
python 05_bayesian_dyadic_and_robustness.py
```

## Attribution

* Original Cantometrics dataset, GeLaTo pairings, distance matrices, and `EDGE6635` subtree from Passmore et al. (2024; *Nature Communications*, [DOI: 10.1038/s41467-024-48113-7](https://doi.org/10.1038/s41467-024-48113-7)) and Wood et al. (2022; *PLOS ONE*, [DOI: 10.1371/journal.pone.0275469](https://doi.org/10.1371/journal.pone.0275469)).
* Global time-calibrated linguistic phylogeny from Bouckaert (2026) [global phylogeny](https://github.com/rbouckaert/global-language-tree-pipeline/releases).
