# Assessing Dynamics in Human Evolution

This repository contains cross-domain evolutionary replications evaluated via the Topological Stability Index (TSI) using the [`pytstability` package](https://github.com/lingdoc/pytstability).

## What Is the Topological Stability Index (TSI)?

Comparative evolutionary models rely on geographic and phylogenetic networks to infer how traits change over time. When sampled populations are overly isolated, parameter estimates can become unstable or collapse toward zero. TSI quantifies joint spatial and structural connectivity against a minimum safety ceiling, the **Dynamic Danger Horizon (Γ)**.

## What does `ALERT` mean?

The TSI provides information regarding how default statistical models will treat your data. The `ALERT` status simply means that the data is disconnected. At this level of network connectivity, individual nodes/observations may be either dropped completely from the statistical model or over-pooled with other disconnected observations, leading to a "topological mirage" that introduces spurious correlations. In some cases there may be good theoretical justification for allowing this, but in most cases model specifications should account for low TSI by routing disconnected nodes to separate variance tracks or via other topology-aware methods.

---

## Studies in This Repository

* **[Skirgård et al. (2023)](skirgard_et_al_2023/README.md)** — *Linguistic Evolution / Global Grambank* (*n* = 1,404 languages across 153 Glottolog v4.4 / 154 Glottolog v5.4 families and 113 binary structural features; *n* = 1,403 matched onto Bouckaert 2026): Discrete Glottolog families clear the Danger Horizon globally (`v4.4 TSI = 0.0161`, `v5.4 TSI = 0.0160 > Γ = 0.0128`, `1.25× Γ`) and in 5 of 6 macroareas (South America `ALERT` at `0.67× Γ`), whereas grafting all families onto continuous global supertrees collapses structural components and triggers global `ALERT`s (`EDGE6635 TSI = 0.0016`, `0.13× Γ`; `Bouckaert 2026 TSI = 0.0016`, `0.14× Γ` at 500 km); GPU variance-components, continuous-time OU modeling on Bouckaert (2026), and Bayesian dyadic reanalysis confirm that phylogenetic inheritance (`63.8%` on `EDGE6635` vs. `7.3%` spatial diffusion; `55.5%` OU share and median half-life `t₁/₂ = 13.22 kyr` on Bouckaert 2026) and joint ancestry + spatial modeling (`ΔELPD_WAIC = +5,172.3` over geography alone; `β_fam = -0.772`, `β_phylo = +0.230`, `β_geo = +0.110`) robustly capture multi-millennial grammatical conservation. > *[Grambank reveals the importance of genealogical constraints on linguistic diversity and highlights the impact of language loss](https://doi.org/10.1126/sciadv.adg6175)*

* **[Passmore et al. (2024)](passmore_et_al_2024/README.md)** — *Cultural & Musical Evolution / Global Cantometrics* (*N* = 5,470 songs across *n* = 949 societies; *n* = 925 mapped onto Bouckaert 2026): Genomic matching in the original study pruned the corpus to *n* = 117 societies (87.7% attrition); expanding to all *n* = 925 mapped societies (427,350 dyads) with within-family centered Bouckaert (2026) patristic divergence improves out-of-sample predictive accuracy by ΔELPD_WAIC = +580.1 (>16 SE) over geography alone, capturing both macro-family homology (β_fam = -0.122, 94% HDI [-0.128, -0.115]) and continuous within-family patristic divergence (β_phylo = +0.021, 94% HDI [+0.016, +0.026]), while song-level continuous-time OU Gaussian Processes across all 5,470 recordings show that surface performance features diffuse rapidly (*t*₁/₂ < 0.5 kyr) whereas structural architecture—polyphonic type (14.2%, *t*₁/₂ = 4.8 kyr), interval size (12.3%, *t*₁/₂ = 5.0 kyr), textual repetition (10.2%, *t*₁/₂ = 9.4 kyr), and vocal pitch register (9.1%, *t*₁/₂ = 15.6 kyr)—retains multi-millennial vertical ancestry across κ ≥ 0.40 and direct Tier 1 tip-match filters. > *[Global musical diversity is largely independent of linguistic and genetic histories](https://doi.org/10.1038/s41467-024-48113-7)*

* **[Passmore & Jordan (2020)](passmore_jordan_2020/README.md)** — *Cultural Evolution / Austronesian, Bantu & Uto-Aztecan* (*n* = 176 societies: 85 AN, 69 BT, 22 UA): All three clades and the pooled 3-family forest clear the Danger Horizon (AN TSI = 0.1225 vs. Γ = 0.0054 ; BT TSI = 0.3080 vs. Γ = 0.0041 ; UA TSI = 0.0855 vs. Γ = 0.0055 ; 3-family forest TSI = 0.0290 = 4.04× Γ = 0.0072), ruling out global graph collapse; sensitivity reanalysis shows strict 3-way intersection rules prune 34 published rows to 11 testable pairs, whereas pooling raw .btdata files with normalized intra-family patristic and 1,000 km spatial kernels yields 27 well-behaved models (4 empty-cell quasi_separated) and 10 effects at *p* < 0.05 (led by Iroquois preferred and permitted cross-cousin marriage, coef = +1.891 , *p* = 0.000057 and coef = +2.550 , *p* = 0.000370). > *[No universals in the cultural evolution of kinship terminology](https://doi.org/10.1017/ehs.2020.41)*

* **[Jackson et al. (2019)](jackson_et_al_2019/README.md)** — *Linguistic & Cultural Evolution / Global CLICS3* (*n* = 1,762 global Glottocodes across 202 families; *n* = 889 across 20 modular families): Global CLICS3 TSI = `0.0131` (`ALERT` < `Γ = 0.0141`, 202 disconnected lineages) and South America TSI = `0.0109` (`ALERT` < `Γ = 0.0146`) vs. Eurasia TSI = `0.0589` (`PASS` > `Γ = 0.0095`); sensitivity reanalysis shows the family-level geographic proximity correlation (`r = -0.2603`) is a macroarea step-function artifact (`same_macroarea` *p* < 0.001, centroid distance *p* = 0.767), while at the individual language level (`n = 178`), phylogenetic proximity (`coef = +0.4914`, *p* = 0.019) outweighs continuous geographic distance (`p = 0.063`) and preserves emotion colexifications across >3,000 km (`0.1151` vs. `0.1007` for unrelated neighbors). > *[Emotion semantics show both cultural variation and universal structure](https://doi.org/10.1126/science.aaw8160)*

* **[Whitehouse et al. (2019, 2023), Beheim et al. (2021) & Turchin et al. (2022)](whitehouse_et_al_2023/README.md)** — *Cultural Evolution / Global & Multi-Clade Seshat* (*n* = 292 polities; *N* = 656 transitions): Global Glottolog TSI = `0.0030` (`ALERT` < `Γ = 0.0174`, `89` disconnected components) vs. 8 connected clades passing `TSI > Γ` (led by Sino-Tibetan `0.3626`, Afro-Asiatic `0.0599`, Austronesian `0.0398`, and Indo-European `0.0227`). Reanalysis shows that coding the contemporaneous Phylogeny term on a sparse global tree yields `69.2%`–`75.3%` exact-zeros, and pooling connected clades (*N* = 367 in 2023; *N* = 423 in 2022) recovers only a modest 300-year rolling complexity slope (`SPC1_roll300` *p* = `0.041` for `MHG`; *p* = `0.021` for `MSP`) alongside non-significant reverse causality (*p* = `0.140`–`0.199`) and null 2022 material drivers (`MilTech` *p* = `0.283`, `Cavalry` *p* = `0.405`, `Agri` *p* = `0.779`, `Pastor` *p* = `0.835`). When all *N* = 656 transitions are evaluated in a topology-aware 3D space-time GP-GLMM that routes disconnected singletons onto independent variance tracks and controls for uneven sampling intervals (`Delta_T_z`, *p* < 0.001), social complexity has no statistically significant effect on either binary `MHG` (*p* = `0.577`) or continuous `MSP` (*p* = `0.101`). > *[Testing the Big Gods hypothesis with global historical data: a review and 'retake'](https://doi.org/10.1080/2153599X.2022.2074085)* & *[Explaining the rise of moralizing religions](https://doi.org/10.1080/2153599X.2022.2065345)*

* **[Blasi et al. (2019)](blasi_et_al_2019/README.md)** — *Linguistic Evolution / Global & Indo-European* (*n* = 2,002 global; *n* = 52 IE): Global TSI = `0.0126` (`ALERT` < Γ = `0.0139`) vs. IE TSI = `0.1502` (`PASS` > Γ = `0.0065`, `0 / 200` posterior alerts); sensitivity reanalysis confirms the subsistence effect in connected families (`OR = 2.72–2.74`) while revealing over-smoothing and a null effect in South America (`OR = 1.02`, *p* = `0.9331`). > *[Human sound systems are shaped by post-Neolithic changes in bite configuration](https://doi.org/10.1126/science.aav3218)*

* **[Watts et al. (2016)](watts_et_al_2016/README.md)** — *Cultural Evolution / Austronesian* (*n* = 93): Baseline TSI = `0.1258` (Γ = `0.0045`, `0 / 100` posterior alerts), confirming global stability alongside severe sparsity in high-stratification (`0.0280`) and sacrifice (`0.0389`) subsets. > *[Ritual human sacrifice promoted and sustained the evolution of stratified societies](https://doi.org/10.1038/nature17159)*

---

## Related Replication Repositories

Earlier cross-domain TSI audits are maintained in dedicated repositories:

* **Biology:** [Munstermann et al. (2022)](https://github.com/lingdoc/constraints-endure-biology)
* **Culture:** [Baumard et al. (2022)](https://github.com/lingdoc/constraints-endure-culture)
* **Linguistics:** [Verkerk et al. (2026)](https://github.com/lingdoc/constraints-endure-linguistics)

---

## Repository Conventions

Each study directory in this repository follows a standardized layout:

* `data/` — Original trait tables, coordinates, and phylogenies
* `results/` — Posterior and sub-sample audit outputs
* `figures/` — Diagnostic visualizations
* `01_run_tsi_audit.py`, `02_plot_results.py` & `03_sensitivity_reanalysis.py` — Reproducible audit, plotting, and sensitivity scripts. Additional scripts may be added for various reanalyses on a study-by-study basis.
* `README.md` — Study findings and data attribution

---

## License & Data Attribution

* **Code:** Replication scripts are licensed under the [MIT License](LICENSE).
* **Data:** Included datasets remain under their original authors' licenses; see each study's `README.md` for details.
