# Assessing Dynamics in Human Evolution

This repository contains cross-domain evolutionary replications evaluated via the Topological Stability Index (TSI) using the [`pytstability` package](https://github.com/lingdoc/pytstability).

## What Is the Topological Stability Index (TSI)?

Comparative evolutionary models rely on geographic and phylogenetic networks to infer how traits change over time. When sampled populations are overly isolated, parameter estimates can become unstable or collapse toward zero. TSI quantifies joint spatial and structural connectivity against a minimum safety ceiling, the **Dynamic Danger Horizon (Γ)**.

---

## Studies in This Repository

* **[Jackson et al. (2019)](jackson_et_al_2019/README.md)** — *Linguistic & Cultural Evolution / Global CLICS3* (*n* = 1,762 global Glottocodes across 202 families; *n* = 889 across 20 modular families): Global CLICS3 TSI = `0.0131` (`ALERT` < `Γ = 0.0141`, 202 disconnected lineages) and South America TSI = `0.0109` (`ALERT` < `Γ = 0.0146`) vs. Eurasia TSI = `0.0589` (`PASS` > `Γ = 0.0095`); sensitivity reanalysis shows the family-level geographic proximity correlation (`r = -0.2603`) is a macroarea step-function artifact (`same_macroarea` *p* < 0.001, centroid distance *p* = 0.767), while at the individual language level (`n = 178`), phylogenetic proximity (`coef = +0.4914`, *p* = 0.019) outweighs continuous geographic distance (`p = 0.063`) and preserves emotion colexifications across >3,000 km (`0.1151` vs. `0.1007` for unrelated neighbors). > *[Emotion semantics show both cultural variation and universal structure](https://doi.org/10.1126/science.aaw8160)*

* **[Whitehouse et al. (2019, 2023) & Beheim et al. (2021)](whitehouse_et_al_2023/README.md)** — *Cultural Evolution / Global & Indo-European* (*n* = 292 global polities; *n* = 71 IE): Global Glottolog TSI = `0.0030` (`ALERT` < Γ = `0.0174`, `89` disconnected components) vs. IE Clade TSI = `0.0288` (`PASS` > Γ = `0.0104`); sensitivity reanalysis exposes a `69.2%`-zero coding artifact in Whitehouse et al.'s `Phylogeny` term (`coef = 23.52` -> `1.53`, *p* = `0.385`), showing horizontal spatial diffusion (`coef = 3.49`, *p* = `0.002`) tracks MHG spread globally while prior Social-Political Complexity (`SPC1`, *p* = `0.300` in IE) and reverse causality (*p* = `0.515`) fail to hold up. > *[Testing the Big Gods hypothesis with global historical data: a review and 'retake'](https://doi.org/10.1080/2153599X.2022.2074085)*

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
* `01_run_tsi_audit.py`, `02_plot_results.py` & `03_sensitivity_reanalysis.py` — Reproducible audit, plotting, and sensitivity scripts
* `README.md` — Study findings and data attribution

---

## License & Data Attribution

* **Code:** Replication scripts are licensed under the [MIT License](LICENSE).
* **Data:** Included datasets remain under their original authors' licenses; see each study's `README.md` for details.
