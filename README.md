# Assessing Dynamics in Human Evolution

This repository contains cross-domain evolutionary replications evaluated via the Topological Stability Index (TSI) using the [`pytstability` package](https://github.com/lingdoc/pytstability).

## What Is the Topological Stability Index (TSI)?

Comparative evolutionary models rely on geographic and phylogenetic networks to infer how traits change over time. When sampled populations are overly isolated, parameter estimates can become unstable or collapse toward zero. TSI quantifies joint spatial and structural connectivity against a minimum safety ceiling, the **Dynamic Danger Horizon (Γ)**.

---

## Studies in This Repository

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
* `01_run_tsi_audit.py` & `02_plot_results.py` — Reproducible execution scripts
* `README.md` — Study findings and data attribution

---

## License & Data Attribution

* **Code:** Replication scripts are licensed under the [MIT License](LICENSE).
* **Data:** Included datasets remain under their original authors' licenses; see each study's `README.md` for details.
