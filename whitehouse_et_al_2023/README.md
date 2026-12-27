# Cultural Evolution & Global Seshat Reanalysis (2019-2023)

* **Scope:** Global & Multi-Clade Historical Polities (*n* = 292 global polities across 30-35 Natural Geographic Areas)
* **Primary Target Study:** Whitehouse et al. (2023), *Testing the Big Gods hypothesis with global historical data: a review and 'retake'*, *Religion, Brain & Behavior* ([DOI: 10.1080/2153599X.2022.2074085](https://doi.org/10.1080/2153599X.2022.2074085))
* **Follow-Up Multi-Driver Study:** Turchin et al. (2022), *Explaining the rise of moralizing religions*, *Religion, Brain & Behavior* ([DOI: 10.1080/2153599X.2022.2065345](https://doi.org/10.1080/2153599X.2022.2065345))
* **Prior Debate Studies:** Whitehouse et al. (2019), *Complex societies precede moralizing gods throughout world history*, *Nature* ([DOI: 10.1038/s41586-019-1043-4](https://doi.org/10.1038/s41586-019-1043-4)); Beheim et al. (2021), *Treatment of missing data determined conclusions regarding moralizing gods*, *Nature* ([DOI: 10.1038/s41586-021-03655-4](https://doi.org/10.1038/s41586-021-03655-4))

---

## TL; DR: The Studies and Current Analysis

* **The Big Question:** Did belief in all-seeing, punishing "Big Gods" help ancient societies grow into massive empires-or did growing empires invent moralizing religions later to keep order? Recent studies using the Seshat global history database (Whitehouse et al. 2023; Turchin et al. 2022) argued that moralizing religions did not drive social complexity, and that warfare, cavalry, and agriculture drove both instead.

* **The Statistical Catch:** Those studies tested their theories by linking dozens of unrelated world cultures onto a single global family tree and treating uneven historical records as uniform 100-year steps. In reality, mapping ~30 dispersed regions onto a global tree splits the data into 89 disconnected islands with very little shared history, creating a "topological mirage" where standard statistical models can miss real multi-century patterns or mistake random global noise for cause-and-effect.

* **What Happens When We Fix the Math:**
	1. **"Big Gods" still don't cause empires:** Across every test, moralizing religions never predict future social complexity, confirming that part of the original authors' conclusion.
	2. **Social complexity doesn't lead to "Big Gods":** At a global scale, when you control for cultural descent and geography (Galton's problem) and consider unlinked polities as representing individual observations rather than allowing models to pool them into a single big group, the proposed causal relationship (`SCP1 -> MHG/MSP`) disappears completely.
	3. **Growing societies do slowly adopt moralizing gods - if you look across centuries and reduce to well-connected clades:** Single-century snapshots miss the relationship, but when we measure how complex a society has been over a 300-year window within genuinely related language families and exclude less well-linked polities (reducing from 656 data points to *N* = 367 in 2023; *N* = 423 in 2022), rising complexity modestly predicts the later adoption of moralizing religions.
	4. **Warfare, agriculture, and pastoralism lose their statistical punch:** Once we account for disconnected family trees and the fact that missing historical records often leave 200-500+ year gaps between data points (giving religions more time to appear simply because more time passed), none of the material drivers in Turchin et al. (2022) reliably predict moralizing religion, not even in the reduced sample within connected cultural lineages.

* **Why It Matters:** Global historical databases are invaluable, but pooling unrelated cultures as if they were branches of one continuous family tree can produce misleading statistical certainty. Evaluating cultural evolution within connected historical lineages, or carefully specifying models to account for disconnected nodes as individual observations gives a much more reliable picture of how human societies and religions evolved.

---

## Overview & Background

This repository audits two main studies in the **Seshat "Big Gods" debate** using `pytstability` topological routing and continuous space-time controls:

1. **Primary Replication - Whitehouse et al. (2023):** Evaluates whether social complexity (`SPC1`) precedes binary Moralizing High Gods (`MHG`) across 30 regions (*N* = 656 transitions), building on Whitehouse et al. (2019) and Beheim et al. (2021).
2. **Follow-Up Audit - Turchin et al. (2022):** Evaluates whether external material drivers-specifically warfare (`MilTech`, `Cavalry`) and agriculture (`Agri`)-drive continuous Moralizing Supernatural Punishment (`MSP`) across 35 regions (*N* = 656 transitions).

Rather than modeling transitions as uniform 100-year steps across a single tree, the reanalysis tests what happens when we account for:
* Network fragmentation across unrelated language families (`TSI` vs. Dynamic Danger Horizon `Γ`),
* Continuous geographic and within-family patristic kernels (`exp(-d/1000 km) * exp(-|Δt|/500 yr)`),
* Actual elapsed sampling intervals (`Delta_T = Time_next - Time`), since consecutive approved rows often span 200-500+ years, and
* Secular calendar-time trends (`Time_z`) plus 300-year cumulative predictor exposure (`[t - 200, t]`), with NGA-clustered standard errors.

**Singleton-Insulated GP-GLMM:** As a final step, to verify that excluding disconnected singletons does not drive these results, I modified [a Gaussian Process Mixed-Effects architecture](https://github.com/lingdoc/constraints-endure-linguistics) (via `GPBoost`, without tree-boosting) to re-estimate the full *N* = 656 dataset, assigning each singleton micro-family/isolate an independent random-effect track alongside NGA random effects and the continuous 3D space-time exponential GP kernel.

---

## Unified Findings Across Both Studies

1. **Global Tree Fragmentation & Zero-Inflation (`TSI = 0.0030 < Γ = 0.0174`):** Mapping dispersed Seshat regions onto a global (Glottolog) phylogeny fractures the sample into **89 disconnected lineage components**, falling below the stability threshold. Restricting the discrete `Phylogeny` term to contemporaneous century slices (`Time == t1`) yields **69.2% exact zeros** in Whitehouse et al. (2023) and **75.3% exact zeros** in Turchin et al. (2022; where `Space` and `Phylogeny` were dropped from the final bootstrap models).
2. **Asymmetric Diffusion & No Reverse Causality:** Moralizing religion never predicts future complexity (`MHG -> SPC1`, *p* = 0.199; `MSP -> SPC1`, *p* = 0.140). Globally, binary `MHG` spreads horizontally across neighboring regions (`Space_Kernel`, *p* = 0.003), whereas `SPC1` rises over historical time (`Time_z`, *p* = 0.001-0.017) conditioned by linguistic lineage (`SPC1_Phylo_Kernel`, *p* = 0.034).
3. **Multi-Century Complexity (`SPC1_roll300`) Is Rescued Across Connected Clades:** While single-century snapshots (`SPC1(t)`) are null within individual clades, pooling all connected clades passing `TSI > Γ` (*N* = 367 transitions in 2023; *N* = 423 in 2022) and measuring **300-year rolling complexity** (`SPC1_roll300`) recovers a modest positive effect on both binary `MHG` (*p* = 0.041, preserved under L2 penalization) and continuous `MSP` (*p* = 0.021), alongside stronger secular time trends (`Time_z`, *p* = 0.005) and elapsed interval length (`Delta_T`, *p* = 0.006-0.041).
4. **Material Sub-Drivers in Turchin et al. (2022) Are Null Under Clade Routing:** Once re-estimated within connected `TSI > Γ` clades with NGA-clustered standard errors and continuous temporal controls, none of the 2022 material variables-neither single-century nor 300-year rolling **military technology** (*p* = 0.283), **cavalry** (*p* = 0.405), **agriculture** (*p* = 0.779), nor **pastoralism** (*p* = 0.835)-significantly predict future `MSP`.
5. **Elapsed Sampling Intervals (`Delta_T`) & Singleton-Insulated GP-GLMM (*N* = 656):** Although Seshat is structured on a 100-year grid, filtering out rows with missing religious data (`MSP_approv != 1`) leaves consecutive rows within an NGA separated by **200-500+ years** (`Delta_T = Time_next - Time`), giving transitions longer cumulative exposure windows. Re-estimating the full *N* = 656 dataset with a Gaussian Process Mixed-Effects model that insulates singleton lineages on independent random-effect tracks alongside a continuous 3D space-time exponential GP kernel confirms that excluding singletons does not drive the current conclusions: `SPC1_roll300` becomes non-significant for both binary `MHG` (*p* = 0.577) and continuous `logMSP` (*p* = 0.101), leaving `Delta_T_z` (*p* < 0.001) as the strongest time-varying predictor (while only `Cavalry_roll300`, *p* = 0.003, remains significant globally among the 2022 material drivers; potentially an artifact of collinearity with MSP adoption in isolated cultures).

---

## Summary Diagnostics

* **Global Glottolog Tree (2022 & 2023 Samples):** *n* = 292 polities, 89 structural components, `TSI = 0.0030` vs. `Γ = 0.0174` (**FAIL / Alert**).
* **Connected Clades (`N >= 5` Polities):** All 8 major families pass `TSI > Γ`, led by Sino-Tibetan (`0.3626`), Afro-Asiatic (`0.0599`), Austronesian (`0.0398`), and Indo-European (`0.0227`).
* **Primary Analysis - 2023 Multi-Clade Routed Logit (*N* = 367):** `SPC1_roll300` *p* = 0.041, `Delta_T` *p* = 0.041, `Time_z` *p* = 0.005, `MHG -> SPC1` *p* = 0.199.
* **Follow-Up Analysis - 2022 Multi-Clade Routed OLS (*N* = 423):** `SPC1_roll300` *p* = 0.021, `Delta_T` *p* = 0.006, `MilTech_roll300` *p* = 0.283, `Cavalry_roll300` *p* = 0.405, `Agri_roll300` *p* = 0.779, `MSP -> SPC1` *p* = 0.140.
* **Full-Sample Singleton-Insulated GPGLMM (N = 656):** 2023 `MHG` (`SPC1_roll300` *p* = 0.577, `Delta_T_z` *p* = 0.0005); 2022 `logMSP` (`SPC1_roll300` *p* = 0.101, `Delta_T_z` *p* < 0.001, `Cavalry_roll300` *p* = 0.003, `MilTech_roll300` *p* = 0.312, `Agri_roll300` *p* = 0.076, `Pastor_roll300` *p* = 0.996).

---

## Repository Structure & Usage

* `data/` - local copies of the Seshat 2019/2021/2023 tables, `Glottolog_Languages.csv`, and `indoeuropean-C.tre`.
* `data/turchin_2022/` - local copies of the Turchin (2022) tables (`MSP_TableData.Rdata`, `PolsVars.Rdata`)
* `01_run_tsi_audit.py` - Runs `pytstability` across global and clade-level trees.
* `02_plot_results.py` - Generates topological stability comparison plots in `figures/`.
* `03_sensitivity_reanalysis.py` - Re-analyzes Whitehouse et al. (2023) across global and `TSI > Γ` routed clades (*N* = 367) with MLE and L2-penalized logits.
* `04_audit_turchin_2022.py` - Audits Turchin et al. (2022) zero-inflation, clade `TSI`, and 300-year rolling multi-driver models (*N* = 423).
* `05_gpglmm_routing.py` - Re-estimates the full *N* = 656 transition dataset (2023 binary `MHG`, 2022 continuous `logMSP`, and reverse `SPC1`) using a GP-GLMM to insulate singleton lineages on independent random-effect tracks alongside a continuous 3D space-time exponential GP kernel, saving results to `results/gpglmm_reanalysis.csv`.

```bash
python 01_run_tsi_audit.py
python 02_plot_results.py
python 03_sensitivity_reanalysis.py
python 04_audit_turchin_2022.py
python 05_gpglmm_routing.py

```

## Attribution

* Seshat historical datasets from Whitehouse et al. ([2019](https://github.com/pesavage/moralizing-gods), [2023](https://osf.io/dgmf5)), Beheim et al. ([2021](https://github.com/babeheim/moralizing-gods-reanalysis)), and Turchin et al. ([2022](https://doi.org/10.1080/2153599X.2022.2065345)).
* Glottolog taxonomy (`Glottolog_Languages.csv`) and calibrated Bayesian Indo-European phylogeny (`indoeuropean-C.tre`) from [Blasi et al. (2019)](https://github.com/IVS-UZH/response2TU) / [Glottolog](https://glottolog.org/).
