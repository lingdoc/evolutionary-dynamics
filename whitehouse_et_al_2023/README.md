# Whitehouse et al. (2019, 2023) & Beheim et al. (2021) — Cultural Evolution / Global Seshat

* **Domain:** Cultural Evolution / Global & Indo-European (*n* = 292 global polities; *n* = 71 IE polities)
* **Primary Target Study:** Whitehouse et al. (2023), *Testing the Big Gods hypothesis with global historical data: a review and 'retake'*, *Religion, Brain & Behavior* ([DOI: 10.1080/2153599X.2022.2074085](https://doi.org/10.1080/2153599X.2022.2074085))
* **Prior Debate Studies:** Whitehouse et al. (2019), *Complex societies precede moralizing gods throughout world history*, *Nature* ([DOI: 10.1038/s41586-019-1043-4](https://doi.org/10.1038/s41586-019-1043-4)); Beheim et al. (2021), *Treatment of missing data determined conclusions regarding moralizing gods*, *Nature* ([DOI: 10.1038/s41586-021-03655-4](https://doi.org/10.1038/s41586-021-03655-4))

---

## Background: The 2019–2023 "Big Gods" Debate

Do beliefs in **Moralizing High Gods (MHG)**—supernatural beings that monitor and punish human misconduct—enable small societies to scale up into complex states, or do complex states emerge first and adopt moralizing religions afterward?

* **2019 (Whitehouse et al.):** Analyzing the Seshat global historical databank across 30 Natural Geographic Areas (NGAs), the authors argued that **Social-Political Complexity (`SPC1`) rises before Moralizing High Gods appear**, challenging the strong form of the "Big Gods" hypothesis.
* **2021 (Beheim et al.):** A reanalysis demonstrated that the 2019 result hinged on treating missing historical records (`NA`) as true absences; restricting models to directly coded observations reversed or weakened the temporal sequence.
* **2023 (Whitehouse et al. "Retake"):** Whitehouse et al. returned with an expanded dataset (`N = 656` century-to-century polity transitions) and a revised regression pipeline (`1Anlz_MHG.R` and `2Anlz_SPC1.R`). They concluded that `SPC1` at time \(t\) predicts Moralizing High Gods at \(t + 100\) years (`p = 0.025`), that Moralizing High Gods do not predict future `SPC1` (`p = 0.515`), and that shared linguistic descent (`Phylogeny`, `coef = 23.52`) is the dominant control variable while geographic proximity (`Space`) can be omitted.

---

## Key Findings

1. **Spatial Diffusion Confounds the Global Picture, and Neither Causal Direction Survives Topological Scrutiny:**
   * **How Time Is Modeled:** Following Whitehouse et al.'s longitudinal design, each observation tests whether prior state variables at century \(t\) predict outcomes in the next century (\(t + 100\)), while weighting spatial and phylogenetic neighbors by an exponential temporal decay kernel (`exp(-|Δt| / 500 years)`).
   * **Big Gods → Social-Political Complexity (`MHG -> SPC(t+1)`):** Fails in Whitehouse et al.'s 2023 global model (`p = 0.515`), in our symmetric spatial/phylogenetic OLS (`coef = -0.017, p = 0.160`), and within the Indo-European clade (`p = 0.364`).
   * **Social-Political Complexity → Big Gods (`SPC1 -> MHG(t+1)`):** Whitehouse et al.'s 2023 finding relied on dropping geographic distance (`Space`) and keeping a flawed `Phylogeny` term. In `1Anlz_MHG.R`, phylogenetic similarity was restricted strictly to contemporaneous polities (`Time == t1`), collapsing **69.2% (`454 / 656`)** of observations to `0.0` and causing quasi-separation (`coef = 23.52, p < 0.001`). While a global NGA-clustered logit still shows a positive `SPC1` slope (`coef = 2.63, p = 0.001`), that estimate is pooled across a severely fragmented global graph (`TSI = 0.0030 < Γ`) alongside strong horizontal geographic diffusion (`Space_Kernel`, `coef = 3.49, p = 0.002`). Once restricted to a topologically connected clade where comparative estimation is valid (**Indo-European**), the effect of prior `SPC1` on future MHG adoption disappears (`coef = -6.10, p = 0.300`).
2. **Asymmetric Diffusion: `MHG` Spreads Horizontally Across Space, While `SPC1` Tracks Vertical Linguistic Lineages:**
   * Linguistic trees serve as the standard independent proxy for deep population ancestry, whereas moralizing religions are proselytizing systems that frequently cross language boundaries. Replacing the `69.2%`-zero artifact with continuous exponential distance kernels (`exp(-d / 1000 km)`) and a Glottolog patristic tree kernel (`Phylo_Tree_Kernel`) with NGA-clustered standard errors reveals a sharp contrast in how the two traits spread: **horizontal geographic proximity (`Space_Kernel`, `coef = 3.49, p = 0.002`) strongly predicts `MHG` adoption while vertical linguistic descent is null (`coef = 1.53, p = 0.385`)**. Conversely, in the symmetric complexity model, **next-century `SPC1` tracks vertical linguistic/demographic ancestry (`SPC1_Phylo_Kernel`, `coef = 0.106, p = 0.028`) with weaker horizontal spillover (`SPC1_Space_Kernel`, `coef = 0.063, p = 0.088`)**. Rather than one trait causing the other in isolation, moralizing religions spread across neighboring regions while state complexity exhibits stronger continuity within related linguistic lineages.
3. **Why Global Seshat Phylogenetic Models Break Down (`pytstability`):**
   * Because Seshat samples 30 widely dispersed regions across unrelated language families, mapping the global sample onto a real **Glottolog `Family_ID` tree** fractures the network into **89–102 disconnected lineage components**. This drops `TSI` to `0.0030`—well below the Dynamic Danger Horizon (`Γ = 0.0174`)—triggering a `PIPELINE CRASH ALERT`. Restricting the analysis to a single well-connected clade (**Indo-European**, mapped to calibrated Bayesian divergence times in `indoeuropean-C.tre`) restores topological stability (`TSI = 0.0288 > Γ = 0.0104`, `10` components), where prior `SPC1` no longer predicts MHG adoption.

---

## Summary Diagnostics

| Audit / Model Specification | Sample Size | Structural Representation | Spatial Comp (`1,000 km`) | Struct Comp | `TSI` | Horizon (`Γ`) | Status / Verdict |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **Whitehouse 2019 (`ImpDatRepl`)** | 285 pols / 413 obs | Seshat Categorical | 29 | 77 | `0.0277` | `0.0141` | `1.97× Γ` (Fragile) |
| **Beheim 2021 (Direct MHG)** | 191 pols / 527 obs | Seshat Categorical | 28 | 20 | **`0.0782`** | `0.0140` | `5.58× Γ` (Robust on coarse labels) |
| **Whitehouse 2023 (`1Anlz_MHG`)** | 285 pols / 656 pairs | Seshat Categorical | 26 | 56 | `0.0277` | `0.0131` | `2.12× Γ`; `69.2%` zero `Phylogeny` (`coef = 23.52`) |
| **Whitehouse 2023 (Global Glottolog)** | 292 polities | **Glottolog `Family_ID` Tree** | 26 | **89** | **`0.0030`** | `0.0174` | **`ALERT`** (`0.17× Γ`); Patristic `Phylo` `p = 0.385`, `Space` `p = 0.002` |
| **Beheim 2021 (Global Glottolog)** | 287 polities | **Glottolog `Family_ID` Tree** | 30 | **102** | **`0.0030`** | `0.0178` | **`ALERT`** (`0.17× Γ`); Global tree fragmentation |
| **Indo-European Clade Subset** | 71 polities | **Bayesian `indoeuropean-C.tre`** | 12 | **10** | **`0.0288`** | `0.0104` | **`PASS`** (`2.78× Γ`); `SPC1` `p = 0.300`, `Phylo` `p = 0.385–0.642` |

![Topological Stability Comparison](figures/tsi_exact_2023_retake_comparison.png)

---

## Repository Contents & Usage

* `data/` — Local copies of Seshat `.Rdata`/`.csv` tables, `Glottolog_Languages.csv`, and `indoeuropean-C.tre`.
* `01_run_tsi_audit.py` — Runs `pytstability` on the global Glottolog tree (`n = 292`) and calibrated Indo-European tree (`n = 71`), writing `results/global_tree_audit_summary.csv`.
* `02_plot_results.py` — Generates `figures/tsi_exact_2023_retake_comparison.png`.
* `03_sensitivity_reanalysis.py` — Runs the NGA-clustered forward logit (`SPC1 -> MHG(t+1)`) and symmetric reverse OLS (`MHG -> SPC1(t+1)`) with continuous spatial and patristic tree kernels (`N = 656`), writing `results/regression_replication_summary.csv` and `results/reverse_spc1_spatial_summary.csv`.

```bash
python 01_run_tsi_audit.py
python 02_plot_results.py
python 03_sensitivity_reanalysis.py
```

## Data Attribution

* Seshat historical datasets from Whitehouse et al. ([2019](https://github.com/pesavage/moralizing-gods), [2023](https://osf.io/dgmf5)) and Beheim et al. ([2021](https://github.com/babeheim/moralizing-gods-reanalysis)).
* Glottolog taxonomy (`Glottolog_Languages.csv`) and calibrated Bayesian Indo-European phylogeny (`indoeuropean-C.tre`) from [Blasi et al. (2019)](https://github.com/IVS-UZH/response2TU) / [Glottolog](https://glottolog.org/).
