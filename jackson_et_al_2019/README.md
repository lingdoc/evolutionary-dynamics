# Jackson et al. (2019) — Emotion Colexification & Geographic Diffusion Audit

* **Domain:** Linguistic & Cultural Evolution / CLICS3 (*n* = 1,762 geolocated Glottocodes across 202 families; *n* = 889 across 20 modular families)
* **Target Study:** Jackson et al. (2019), *Emotion semantics show both cultural variation and universal structure*, *Science* ([DOI: 10.1126/science.aaw8160](https://doi.org/10.1126/science.aaw8160))

---

## What the Original Study Claimed

Jackson et al. (2019) looked at how languages group 24 emotion concepts under the same word (**colexification**, such as using one word for both *grief* and *regret*) using data from 2,474 spoken language varieties in CLICS3. They grouped those languages into 20 family networks, compared each pair of families with the Adjusted Rand Index (ARI), and made two big claims:

1. **Universal structure:** Across families, emotion words organize around two shared dimensions - pleasantness (**valence**) and energy level (**activation**).
2. **Borrowing across space:** Families closer together on the map share more similar emotion networks (`r = -0.26`, `p < 0.001` across all 190 pairs; `r = -0.29`, `p = 0.03` across 57 permutation-robust pairs), which the authors read as evidence that neighboring cultures borrow emotion meanings from one another.

## What This Audit Does

This folder runs two checks on the study's data and code:

1. **Sample-structure check (`01_run_tsi_audit.py`):** Tests whether languages in the dataset are connected enough across space and family trees to support cross-group comparisons, using the Topological Stability Index (`TSI`) against the minimum safety cutoff (`Γ`).
2. **Reanalysis of the geography claim (`03_sensitivity_reanalysis.py`):** Reproduces the original correlations from `Geography.R`, then tests whether distance still predicts similarity once continental regions, family sample sizes, network density, and shared language ancestry are taken into account.

## What Holds Up vs. What Breaks Down

The audit leaves the **valence and activation** finding intact inside well-sampled language families, where internal connections are strong (`TSI = 0.4811–1.3899`). However, it exposes three problems with the study's **geographic borrowing** argument:

1. **Pooling all languages hides severe regional gaps:**
   * Combining all 1,762 geolocated CLICS3 languages across 202 separate families drops stability below the safety cutoff (`TSI = 0.0131` vs. `Γ = 0.0141`, `ALERT`).
   * **Eurasia** (`n = 406`, 29 families) is well connected (`TSI = 0.0589` vs. `Γ = 0.0095`, `PASS`), while **South America** (`n = 163`, 50 families) is split into many small, disconnected families (`TSI = 0.0109` vs. `Γ = 0.0146`, `ALERT`). Narrowing to the 20 modular families (`n = 889`) clears the cutoff (`TSI = 0.0612` vs. `Γ = 0.0119`, `PASS`), though uneven regional sampling still carries over into the pairwise comparisons.
2. **The distance correlation (`r = -0.26`) comes from a continental divide, not smooth borrowing:**
   * This script reproduces the original numbers (`r = -0.2603`, `p = 0.000286` for `N = 190` pairs; `r = -0.2861`, `p = 0.030995` for `N = 57` permutation-robust pairs).
   * The original script (`Geography.R`) drew one straight line across all family pairs without separating same-region pairs from cross-ocean pairs. Once split, **distance explains nothing inside either group**: neither within the same macroarea (`N = 67`, `r = +0.1524`, `p = 0.218`) nor across different macroareas (`N = 123`, `r = -0.0556`, `p = 0.541`).
   * In a regression controlling for shared macroarea (`same_macroarea`), smaller family size (`log_min_used`), and network density (`mean_density`), being in the **same macroarea** predicts higher similarity (`coef = +0.0830`, `p < 0.001`), while **distance in kilometers drops to zero** (`coef = +0.0007`, `p = 0.767`). Measuring language-by-language distance directly (`exp(-d / 1000 km)`) also shows no significant distance trend (`coef = -0.1395`, `p = 0.084`).
3. **Shared family history predicts emotion overlap better than distance does:**
   * In the raw graph (`network-1-families.gml`), only 178 of 1,762 geolocated languages (`10.1%`, across 44 families) actually have direct links between two emotion concepts before random-walk smoothing fills in gaps.
   * Across those 178 languages, **related languages more than 3,000 km apart** (`mean cosine similarity = 0.1151`, `N = 132` pairs) are just as similar as **unrelated neighbors less than 1,000 km apart** (`mean = 0.1007`, `N = 560` pairs; Welch `t = 0.57`, `p = 0.572`), while related languages under 1,000 km apart score highest (`0.2370`).
   * When tested together, **closeness on the Glottolog family tree** (`phylo_prox`, `coef = +0.4914`, `p = 0.019`) and **same macroarea** (`coef = +0.0378`, `p = 0.004`) both predict shared emotion links, whereas **continuous geographic distance** (`space_kernel`, `coef = +0.0565`, `p = 0.063`) falls short of significance. Inside Austronesian (`28` pairs), similarity does not drop with distance across the Indo-Pacific (`r = +0.2278`, `p = 0.244`).

---

## Summary Diagnostics

| Dataset Subset | Sample Size | Families | Spatial Groups (`500 km`) | Family Groups | `TSI` | Cutoff (`Γ`) | Result |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Global CLICS3 (All Languages)** | 1,762 langs | 202 | 95 | **202** | **`0.0131`** | `0.0141` | **`ALERT`** (`0.92× Γ`); fragmented across 202 families |
| **South America Macroarea** | 163 langs | 50 | 8 | **50** | **`0.0109`** | `0.0146` | **`ALERT`** (`0.75× Γ`); many small, separate families |
| **Eurasia Macroarea** | 406 langs | 29 | 36 | 29 | **`0.0589`** | `0.0095` | **`PASS`** (`6.21× Γ`); well-connected region |
| **20 Modular Families Pool** | 889 langs | 20 | 75 | 20 | **`0.0612`** | `0.0119` | **`PASS`** (`5.16× Γ`); distance `p = 0.767` w/ macroarea ctrl |
| **Indo-European (Bayesian Tree)** | 44 langs | 1 | 19 | 1 | **`0.4811`** | `0.0113` | **`PASS`** (`42.61× Γ`); stable single family |
| **Indo-European (Glottolog)** | 123 langs | 1 | 19 | 1 | **`1.3232`** | `0.0070` | **`PASS`** (`189.78× Γ`); strong internal links |
| **Austronesian (Glottolog)** | 231 langs | 1 | 25 | 1 | **`1.3899`** | `0.0079` | **`PASS`** (`175.64× Γ`); no Pacific distance drop (`p = 0.244`) |
| **Sino-Tibetan (Glottolog)** | 124 langs | 1 | 11 | 1 | **`1.2331`** | `0.0046` | **`PASS`** (`269.59× Γ`); strong internal links |
| **Atlantic-Congo (Glottolog)** | 121 langs | 1 | 8 | 1 | **`1.2540`** | `0.0045` | **`PASS`** (`277.86× Γ`); strong internal links |

![Topological Stability Comparison](figures/tsi_jackson_2019_comparison.png)

---

## Files & How to Run

* `data/` — Language metadata (`languages_v2.csv`), family network stats (`clics3_All_Fam_Info.csv`), pairwise family ARI and distance table (`integrated_file.csv`), raw colexification graph (`network-1-families.gml`), emotion word list (`emotion_concepts.txt`), Glottolog taxonomy (`Glottolog_Languages.csv`), and dated Indo-European tree (`indoeuropean-C.tre`).
* `01_run_tsi_audit.py` — Runs `pytstability` on the full dataset, the 20-family subset, macroareas, and single families, saving `results/jackson_2019_tsi_audit_summary.csv`.
* `02_plot_results.py` — Builds `figures/tsi_jackson_2019_comparison.png`.
* `03_sensitivity_reanalysis.py` — Reproduces the `Geography.R` correlations (`r = -0.2603` / `-0.2861`), splits same-macroarea and cross-macroarea pairs, and compares family tree closeness against geographic distance across the `N = 178` languages with direct emotion links, saving `results/jackson_2019_sensitivity_summary.csv`.

```bash
python 01_run_tsi_audit.py
python 02_plot_results.py
python 03_sensitivity_reanalysis.py
```

## Data Sources

* CLICS3 emotion colexification networks, language metadata, and pairwise family ARI/distance files from Jackson et al. ([2019, OSF `d9tr5`](https://osf.io/d9tr5)).
* Glottolog taxonomy (`Glottolog_Languages.csv`) and calibrated Bayesian Indo-European phylogeny (`indoeuropean-C.tre`) from [Blasi et al. (2019)](https://github.com/IVS-UZH/response2TU) / [Glottolog](https://glottolog.org).
