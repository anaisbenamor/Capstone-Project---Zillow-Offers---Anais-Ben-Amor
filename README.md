# Beyond Prediction: Lessons from the Failure of Zillow Offers

*Evaluating Machine Learning, Financial Discipline and the Economics of iBuying*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anaisbenamor/Capstone-Project---Zillow-Offers---Anais-Ben-Amor/blob/main/AI_for_Finance_Zillow_Offers_Capstone_Project.ipynb)

AI for Finance – Capstone Project (Type A, Free Application) - Anaïs Ben Amor

Can machine learning make a capital-constrained iBuyer viable, and is it needed at all? The notebook simulates an
iBuyer in the 100 largest US metros (buy one typical home per metro and month if forecast growth beats a 5% cost
plus 12 months of financing; at most 6 homes per metro; sell after 12 months) and compares machine-learning
forecasts with two benchmarks fixed in advance: historical momentum ("Naive" in the notebook), and historical
momentum with a mortgage-rate filter.

## Repository contents

| File | Content |
|---|---|
| `Ben_Amor_Anais_Capstone_Manuscript.pdf` | Manuscript |
| `Ben_Amor_Anais_Capstone_Presentation.pptx` | Defense presentation |
| `AI_for_Finance_Zillow_Offers_Capstone_Project.ipynb` | Notebook with the saved outputs reported in the manuscript |
| `requirements.txt` | Pinned package versions |
| `zillow_zhvi_metro.csv`, `freddie_mac_mortgage30.csv`, `fhfa_hpi_master.csv` | Input data (frozen October 2026 vintage) |

## How to run

1. The three data files are in this repository (the frozen October 2026 vintage used in the report). The notebook reads
   them from `data/` or next to the notebook; if they are missing (for example when opened in Colab), it downloads them
   from this repository first and from the official sources below only as a fallback.
2. Click the **Open in Colab** button above (or open `AI_for_Finance_Zillow_Offers_Capstone_Project.ipynb` in Google Colab) and choose **Runtime → Run all**. No manual steps: the first
   cell installs `arch` and `chronos-forecasting` if they are missing.
3. Local install: `pip install -r requirements.txt` (Python 3.11 or later; the reported run used Python 3.13), then run the notebook with Jupyter.

Run time: about 35 minutes on a standard Colab CPU runtime (in the reported run, the main walk-forward step took
1,634 seconds and Chronos-Bolt 264 seconds).

## Reproducibility

* **Pinned versions.** `requirements.txt` pins the exact package versions that produced the reported results
  (`==`, not `>=`). The first cell also prints the versions used in each run, so any run can be compared
  with the reported one.
* **Seeds.** Seeds are fixed for every model. With the pinned versions, the scikit-learn, statistical and Chronos
  results reproduce exactly. Other versions can change them: for example, gradient boosting (GBM) results differ
  slightly across scikit-learn versions, which also changes the depth chosen in some years.
* **Neural networks.** The Keras networks (and the ensemble and reinforcement-learning results built on them) can
  differ slightly across hardware, even with the pinned versions.
* **Data.** SHA-256 fingerprints of the input files are saved to `results/data_fingerprints.csv`. The sample end is
  fixed at October 2026, but historical revisions by the data providers can still change results: keep the
  original files and compare fingerprints.

Outputs: every table in `results/`, every figure in `figures/`, the headline numbers quoted in the report in
`results/key_numbers.json`.

## Notebook ↔ manuscript

"Naive" in the notebook is the *historical momentum* benchmark in the manuscript; "metros" are its "cities".

| Manuscript | Notebook output |
|---|---|
| Table 1 (inputs) | Section 4 |
| Table 2 (forecast accuracy) | `table3_accuracy.csv` |
| Table 3 (capital-limited iBuyer) | `table4_backtest.csv` |
| Table 4 (event study) | `table8_event_study.csv` |
| Tables A1, A2, A3 | `table10_robustness.csv` + `table10b_rate_gap.csv`, `table5_significance.csv`, `table9_sensitivity.csv` |
| Figures 1, 2, 3 | `fig1_forecasts.png`, `fig2_pnl.png`, `fig4_importance.png` |

The data files in the repository are the official files renamed: `zillow_zhvi_metro.csv` (Zillow
`Metro_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv`), `freddie_mac_mortgage30.csv` (`PMMS_history.csv`) and
`fhfa_hpi_master.csv` (`hpi_master.csv`).

## Notebook structure

| Section | Content | Output |
|---|---|---|
| 1 | Packages and parameters (one place for every modelling choice); package versions printed | |
| 2 | Data loading, gap filling from past values, fingerprints, second universe, FHFA metro matching | `data_fingerprints.csv` |
| 3 | Unit root, persistence, common cycle (PCA), Zillow vs FHFA | `table1` |
| 4 | Features and target with publication lag; yearly-refitted k-means market type | |
| 5 | Purged walk-forward: OLS, ridge, random forest, GBM, Keras MLP, LSTM, CNN, ensemble, risk models; a CNN variant with flattening instead of global average pooling (kept outside the ensemble) | `oos_forecasts.csv`, `table2` |
| 5.1 | Chronos-Bolt (generative AI, zero-shot) | |
| 6 | RMSE, skill, Diebold-Mariano (HAC), SPA test, pretraining (look-ahead) check for Chronos | `table3`, `fig1` |
| 6.1 | Risk models (AUC, VaR backtest) and a leakage demonstration | `table3c` |
| 7 | Capital-constrained backtest: profit, drawdown, Sharpe, turnover; bootstrap of profit and drawdown gains, SPA vs both benchmarks; timing vs selection | `table4`–`table6`, `fig2` |
| 8 | Tabular contextual-bandit agent (reinforcement learning; Q-learning update without a continuation value) | `table7`, `table7b` |
| 9 | Event study 2021–2023 | `table8`, `fig3` |
| 10 | Robustness: costs, rate-filter threshold, capital limit, sub-periods; FHFA target, next 100 metros, six-month hold; stationary rate input (rate minus its 5-year average) | `table9`, `table9b`, `table10`, `table10b` |
| 11 | Permutation importance and ridge coefficients | `table11`, `fig4` |
| 12 | Today's decision | `table12` |
| 13 | Key numbers for the report | `key_numbers.json` |

## Data sources

| Data | Official link |
|---|---|
| Zillow Home Value Index, metro, mid-tier, smoothed, seasonally adjusted | https://www.zillow.com/research/data/ |
| Freddie Mac 30-year fixed mortgage rate | https://www.freddiemac.com/pmms/docs/PMMS_history.csv |
| FHFA House Price Index | https://www.fhfa.gov/hpi/download/monthly/hpi_master.csv |

Sample frozen at October 2026 (`DATA_END` in section 1). Chronos-Bolt weights are downloaded from Hugging Face
(`amazon/chronos-bolt-small`); if that fails, section 5.1 is skipped and the rest still runs.

## Known limitations of the sample

The universe is the 100 largest metros by today's Zillow size rank with complete data through October 2026. This
selection uses information not available at the start of the test period (survivorship and look-ahead in the
choice of metros). The re-run on the next 100 metros (section 10) tests sensitivity to the sample but does not
remove this bias.
