# Beyond Prediction: Lessons from the Failure of Zillow Offers

*Evaluating Machine Learning, Financial Discipline and the Economics of iBuying*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anaisbenamor/Capstone-Project---Zillow-Offers---Anais-Ben-Amor/blob/main/AI_for_Finance_Zillow_Offers_Capstone_Project.ipynb)

AI for Finance – Capstone Project (Type A, Free Application) - Anaïs Ben Amor

Can machine learning make a capital-constrained iBuyer viable, and is it needed at all? The notebook simulates an
iBuyer in the 100 largest US metros (buy one typical home per metro and month if forecast growth beats a 5% cost
plus 12 months of financing; at most 6 homes per metro; sell after 12 months) and compares machine-learning
forecasts with two benchmarks fixed in advance: naive momentum, and naive momentum with a mortgage-rate filter.

## How to run

1. Put the three data files in `data/` (or next to the notebook). If they are missing, the notebook downloads them
   from the official sources below.
2. Click the **Open in Colab** button above (or open `AI_for_Finance_Zillow_Offers_Capstone_Project.ipynb` in Google Colab) and choose **Runtime → Run all**. No manual steps: the first
   cell installs `arch` and `chronos-forecasting` if they are missing.
3. Local install: `pip install -r requirements.txt` (Python 3.10 or later), then run the notebook with Jupyter.

Run time: about 25 minutes on a CPU.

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
