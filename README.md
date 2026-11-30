# VReturns analysis

Code and data for the analysis of trend durations and VReturns in four stock
indices (DJIA, DAX, IPC and Nikkei 225), daily closing prices from 1992 to 2023.

Inside each uninterrupted trend of duration k that starts at day m, the VReturn
of day i is `VR_i = (log p[m+i] - log p[m]) / i`, for `i = 1, ..., k`.

## Contents

| File | What it does | Output folder |
|---|---|---|
| `trend_duration_distribution_plots.py` | Trend-duration histograms and CCDFs, geometric fits, chi-squared tests | `trend_duration_distribution_plots/` |
| `vreturns_analysis.py` | VReturn distribution, descriptive statistics of the return observables, kurtosis and standard deviation by duration, stationarity and autocorrelation, anomaly detection, tail-quantile ratio under within-trend permutations | `vreturns_analysis_plots/` |
| `vreturns_fits.py` | Separate fits of the body (Generalised Gamma, Gamma, Log-Normal) and of the Pareto tail, with bootstrap p-values and standard errors | `vreturns_fits_results/` |
| `financial_data/` | Cached daily prices (`*_close.pkl`, `*_full.pkl`) | |

## Figures and tables of the paper

| Paper | Script | File |
|---|---|---|
| Fig. 1, Fig. 2, Table 2 | `trend_duration_distribution_plots.py` | `plot_all_indices_trend_duration_distribution.png`, `plot_all_indices_trend_duration_ccdf.png`, `geometric_fit_results.csv` |
| Fig. 3 | `vreturns_analysis.py` | `PDF_Full_VReturns_Combined_Linear_Sinh.png` |
| Table 3, Figs. 4 and 5 | `vreturns_analysis.py` | `table_returns_observables_metrics.csv`, `Excess_Kurtosis_by_Duration.png`, `Standard_Deviation_by_Duration.png` |
| Tables 5 and 6, Figs. 6 and 7 | `vreturns_fits.py` | `body_fits_B1000.csv`, `tail_fits_B5000.csv`, `table_goodness_of_fit.tex`, `table_parameters.tex`, `ccdf_body_gg.png`, `ccdf_tail_pareto_cutoff.png` |
| Fig. 8 | `vreturns_analysis.py` | `quantile_asymmetry_sweep.png` |
| Figs. 9 and 10 | `vreturns_analysis.py` | `vreturns_chronological.png`, `daily_delta_iforest_VRETURNS.png` |
| Table A1, Fig. A1 | `vreturns_analysis.py` | `UnitRoot_Tests_ADF_PP.csv`, `ACF_VReturns.png` |

## Usage

```bash
pip install -r requirements.txt
python trend_duration_distribution_plots.py
python vreturns_analysis.py
python vreturns_fits.py              # B = 1000 (body) and 5000 (tail) bootstrap replicas
```

Run the scripts from this folder. All random seeds are fixed, so the results are reproduced exactly. The prices are
read from `financial_data/`; they are downloaded with `yfinance` only if a file
is missing. The anomaly detection uses the Extended Isolation Forest of `isotree`. On Windows,
`isotree` has no prebuilt package and is compiled on installation, which needs the
Microsoft C++ Build Tools. Without `isotree` the script falls back to the standard
Isolation Forest of scikit-learn, which gives slightly different scores.
