# Can Financial Market Volatility Serve as an Early Warning Indicator for Economic Downturns?

Bachelor thesis — Enis Seferi, University of Regensburg

---

## What This Is

Binary recession forecasting for Germany using monthly data (February 1999 – September 2022). The central question: do financial market volatility measures improve recession probability forecasts beyond traditional macro-financial predictors?

## Data

| File | Source | Features | URL |
|------|--------|----------|-----|
| yfinance API (`^GDAXI`) | Yahoo Finance | `equity_returns`, `rv_dax` | https://de.finance.yahoo.com/quote/%5EGDAXI/ |
| `ecb_eurostoxx50.csv` | ECB | `sx5e_returns` | https://data.ecb.europa.eu/data/datasets/FM/FM.M.U2.EUR.DS.EI.DJES50I.HSTA |
| `oecd_interest_rates.csv` | OECD.Stat | `term_spread`, `long_rate` | https://data-explorer.oecd.org/vis?tm=interest%20rate&pg=0&snb=58&df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_STES%40DF_FINMARK&df[ag]=OECD.SDD.STES&df[vs]=4.0&dq=DEU.M.IRLT%2BIR3TIB.PA.....&pd=1990-01%2C2025-12&to[TIME_PERIOD]=false&vw=ov |
| `oecd_business_confidence.csv` | OECD.Stat | `business_confidence` | https://data-explorer.oecd.org/vis?tm=economic%20indicator&pg=0&snb=318&vw=tl&df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_KEI%40DF_KEI&df[ag]=OECD.SDD.STES&df[vs]=4.0&dq=DEU.M.BCICP....&pd=1990-01%2C2025-12&to[TIME_PERIOD]=false |
| `oecd_consumer_price.csv` | OECD.Stat | `cpi_inflation` | https://data-explorer.oecd.org/vis?tm=CPI&pg=0&fs[0]=Reference%20area%2C0%7CGermany%23DEU%23&fc=Reference%20area&snb=18&vw=tl&df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_PRICES%40DF_PRICES_ALL&df[ag]=OECD.SDD.TPS&df[vs]=1.0&dq=DEU.M.N.CPI.._T.N.GY&pd=1990-01%2C2025-12&to[TIME_PERIOD]=false |
| `STOXX_VSTOXX.txt` | STOXX (Eurex) | `vstoxx` | https://www.stoxx.com/index-details?symbol=V2TX |
| `FRED_euro_high_yield_credit_spread.csv` | FRED (ICE BofA) | `credit_spread` | https://fred.stlouisfed.org/series/BAMLHE00EHYIOAS |
| `ecb_usd_exchange_rate.xml` | ECB Statistical Data Warehouse | `fx_returns`, `rv_usd_eur` | https://www.ecb.europa.eu/stats/eurofxref/eurofxref-daily.xml |
| `gcee_recession_dates.csv` | GCEE (Sachverständigenrat) | `downturn` (target variable) | https://www.sachverstaendigenrat-wirtschaft.de/en/topics/business-cycles-and-growth/konjunkturzyklus-datierung.html |
| `oecd_real_gdp_growth_yoy.csv` | OECD.Stat | visualization only | https://data-explorer.oecd.org/vis?tm=GDP&pg=0&snb=265&vw=tl&df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_NAMAIN1%40DF_QNA_EXPENDITURE_GROWTH_OECD&df[ag]=OECD.SDD.NAD&df[vs]=1.1&dq=Q..DEU...B1GQ......GY.&pd=2000-Q1%2C2025-Q4&to[TIME_PERIOD]=false |

## Design

**Benchmark-challenger:** every model is trained twice, once on Panel A (8 macro-financial predictors) and once on Panel A+B (Panel A + 3 volatility measures). Comparing the two isolates the incremental predictive value of volatility.

**Forecast horizons:** h ∈ {1, 3} months — target Y_t(h) = 1 if any month in [t+1, t+h] is a recession month.

## Models

| Model | Description |
|---|---|
| Logit | ℓ₂-penalized logistic regression |
| Elastic Net | Logistic regression with ℓ₁+ℓ₂ penalty (subsumes Lasso and Ridge) |
| Random Forest | Bagged ensemble of decision trees |
| Gradient Boosting | Sequentially boosted decision trees |

All models use an expanding-window scheme (initial window 60 months, refit every 12 months) with inner TimeSeriesSplit hyperparameter tuning scored by Brier score. No class weighting is applied; class imbalance is handled via Youden's J threshold selection on the training set.

## Evaluation

- **Brier score** and **AUC-ROC** as primary metrics
- **Diebold-Mariano test** (one-sided, NW-HAC standard errors, Harvey-Leybourne-Newbold small-sample correction) to test whether the challenger significantly outperforms the benchmark

## Reproducing Results

Run scripts in order from the project root:

```bash
python scripts/01_prepare_data.py        # build dataset.parquet
python scripts/02_train_models.py        # expanding-window training + OOS predictions
python scripts/03_extract_coefficients.py  # extract Logit + EN coefficients per window
python scripts/04_evaluate.py            # compute AUC, Brier, DM tests
python scripts/05_generate_plots.py      # all thesis figures
python scripts/06_decompose_results.py   # decomposition tables
```

Outputs are written to `outputs/figures/`, `outputs/tables/`, and `outputs/models/results/`.
