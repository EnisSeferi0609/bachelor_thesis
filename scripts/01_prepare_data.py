"""
Step 1: Data preparation pipeline.

Loads raw data, engineers features, constructs target variables,
and saves processed dataset to data/processed/.
"""

import pandas as pd

from src.data.loader import load_config, load_dax, load_eurostoxx50, load_interest_rates, load_business_confidence, load_cpi, load_vstoxx, load_credit_spread, load_usd_eur, load_gcee_recessions
from src.data.features import (
    create_target,
    compute_monthly_returns,
    compute_realized_volatility,
    compute_sx5e_returns,
    compute_term_spread,
    compute_monthly_vstoxx,
    # compute_rv_bund,  # dropped
    compute_monthly_credit_spread,
    compute_rv_usd_eur,
)
from src.utils.helpers import PROJECT_ROOT


def main():
    config = load_config()

    # 1. Load GCEE recession dates (date spine + downturn indicator)
    gcee = load_gcee_recessions(config)
    print(f"Loaded GCEE: {len(gcee)} months, {gcee['date'].min().date()} to {gcee['date'].max().date()}")
    print(f"Downturn months: {gcee['downturn'].sum()}")

    # 2. Create forward-looking targets for each horizon
    for h in config["data"]["horizons"]:
        gcee[f"y_{h}m"] = create_target(gcee["downturn"], horizon=h)
        valid = gcee[f"y_{h}m"].dropna()
        print(f"  y_{h}m: {int(valid.sum())} positives / {len(valid)} total ({valid.mean():.1%})")

    # 3. Load DAX and compute features
    dax = load_dax(config)
    print(f"\nLoaded DAX: {len(dax)} trading days, {dax['date'].min().date()} to {dax['date'].max().date()}")

    equity_returns = compute_monthly_returns(dax, name="equity_returns")
    rv_dax = compute_realized_volatility(dax, name="rv_dax")
    print(f"  equity_returns: {len(equity_returns)} months")
    print(f"  rv_dax: {len(rv_dax)} months")

    # 4. Load Euro STOXX 50 and compute monthly returns
    sx5e_monthly = load_eurostoxx50(config)
    print(f"\nLoaded Euro STOXX 50: {len(sx5e_monthly)} months, {sx5e_monthly['date'].min().date()} to {sx5e_monthly['date'].max().date()}")

    sx5e_returns = compute_sx5e_returns(sx5e_monthly)
    print(f"  sx5e_returns: {len(sx5e_returns)} months")

    # 5. Load interest rates and compute term spread
    rates = load_interest_rates(config)
    print(f"\nLoaded interest rates: {len(rates)} months, {rates['date'].min().date()} to {rates['date'].max().date()}")

    term_spread = compute_term_spread(rates)
    print(f"  term_spread: {len(term_spread)} months")

    # 5. Load business confidence
    bci = load_business_confidence(config)
    print(f"\nLoaded business confidence: {len(bci)} months, {bci['date'].min().date()} to {bci['date'].max().date()}")

    # 6. Load CPI inflation
    cpi = load_cpi(config)
    print(f"\nLoaded CPI inflation: {len(cpi)} months, {cpi['date'].min().date()} to {cpi['date'].max().date()}")

    # 7. Load VSTOXX and compute monthly average
    vstoxx_daily = load_vstoxx(config)
    print(f"\nLoaded VSTOXX: {len(vstoxx_daily)} trading days, {vstoxx_daily['date'].min().date()} to {vstoxx_daily['date'].max().date()}")

    vstoxx = compute_monthly_vstoxx(vstoxx_daily)
    print(f"  vstoxx: {len(vstoxx)} months")

    # 8. Bund yield realized volatility (rv_bund_10y) — dropped.

    # 9. Load credit spread and compute monthly average
    cs_daily = load_credit_spread(config)
    print(f"\nLoaded credit spread: {len(cs_daily)} trading days, {cs_daily['date'].min().date()} to {cs_daily['date'].max().date()}")

    credit_spread = compute_monthly_credit_spread(cs_daily)
    print(f"  credit_spread: {len(credit_spread)} months")

    # 10. Load USD/EUR exchange rate and compute realized volatility
    fx_daily = load_usd_eur(config)
    print(f"\nLoaded USD/EUR: {len(fx_daily)} trading days, {fx_daily['date'].min().date()} to {fx_daily['date'].max().date()}")

    fx_returns = compute_monthly_returns(fx_daily, price_col="usd_per_eur", name="fx_returns")
    print(f"  fx_returns: {len(fx_returns)} months")

    rv_usd_eur = compute_rv_usd_eur(fx_daily)
    print(f"  rv_usd_eur: {len(rv_usd_eur)} months")

    # 11. Apply publication lags to survey/administrative series
    # BCI: OECD KEI is published ~1 month after the reference month
    # CPI: final figures published by mid of the following month (Destatis)
    bci["date"] = bci["date"] + pd.DateOffset(months=1)
    cpi["date"] = cpi["date"] + pd.DateOffset(months=1)

    # 12. Merge into single dataset
    df = (
        gcee
        .merge(equity_returns, on="date", how="left")
        .merge(sx5e_returns, on="date", how="left")
        .merge(rv_dax, on="date", how="left")
        .merge(rates[["date", "long_rate"]], on="date", how="left")
        .merge(term_spread, on="date", how="left")
        .merge(bci, on="date", how="left")
        .merge(cpi, on="date", how="left")
        .merge(vstoxx, on="date", how="left")
        .merge(credit_spread, on="date", how="left")
        .merge(fx_returns, on="date", how="left")
        .merge(rv_usd_eur, on="date", how="left")
    )

    # 13. Filter to configured date range
    start = pd.to_datetime(config["data"]["start_date"])
    end = pd.to_datetime(config["data"]["end_date"])
    before = len(df)
    df = df[(df["date"] >= start) & (df["date"] <= end)].reset_index(drop=True)
    print(f"\nDate range filter ({config['data']['start_date']} to {config['data']['end_date']}): {before} → {len(df)} rows")

    print(f"Merged dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) > 0:
        print(f"Missing values:\n{missing.to_string()}")
    else:
        print("Missing values: none")

    # 14. Save processed dataset
    out_path = PROJECT_ROOT / config["paths"]["processed_data"] / "dataset.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
