"""
Feature engineering module.

Constructs the target variable (downturn dummy) and computes derived features
such as realized volatility from raw price data.
"""

import numpy as np
import pandas as pd



# Target variable


def create_target(downturn: pd.Series, horizon: int) -> pd.Series:
    """
    Create forward-looking binary target: Y_t(h) = 1 if any downturn in [t+1, t+h].
    """
    return (
        pd.concat([downturn.shift(-i) for i in range(1, horizon + 1)], axis=1)
        .max(axis=1, skipna=False)
        .astype("Int64")
    )


# Feature engineering: Euro STOXX 50 returns

def compute_sx5e_returns(monthly: pd.DataFrame) -> pd.DataFrame:
    """
    Compute monthly log returns from monthly Euro STOXX 50 average price data.

    The ECB series provides monthly averages of daily closing prices, so returns
    are computed as log differences of consecutive monthly averages.
    """
    df = monthly.set_index("date")[["sx5e_close"]].copy().sort_index()
    df["sx5e_returns"] = np.log(df["sx5e_close"] / df["sx5e_close"].shift(1)) * 100
    return df[["sx5e_returns"]].dropna().reset_index()


# Feature engineering: interest rates

def compute_term_spread(rates: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the term spread (long-term minus short-term interest rate).
    """
    return pd.DataFrame({
        "date": rates["date"],
        "term_spread": rates["long_rate"] - rates["short_rate"],
    })


# Feature engineering: daily to monthly aggregation

def compute_monthly_returns(daily: pd.DataFrame, price_col: str = "close", name: str = "monthly_return") -> pd.DataFrame:
    """
    Compute monthly log returns from daily price data.
    """
    df = daily.set_index("date")[[price_col]].copy()

    # Last closing price per month
    monthly_close = df[price_col].resample("ME").last()

    # Log return (in percent)
    monthly_return = np.log(monthly_close / monthly_close.shift(1)) * 100

    result = pd.DataFrame({
        "date": monthly_return.index + pd.offsets.MonthBegin(-1),  # normalize to 1st of month
        name: monthly_return.values,
    })

    return result.dropna().reset_index(drop=True)


def compute_realized_volatility(daily: pd.DataFrame, price_col: str = "close", name: str = "realized_vol") -> pd.DataFrame:
    """
    Compute monthly realized volatility from daily price data.

    Method: annualized standard deviation of daily log returns within each month.
    """
    df = daily.set_index("date")[[price_col]].copy()

    # Daily log returns
    df["log_return"] = np.log(df[price_col] / df[price_col].shift(1))

    # Monthly realized vol: std of daily log returns * sqrt(252) for annualization
    monthly_vol = df["log_return"].resample("ME").std() * np.sqrt(252)

    result = pd.DataFrame({
        "date": monthly_vol.index + pd.offsets.MonthBegin(-1),
        name: monthly_vol.values,
    })

    return result.dropna().reset_index(drop=True)


# Feature engineering: Bund yield realized volatility

def compute_rv_bund(daily: pd.DataFrame) -> pd.DataFrame:
    """
    Compute monthly realized volatility from daily 10Y Bund yield data.

    Method: annualized standard deviation of daily yield changes (in basis points).
    Uses first differences (not log returns) because yields can be zero or negative.
    """
    df = daily.set_index("date")[["yield_pct"]].copy()

    # Daily yield change in basis points
    df["yield_change_bp"] = df["yield_pct"].diff() * 100

    # Monthly realized vol: std of daily yield changes * sqrt(252) for annualization
    monthly_vol = df["yield_change_bp"].resample("ME").std() * np.sqrt(252)

    result = pd.DataFrame({
        "date": monthly_vol.index + pd.offsets.MonthBegin(-1),
        "rv_bund_10y": monthly_vol.values,
    })

    return result.dropna().reset_index(drop=True)


# Feature engineering: Credit spread

def compute_monthly_credit_spread(daily: pd.DataFrame) -> pd.DataFrame:
    """
    Compute monthly credit spread from daily FRED OAS data.

    Aggregation: arithmetic mean of all trading days within each month.
    """
    df = daily.set_index("date")[["spread"]].copy()

    monthly_avg = df["spread"].resample("ME").mean()

    result = pd.DataFrame({
        "date": monthly_avg.index + pd.offsets.MonthBegin(-1),
        "credit_spread": monthly_avg.values,
    })

    return result.dropna().reset_index(drop=True)


# Feature engineering: VSTOXX

def compute_monthly_vstoxx(daily: pd.DataFrame) -> pd.DataFrame:
    """
    Compute monthly VSTOXX features from daily implied volatility data.
    """
    df = daily.set_index("date")[["vstoxx"]].copy()

    # Monthly average
    monthly_avg = df["vstoxx"].resample("ME").mean()

    result = pd.DataFrame({
        "date": monthly_avg.index + pd.offsets.MonthBegin(-1),
        "vstoxx": monthly_avg.values,
    })

    return result.dropna().reset_index(drop=True)


# Feature engineering: FX realized volatility

def compute_rv_usd_eur(daily: pd.DataFrame) -> pd.DataFrame:
    """
    Compute monthly realized volatility from daily USD/EUR exchange rate data.

    Method: annualized standard deviation of daily log returns within each month.
    """
    df = daily.set_index("date")[["usd_per_eur"]].copy()

    # Daily log returns
    df["log_return"] = np.log(df["usd_per_eur"] / df["usd_per_eur"].shift(1))

    # Monthly realized vol: std of daily log returns * sqrt(252) for annualization
    monthly_vol = df["log_return"].resample("ME").std() * np.sqrt(252)

    result = pd.DataFrame({
        "date": monthly_vol.index + pd.offsets.MonthBegin(-1),
        "rv_usd_eur": monthly_vol.values,
    })

    return result.dropna().reset_index(drop=True)