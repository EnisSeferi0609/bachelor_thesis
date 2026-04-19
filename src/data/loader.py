"""
Data loading module.

Loads raw data from CSV/API sources and returns clean DataFrames.
"""

import pandas as pd
import yaml

from src.utils.helpers import PROJECT_ROOT


def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load project configuration from YAML file."""
    with open(PROJECT_ROOT / config_path) as f:
        return yaml.safe_load(f)


def load_dax(config: dict) -> pd.DataFrame:
    """
    Load daily DAX price data via yfinance API

    Returns DataFrame with columns: date, close, high, low, open, volume
    """
    import yfinance as yf

    raw = yf.download("^GDAXI", start="1998-01-01", auto_adjust=True, progress=False)

    # yfinance returns MultiIndex columns for single ticker
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [col[0].lower() for col in raw.columns]
    else:
        raw.columns = [col.lower() for col in raw.columns]

    raw = raw.reset_index()
    raw.columns = [str(c).lower() for c in raw.columns]
    raw = raw.rename(columns={"price": "close"})
    raw["date"] = pd.to_datetime(raw["date"]).dt.tz_localize(None)

    return (
        raw[["date", "close", "high", "low", "open", "volume"]]
        .sort_values("date")
        .reset_index(drop=True)
    )


def load_interest_rates(config: dict) -> pd.DataFrame:
    """
    Load OECD interest rate data (short-term and long-term).

    Returns DataFrame with columns: date, short_rate, long_rate
    """
    raw_path = PROJECT_ROOT / config["paths"]["raw_data"]
    csv_file = raw_path / config["data"]["interest_rates"]["filename"]

    raw = pd.read_csv(csv_file, usecols=["MEASURE", "TIME_PERIOD", "OBS_VALUE"])
    raw["date"] = pd.to_datetime(raw["TIME_PERIOD"])

    # Pivot short-term (IR3TIB) and long-term (IRLT) into columns
    rates = (
        raw.pivot_table(index="date", columns="MEASURE", values="OBS_VALUE")
        .rename(columns={"IR3TIB": "short_rate", "IRLT": "long_rate"})
        .sort_index()
        .reset_index()
    )

    return rates


def load_business_confidence(config: dict) -> pd.DataFrame:
    """
    Load OECD composite business confidence indicator.

    Returns DataFrame with columns: date, business_confidence
    """
    raw_path = PROJECT_ROOT / config["paths"]["raw_data"]
    csv_file = raw_path / config["data"]["business_confidence"]["filename"]

    bci = (
        pd.read_csv(csv_file, usecols=["TIME_PERIOD", "OBS_VALUE"])
        .rename(columns={"TIME_PERIOD": "date", "OBS_VALUE": "business_confidence"})
        .assign(date=lambda d: pd.to_datetime(d["date"]))
        .sort_values("date")
        .reset_index(drop=True)
    )

    return bci


def load_cpi(config: dict) -> pd.DataFrame:
    """
    Load OECD CPI inflation data (year-over-year growth rate).

    Returns DataFrame with columns: date, cpi_inflation
    """
    raw_path = PROJECT_ROOT / config["paths"]["raw_data"]
    csv_file = raw_path / config["data"]["cpi"]["filename"]

    cpi = (
        pd.read_csv(csv_file, usecols=["TIME_PERIOD", "OBS_VALUE"])
        .rename(columns={"TIME_PERIOD": "date", "OBS_VALUE": "cpi_inflation"})
        .assign(date=lambda d: pd.to_datetime(d["date"]))
        .sort_values("date")
        .reset_index(drop=True)
    )

    return cpi


def load_bund_yield(config: dict) -> pd.DataFrame:
    """
    Load daily 10-year German Bund yield data from Bundesbank.

    Returns DataFrame with columns: date, yield_pct
    """
    raw_path = PROJECT_ROOT / config["paths"]["raw_data"]
    csv_file = raw_path / config["data"]["bund_yield"]["filename"]

    bund = pd.read_csv(
        csv_file,
        sep=";",
        skiprows=9,
        names=["date", "yield_pct", "flag"],
        na_values=["."],
    )

    # Filter out footnote rows at bottom (keep only valid date rows)
    bund = bund[bund["date"].str.match(r"^\d{4}-\d{2}-\d{2}$", na=False)].copy()
    bund["date"] = pd.to_datetime(bund["date"])

    # Convert German decimal format (comma to dot) and to float
    bund["yield_pct"] = bund["yield_pct"].str.replace(",", ".").astype(float)
    bund = bund.drop(columns=["flag"]).dropna().sort_values("date").reset_index(drop=True)

    return bund


def load_credit_spread(config: dict) -> pd.DataFrame:
    """
    Load daily Euro High Yield credit spread data from FRED.

    Returns DataFrame with columns: date, spread
    """
    raw_path = PROJECT_ROOT / config["paths"]["raw_data"]
    csv_file = raw_path / config["data"]["credit_spread"]["filename"]

    spread = (
        pd.read_csv(csv_file, na_values=["."])
        .rename(columns={"observation_date": "date", "BAMLHE00EHYIOAS": "spread"})
        .assign(date=lambda d: pd.to_datetime(d["date"]))
        .dropna()
        .sort_values("date")
        .reset_index(drop=True)
    )

    return spread


def load_eurostoxx50(config: dict) -> pd.DataFrame:
    """
    Load monthly Euro STOXX 50 index data from ECB.

    Returns DataFrame with columns: date, sx5e_close
    where date is normalized to the first of each month.
    """
    raw_path = PROJECT_ROOT / config["paths"]["raw_data"]
    csv_file = raw_path / config["data"]["eurostoxx50"]["filename"]

    sx5e = (
        pd.read_csv(csv_file, usecols=["DATE", "EURO STOXX 50 Equity Index - Historical close, average of observations through period (FM.M.U2.EUR.DS.EI.DJES50I.HSTA)"])
        .rename(columns={"DATE": "date", "EURO STOXX 50 Equity Index - Historical close, average of observations through period (FM.M.U2.EUR.DS.EI.DJES50I.HSTA)": "sx5e_close"})
        .assign(
            date=lambda d: pd.to_datetime(d["date"]).dt.to_period("M").dt.to_timestamp(),
            sx5e_close=lambda d: pd.to_numeric(d["sx5e_close"], errors="coerce"),
        )
        .dropna()
        .sort_values("date")
        .reset_index(drop=True)
    )

    return sx5e


def load_vstoxx(config: dict) -> pd.DataFrame:
    """
    Load daily VSTOXX data.

    Returns DataFrame with columns: date, vstoxx
    """
    raw_path = PROJECT_ROOT / config["paths"]["raw_data"]
    csv_file = raw_path / config["data"]["vstoxx"]["filename"]

    vstoxx = (
        pd.read_csv(csv_file, sep=";", parse_dates=["Date"], dayfirst=True)
        .rename(columns={"Date": "date", "Indexvalue": "vstoxx"})
        .drop(columns=["Symbol"])
        .sort_values("date")
        .reset_index(drop=True)
    )

    return vstoxx


def load_usd_eur(config: dict) -> pd.DataFrame:
    """
    Load daily USD/EUR exchange rate data from ECB XML file.

    Returns DataFrame with columns: date, usd_per_eur
    """
    import xml.etree.ElementTree as ET

    raw_path = PROJECT_ROOT / config["paths"]["raw_data"]
    xml_file = raw_path / config["data"]["usd_eur"]["filename"]

    # Parse XML and extract observations
    tree = ET.parse(xml_file)
    root = tree.getroot()
    
    # Define namespace
    ns = {"exr": "http://www.ecb.europa.eu/vocabulary/stats/exr/1"}
    
    dates = []
    values = []
    
    # Extract all observations from the Series element
    for obs in root.findall(".//exr:Obs", ns):
        date_str = obs.get("TIME_PERIOD")
        value_str = obs.get("OBS_VALUE")
        
        if date_str and value_str:
            dates.append(pd.to_datetime(date_str))
            values.append(float(value_str))
    
    fx = pd.DataFrame({
        "date": dates,
        "usd_per_eur": values,
    }).sort_values("date").reset_index(drop=True)
    
    return fx


def load_gdp(config: dict) -> pd.DataFrame:
    """
    Load OECD quarterly real GDP growth (year-over-year, seasonally adjusted) for Germany.
    """
    raw_path = PROJECT_ROOT / config["paths"]["raw_data"]
    csv_file = raw_path / config["data"]["gdp"]["filename"]

    gdp = (
        pd.read_csv(csv_file, usecols=["TIME_PERIOD", "OBS_VALUE"])
        .rename(columns={"TIME_PERIOD": "quarter", "OBS_VALUE": "gdp_yoy_growth"})
        .dropna(subset=["gdp_yoy_growth"])
    )

    gdp["date"] = pd.PeriodIndex(gdp["quarter"], freq="Q").to_timestamp()
    gdp = gdp.drop(columns=["quarter"]).sort_values("date").reset_index(drop=True)

    return gdp



def load_gcee_recessions(config: dict) -> pd.DataFrame:
    """
    Load GCEE recession indicator from exact monthly peak-trough dates.

    Source: data/raw/gcee_recession_dates.csv, derived from the 'Business Cycles'
    sheet of BusinessCycleData.xlsx (Sachverstaendigenrat). Each row gives the
    exact monthly peak and trough; all months strictly after the peak through the
    trough inclusive are coded as downturn=1, all other months as downturn=0.

    The sample end date in config defines the last month included. Months after
    the last officially dated trough are coded as downturn=0 only up to that
    end date; no extension beyond unambiguously dated months is performed.
    """
    raw_path = PROJECT_ROOT / config["paths"]["raw_data"]
    dates_file = raw_path / "gcee_recession_dates.csv"

    recession_dates = pd.read_csv(dates_file, parse_dates=["peak", "trough"])

    end = pd.to_datetime(config["data"]["end_date"])
    start = pd.to_datetime(config["data"]["start_date"])

    # Build monthly date range for full sample
    all_months = pd.date_range(start=start, end=end, freq="MS")

    downturn = pd.Series(0, index=all_months, name="downturn")

    for _, row in recession_dates.iterrows():
        peak   = row["peak"].replace(day=1)
        trough = row["trough"].replace(day=1)
        # Peak month is the last expansion month (downturn=0); recession runs
        # from the month after the peak through the trough month inclusive.
        recession_start = peak + pd.DateOffset(months=1)
        mask = (all_months >= recession_start) & (all_months <= trough)
        downturn[mask] = 1

    result = pd.DataFrame({"date": all_months, "downturn": downturn.values})
    return result
