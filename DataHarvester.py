"""
DataHarvester.py
Build CSV files for a Corn options & futures project.

Outputs:
1. corn_futures_30d.csv
   - 30 trading days of corn futures starting from 2025-09-01
   - includes a risk-free rate (13-week T-bill)

2. corn_options_template.csv
   - Template for 2 trade dates
   - 5 calls + 5 puts per date (10 per date)
   - Columns: type, strike, premium, spot_price, trade_date,
              expiry_date, time_to_maturity_years

3. corn_contract_specs.csv
   - Basic CME corn futures contract specifications
"""

import datetime as dt
from pathlib import Path
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    raise ImportError("Please install yfinance: pip install yfinance pandas")


# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------

FUTURES_TICKER = "ZC=F"          # Corn futures (continuous)
FUTURES_START_DATE = "2025-09-01"
NUM_TRADING_DAYS = 30

RISK_FREE_TICKER = "^IRX"        # 13-week T-bill as a proxy

# Options template config: easy to edit
OPTIONS_CONFIG = [
    {
        "trade_date": "2025-09-15",
        "expiry_date": "2025-12-15",
        "call_strikes": [4.40, 4.60, 4.80, 5.00, 5.20],
        "put_strikes":  [4.40, 4.60, 4.80, 5.00, 5.20],
    },
    {
        "trade_date": "2025-09-22",
        "expiry_date": "2026-03-15",
        "call_strikes": [4.40, 4.60, 4.80, 5.00, 5.20],
        "put_strikes":  [4.40, 4.60, 4.80, 5.00, 5.20],
    },
]

OUTPUT_DIR = Path("output_corn_project")


# ------------------------------------------------------------
# FUNCTIONS
# ------------------------------------------------------------

def download_futures_and_risk_free():
    """Download futures and risk-free rate, save to CSV."""
    OUTPUT_DIR.mkdir(exist_ok=True)

    start = pd.to_datetime(FUTURES_START_DATE)
    end = start + pd.Timedelta(days=90)

    print(f"Downloading futures {FUTURES_TICKER}...")

    fut = yf.download(
        FUTURES_TICKER,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
    )

    if fut.empty:
        raise ValueError("No futures data received. Check ticker or internet.")

    # Use "Close" instead of "Adj Close"
    fut = fut[["Close"]].rename(columns={"Close": "futures_price"})
    fut = fut.head(NUM_TRADING_DAYS)
    fut.reset_index(inplace=True)

    print("Downloading risk-free rate (^IRX)...")
    rf = yf.download(
        RISK_FREE_TICKER,
        start=start,
        end=start + pd.Timedelta(days=5),
        auto_adjust=False,
        progress=False,
    )

    if rf.empty:
        rf_rate = float("nan")
    else:
        # IRX Close is in percent
        rf_rate = rf["Close"].iloc[-1] / 100.0

    fut["risk_free_rate_annual"] = rf_rate

    out = OUTPUT_DIR / "corn_futures_30d.csv"
    fut.to_csv(out, index=False)
    print(f"Saved futures data → {out}")

    return fut


def build_options_template(futures_df):
    """Create template with 5 calls + 5 puts per trade date."""
    rows = []

    # Ensure Date column is a proper datetime
    futures_df["Date"] = pd.to_datetime(futures_df["Date"])

    # Build a clean map: {date(): futures_price}
    futures_map = {
        d.date(): price
        for d, price in zip(futures_df["Date"], futures_df["futures_price"])
    }

    for cfg in OPTIONS_CONFIG:
        trade_date = pd.to_datetime(cfg["trade_date"]).date()
        expiry_date = pd.to_datetime(cfg["expiry_date"]).date()

        # Time to maturity (years)
        ttm = (expiry_date - trade_date).days / 365.0

        # Spot = futures price on trade_date if available
        spot = futures_map.get(trade_date, "")

        # Calls
        for strike in cfg["call_strikes"]:
            rows.append({
                "trade_date": cfg["trade_date"],
                "expiry_date": cfg["expiry_date"],
                "type": "Call",
                "strike": strike,
                "premium": "",
                "spot_price": spot,
                "time_to_maturity_years": ttm
            })

        # Puts
        for strike in cfg["put_strikes"]:
            rows.append({
                "trade_date": cfg["trade_date"],
                "expiry_date": cfg["expiry_date"],
                "type": "Put",
                "strike": strike,
                "premium": "",
                "spot_price": spot,
                "time_to_maturity_years": ttm
            })

    df = pd.DataFrame(rows)
    out = OUTPUT_DIR / "corn_options_template.csv"
    df.to_csv(out, index=False)
    print(f"Saved options template → {out}")



def build_contract_specs():
    """Write CME corn futures contract specs."""
    specs = [
        {"field": "Underlying", "value": "Corn (CBOT)"},
        {"field": "Ticker", "value": "ZC (Yahoo: ZC=F)"},
        {"field": "Contract size", "value": "5,000 bushels"},
        {"field": "Minimum tick", "value": "0.0025 USD/bu ($12.50 per contract)"},
        {"field": "Months", "value": "Mar, May, Jul, Sep, Dec"},
        {"field": "Settlement", "value": "Physical delivery"},
        {"field": "Option style", "value": "American (on futures)"},
        {"field": "Exchange", "value": "CME Group (CBOT)"},
    ]

    df = pd.DataFrame(specs)
    out = OUTPUT_DIR / "corn_contract_specs.csv"
    df.to_csv(out, index=False)
    print(f"Saved contract specs → {out}")


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

if __name__ == "__main__":
    futures_df = download_futures_and_risk_free()
    build_options_template(futures_df)
    build_contract_specs()
    print("\nAll CSV files created successfully!")
