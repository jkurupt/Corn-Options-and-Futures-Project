"""
CornBSMAuger.py (updated)

1. Uses corn_futures_30d.csv and corn_options_template.csv
2. Estimates historical volatility from futures prices.
3. Fetches current spot for CORN (UNDERLYING_TICKER) via yfinance.
4. Computes theoretical Black–Scholes prices using that CORN spot.
5. Fetches real CORN option prices (nearest expiry, closest strike).
6. Compares model vs market prices and saves to CSV.
"""

import pandas as pd
import numpy as np
import math
from datetime import datetime
import yfinance as yf

# ---------------------------------------------------------
# CONFIG
# ---------------------------------------------------------

FUTURES_FILE = "corn_futures_30d.csv"
OPTIONS_FILE = "corn_options_template.csv"

UNDERLYING_TICKER = "CORN"   # proxy underlying with real options
DEFAULT_RF = 0.05            # fallback risk-free rate (5%)

# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def black_scholes_price(option_type, S, K, r, sigma, T):
    option_type = option_type.lower()
    if T <= 0 or sigma <= 0:
        if option_type == "call":
            return max(S - K, 0.0)
        else:
            return max(K - S, 0.0)

    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)

    if option_type == "call":
        return S * norm_cdf(d1) - K * math.exp(-r*T) * norm_cdf(d2)
    else:
        return K * math.exp(-r*T) * norm_cdf(-d2) - S * norm_cdf(-d1)

def estimate_hist_vol(futures_df: pd.DataFrame) -> float:
    prices = futures_df["futures_price"].astype(float)
    rets = np.log(prices / prices.shift(1)).dropna()
    if len(rets) == 0:
        return 0.0
    daily_std = rets.std()
    return daily_std * math.sqrt(252.0)

def parse_date_safe(x):
    if pd.isna(x):
        return None
    if isinstance(x, datetime):
        return x.date()
    try:
        return pd.to_datetime(x).date()
    except Exception:
        return None

# ---------------------------------------------------------
# Load data (vol & rf from futures; strikes/dates from options)
# ---------------------------------------------------------

def load_data():
    futures = pd.read_csv(FUTURES_FILE)
    options = pd.read_csv(OPTIONS_FILE)

    options.columns = options.columns.str.lower().str.strip()

    for col in ["type", "strike", "trade_date", "expiry_date"]:
        if col not in options.columns:
            raise ValueError(f"Options CSV must contain column: {col}")

    options["strike"] = pd.to_numeric(options["strike"], errors="coerce")

    # Risk-free rate from futures if available
    rf_col = "risk_free_rate_annual"
    if rf_col in futures.columns:
        rf_val = float(futures[rf_col].iloc[0])
        r = rf_val if not math.isnan(rf_val) else DEFAULT_RF
    else:
        r = DEFAULT_RF

    sigma = estimate_hist_vol(futures)

    # Time to maturity
    if "time_to_maturity_years" in options.columns:
        options["T"] = pd.to_numeric(options["time_to_maturity_years"], errors="coerce")
    else:
        options["T"] = np.nan

    for idx, row in options.iterrows():
        if pd.isna(row["T"]):
            tdate = parse_date_safe(row["trade_date"])
            edate = parse_date_safe(row["expiry_date"])
            if tdate and edate:
                T = (edate - tdate).days / 365.0
            else:
                T = 0.0
            options.at[idx, "T"] = T

    return r, sigma, options

# ---------------------------------------------------------
# Fetch nearest market option price (and we use same S for BS)
# ---------------------------------------------------------

def get_market_price(ticker, opt_type, target_expiry, target_strike):
    """
    For a single option (type, expiry, strike), fetch from yfinance:
    - nearest expiry
    - closest strike
    and return (market_price, chosen_strike, chosen_expiry, spot_used).
    """
    t = yf.Ticker(ticker)
    # current spot for this ticker
    hist = t.history(period="1d")
    if hist.empty:
        return np.nan, None, None, np.nan
    S = float(hist["Close"].iloc[-1])

    available_dates = t.options
    if not available_dates:
        return np.nan, None, None, S

    if target_expiry is None:
        nearest_exp_str = available_dates[0]
    else:
        target_ts = pd.to_datetime(target_expiry)
        nearest_exp_str = min(
            available_dates, key=lambda d: abs(pd.to_datetime(d) - target_ts)
        )

    try:
        chain = t.option_chain(nearest_exp_str)
    except Exception:
        return np.nan, None, None, S

    calls = chain.calls.copy()
    puts  = chain.puts.copy()

    opt_type = opt_type.lower()
    if opt_type == "call":
        df = calls
    else:
        df = puts

    if df.empty:
        return np.nan, None, None, S

    df["strike_diff"] = abs(df["strike"] - target_strike)
    row = df.loc[df["strike_diff"].idxmin()]

    # infer market price
    mp = None
    for c in ["lastPrice", "last_price"]:
        if c in row and not math.isnan(row[c]):
            mp = float(row[c])
            break
    if mp is None:
        bid = float(row["bid"]) if not math.isnan(row["bid"]) else None
        ask = float(row["ask"]) if not math.isnan(row["ask"]) else None
        if bid is not None and ask is not None:
            mp = 0.5 * (bid + ask)
        elif bid is not None:
            mp = bid
        elif ask is not None:
            mp = ask
        else:
            mp = np.nan

    chosen_strike = float(row["strike"])
    chosen_expiry = pd.to_datetime(nearest_exp_str).date()
    return mp, chosen_strike, chosen_expiry, S

# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():
    r, sigma, options = load_data()

    print("=== Black–Scholes vs Market Option Prices (same spot) ===")
    print(f"Underlying proxy ticker: {UNDERLYING_TICKER}")
    print(f"Risk-free rate (annual): {r:.4%}")
    print(f"Historical volatility from futures: {sigma:.4%}\n")

    results = []
    for _, row in options.iterrows():
        opt_type = row["type"].capitalize()
        K = float(row["strike"])
        T = float(row["T"])
        expiry_dt = parse_date_safe(row["expiry_date"])

        # Get market price + spot used from CORN
        market_price, matched_strike, matched_expiry, S_spot = get_market_price(
            UNDERLYING_TICKER, opt_type, expiry_dt, K
        )

        # Use the SAME spot S_spot in Black–Scholes
        model_price = black_scholes_price(opt_type, S_spot, K, r, sigma, T)
        diff = model_price - market_price if not math.isnan(market_price) else np.nan

        results.append(
            {
                "type": opt_type,
                "target_strike": K,
                "target_expiry": expiry_dt,
                "T_years": T,
                "spot_used": S_spot,
                "model_price": model_price,
                "matched_market_strike": matched_strike,
                "matched_market_expiry": matched_expiry,
                "market_price": market_price,
                "model_minus_market": diff,
            }
        )

    result_df = pd.DataFrame(results)
    print(result_df.round(4))

    valid = result_df.dropna(subset=["market_price"])
    if not valid.empty:
        avg_diff = valid["model_minus_market"].mean()
        avg_abs_diff = valid["model_minus_market"].abs().mean()
        print("\nSummary (rows with market prices):")
        print(f"  Average (Model - Market): {avg_diff:.4f}")
        print(f"  Average |Model - Market|: {avg_abs_diff:.4f}")
    else:
        print("\nNo usable market prices returned. Check ticker/options availability.")

    out_file = "bsm_vs_market_same_spot.csv"
    result_df.to_csv(out_file, index=False)
    print(f"\nDetailed results saved to: {out_file}")


if __name__ == "__main__":
    main()
