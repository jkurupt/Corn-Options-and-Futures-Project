"""
CornStrategist.py
Academic payoff-only strategy tester for corn futures options.

Assumptions:
- No premium column in the options CSV (payoff-only model)
- Option payoffs are intrinsic only
- Future prices are simulated from 50% to 150% of spot

Strategies tested:
1. Covered Call, Protective Put
2. Bull/Bear Call Spread
3. Bull/Bear Put Spread
4. Butterfly Call & Butterfly Put
5. Straddle & Strangle

Output:
- For each category, prints at least 1 profitable strategy OR
  "No profitable strategies in Category"
- Provides explanations for why profitable strategies worked
"""

import pandas as pd
import numpy as np

# Adjust these paths as needed
FUTURES_FILE = "corn_futures_30d.csv"
OPTIONS_FILE = "corn_options_template.csv"

# Range of possible settlement prices to test
PRICE_RANGE = 0.50  # ±50% around spot

# ------------------------------------------------------------
# Load data
# ------------------------------------------------------------
def load_inputs():
    futures = pd.read_csv(FUTURES_FILE)
    opts = pd.read_csv(OPTIONS_FILE)

    # Normalize column names
    opts.columns = opts.columns.str.lower().str.strip()

    # Required columns
    required = {"type", "strike"}
    if not required.issubset(opts.columns):
        raise ValueError("Options CSV must contain columns: type, strike")

    # Use the very first futures settlement price
    F0 = float(futures["futures_price"].iloc[0])

    # Convert strike column to numeric
    opts["strike"] = pd.to_numeric(opts["strike"], errors="coerce")

    return F0, opts


# ------------------------------------------------------------
# Payoff Functions (no premiums)
# ------------------------------------------------------------
def call_payoff(S, K):
    return np.maximum(S - K, 0)

def put_payoff(S, K):
    return np.maximum(K - S, 0)


# Strategy definitions
def covered_call(S, F0, K):
    return (S - F0) - call_payoff(S, K)

def protective_put(S, F0, K):
    return (S - F0) + put_payoff(S, K)

def bull_call_spread(S, K1, K2):
    return call_payoff(S, K1) - call_payoff(S, K2)

def bear_call_spread(S, K1, K2):
    return -call_payoff(S, K1) + call_payoff(S, K2)

def bull_put_spread(S, K1, K2):
    return -put_payoff(S, K1) + put_payoff(S, K2)

def bear_put_spread(S, K1, K2):
    return put_payoff(S, K1) - put_payoff(S, K2)

def butterfly_call(S, K1, K2, K3):
    return call_payoff(S, K1) - 2*call_payoff(S, K2) + call_payoff(S, K3)

def butterfly_put(S, K1, K2, K3):
    return put_payoff(S, K1) - 2*put_payoff(S, K2) + put_payoff(S, K3)

def straddle(S, K):
    return call_payoff(S, K) + put_payoff(S, K)

def strangle(S, K1, K2):
    return call_payoff(S, K2) + put_payoff(S, K1)


# Utility
def is_profitable(payoffs):
    return np.max(payoffs) > 0


# ------------------------------------------------------------
# Main strategy tester
# ------------------------------------------------------------
def run_all(F0, opts):

    prices = np.linspace(F0*(1-PRICE_RANGE), F0*(1+PRICE_RANGE), 40)

    calls = opts[opts["type"].str.lower() == "call"].sort_values("strike")
    puts  = opts[opts["type"].str.lower() == "put"].sort_values("strike")

    print("\n====================================================")
    print("          CORN OPTIONS STRATEGY ANALYSIS")
    print("====================================================")

    # --------------------------------------------------------
    # 1. Covered Call & Protective Put
    # --------------------------------------------------------
    print("\n>> CATEGORY 1: Covered Calls & Protective Puts")

    profitable = False
    for _, opt in opts.iterrows():
        K = opt["strike"]

        cc = covered_call(prices, F0, K)
        pp = protective_put(prices, F0, K)

        if is_profitable(cc):
            profitable = True
            print(f"\n✓ PROFITABLE Covered Call (Strike {K})")
            print(f"  Max Payoff: {np.max(cc):.4f}")
            print("  Explanation: Futures gain exceeds call losses for certain price paths.")

        if is_profitable(pp):
            profitable = True
            print(f"\n✓ PROFITABLE Protective Put (Strike {K})")
            print(f"  Max Payoff: {np.max(pp):.4f}")
            print("  Explanation: Downside protection plus upside movement creates net gains.")

    if not profitable:
        print("No profitable strategies in Category.")

    # --------------------------------------------------------
    # 2. Bull Call Spread / Bear Call Spread
    # --------------------------------------------------------
    print("\n>> CATEGORY 2: Bull Call Spread & Bear Call Spread")

    profitable = False
    for i in range(len(calls)-1):
        K1, K2 = calls.iloc[i]["strike"], calls.iloc[i+1]["strike"]

        bcs = bull_call_spread(prices, K1, K2)
        bes = bear_call_spread(prices, K1, K2)

        if is_profitable(bcs):
            profitable = True
            print(f"\n✓ PROFITABLE Bull Call Spread ({K1}, {K2})")
            print(f"  Max Payoff: {np.max(bcs):.4f}")
            print("  Explanation: Long lower strike call dominates the short higher-strike call.")

        if is_profitable(bes):
            profitable = True
            print(f"\n✓ PROFITABLE Bear Call Spread ({K1}, {K2})")
            print(f"  Max Payoff: {np.max(bes):.4f}")
            print("  Explanation: Net payoff positive when price stays below strikes.")

    if not profitable:
        print("No profitable strategies in Category.")

    # --------------------------------------------------------
    # 3. Bull Put Spread / Bear Put Spread
    # --------------------------------------------------------
    print("\n>> CATEGORY 3: Bull Put Spread & Bear Put Spread")

    profitable = False
    for i in range(len(puts)-1):
        K1, K2 = puts.iloc[i]["strike"], puts.iloc[i+1]["strike"]

        bps = bull_put_spread(prices, K1, K2)
        bes = bear_put_spread(prices, K1, K2)

        if is_profitable(bps):
            profitable = True
            print(f"\n✓ PROFITABLE Bull Put Spread ({K1}, {K2})")
            print(f"  Max Payoff: {np.max(bps):.4f}")
            print("  Explanation: Price rising makes both put payoffs small, net positive gain.")

        if is_profitable(bes):
            profitable = True
            print(f"\n✓ PROFITABLE Bear Put Spread ({K1}, {K2})")
            print(f"  Max Payoff: {np.max(bes):.4f}")
            print("  Explanation: Long higher strike put gains faster when price drops.")

    if not profitable:
        print("No profitable strategies in Category.")

    # --------------------------------------------------------
    # 4. Butterfly Call & Put
    # --------------------------------------------------------
    print("\n>> CATEGORY 4: Butterfly Call & Butterfly Put")

    profitable = False

    # Call butterfly
    if len(calls) >= 3:
        for i in range(len(calls)-2):
            K1 = calls.iloc[i]["strike"]
            K2 = calls.iloc[i+1]["strike"]
            K3 = calls.iloc[i+2]["strike"]
            bf = butterfly_call(prices, K1, K2, K3)

            if is_profitable(bf):
                profitable = True
                print(f"\n✓ PROFITABLE Butterfly Call ({K1}, {K2}, {K3})")
                print(f"  Max Payoff: {np.max(bf):.4f}")
                print("  Explanation: Payoff peaks when price settles near the middle strike.")

    # Put butterfly
    if len(puts) >= 3:
        for i in range(len(puts)-2):
            K1 = puts.iloc[i]["strike"]
            K2 = puts.iloc[i+1]["strike"]
            K3 = puts.iloc[i+2]["strike"]
            bf = butterfly_put(prices, K1, K2, K3)

            if is_profitable(bf):
                profitable = True
                print(f"\n✓ PROFITABLE Butterfly Put ({K1}, {K2}, {K3})")
                print(f"  Max Payoff: {np.max(bf):.4f}")
                print("  Explanation: Best outcome when price lands near middle strike.")

    if not profitable:
        print("No profitable strategies in Category.")

    # --------------------------------------------------------
    # 5. Straddle & Strangle
    # --------------------------------------------------------
    print("\n>> CATEGORY 5: Straddle & Strangle")

    profitable = False

    # ATM straddle
    ATM = opts.iloc[(opts["strike"] - F0).abs().idxmin()]
    K_atm = ATM["strike"]

    call_at_K = calls[calls["strike"] == K_atm]
    put_at_K  = puts[puts["strike"] == K_atm]

    if not call_at_K.empty and not put_at_K.empty:
        st = straddle(prices, K_atm)
        if is_profitable(st):
            profitable = True
            print(f"\n✓ PROFITABLE Straddle @ {K_atm}")
            print(f"  Max Payoff: {np.max(st):.4f}")
            print("  Explanation: Large upward or downward move creates strong intrinsic value.")

    # Strangles: K_put < K_call
    for _, p in puts.iterrows():
        for _, c in calls.iterrows():
            if p["strike"] < c["strike"]:
                sg = strangle(prices, p["strike"], c["strike"])
                if is_profitable(sg):
                    profitable = True
                    print(f"\n✓ PROFITABLE Strangle ({p['strike']}, {c['strike']})")
                    print(f"  Max Payoff: {np.max(sg):.4f}")
                    print("  Explanation: Wide wings benefit from large price jumps.")

    if not profitable:
        print("No profitable strategies in Category.")

    print("\n====================================================")
    print("                  ANALYSIS COMPLETE")
    print("====================================================")


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------
if __name__ == "__main__":
    F0, opts = load_inputs()
    run_all(F0, opts)
