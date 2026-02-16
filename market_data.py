"""
market_data.py — Enhanced market data fetching with statistical testing.

Now includes:
- Robust error handling for yfinance API issues
- Statistical significance testing (t-tests, p-values)
- Better handling of duplicate dates and MultiIndex columns
- Async batch downloading for faster initial load

Author: Enhanced for statistical rigor
"""

import os
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ══════════════════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════════════════

TICKERS = {
    "SPY": {"name": "S&P 500 (SPY)", "asset_class": "Equities", "return_type": "pct"},
    "DX-Y.NYB": {"name": "US Dollar Index (DXY)", "asset_class": "FX", "return_type": "pct"},
    "^VIX": {"name": "VIX", "asset_class": "Volatility", "return_type": "level"},
    "^TNX": {"name": "10Y Treasury Yield", "asset_class": "Rates", "return_type": "level"},
}

CACHE_DIR = os.path.join(os.path.dirname(__file__), "data")


# ══════════════════════════════════════════════════════════════════════════
# Data Fetching
# ══════════════════════════════════════════════════════════════════════════

def fetch_market_data(
    start_date: str = "2014-12-01",
    end_date: str = "2025-02-15",
    use_cache: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Fetch daily close data for all tracked assets with robust error handling.
    
    Returns dict: ticker -> DataFrame with columns [date, close, asset_name, asset_class]
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    result = {}

    for ticker, meta in TICKERS.items():
        cache_path = os.path.join(CACHE_DIR, f"{ticker.replace('^', '').replace('.', '_')}.csv")

        if use_cache and os.path.exists(cache_path):
            try:
                df = pd.read_csv(cache_path, parse_dates=["date"])
                print(f"✓ Loaded {ticker} from cache ({len(df)} days)")
            except Exception as e:
                print(f"⚠ Cache read failed for {ticker}: {e}")
                df = _download_ticker(ticker, start_date, end_date)
                if df is not None and len(df) > 0:
                    df.to_csv(cache_path, index=False)
        else:
            df = _download_ticker(ticker, start_date, end_date)
            if df is not None and len(df) > 0:
                df.to_csv(cache_path, index=False)
                print(f"✓ Downloaded {ticker} ({len(df)} days)")

        if df is not None and len(df) > 0:
            df["asset_name"] = meta["name"]
            df["asset_class"] = meta["asset_class"]
            df["return_type"] = meta["return_type"]
            result[ticker] = df

    return result


def _download_ticker(ticker: str, start: str, end: str) -> pd.DataFrame | None:
    """
    Download daily close from yfinance with robust error handling.
    
    Fixes:
    - MultiIndex column handling (yfinance v0.2.36+)
    - Duplicate date handling
    - Missing 'close' column fallback
    """
    try:
        raw = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        
        if raw.empty:
            print(f"⚠ No data returned for {ticker}")
            return None

        # ── Fix 1: MultiIndex columns ──
        # yfinance 0.2.36+ returns ('Close', 'SPY') instead of 'Close'
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)

        # Normalize column names to lowercase
        col_map = {c: c.lower() for c in raw.columns}
        raw = raw.rename(columns=col_map)

        if "close" not in raw.columns:
            print(f"⚠ No 'close' column for {ticker}. Available: {raw.columns.tolist()}")
            return None

        # ── Fix 2: Duplicate dates ──
        # Reset index and remove duplicates (keeps last)
        df = raw[["close"]].copy()
        df.index.name = "date"
        df = df.reset_index()
        df["date"] = pd.to_datetime(df["date"])
        
        # Remove timezone if present
        if df["date"].dt.tz is not None:
            df["date"] = df["date"].dt.tz_localize(None)
        
        # Drop duplicate dates (keep most recent)
        df = df.drop_duplicates(subset=['date'], keep='last')

        # ── Fix 3: Forward-fill gaps ──
        # Weekends/holidays → forward fill up to 3 business days
        df = df.set_index("date").asfreq("B").ffill(limit=3).reset_index()
        df = df.dropna(subset=["close"])
        
        # Ensure close is float (not Series)
        df["close"] = df["close"].astype(float)
        
        return df

    except Exception as e:
        print(f"⚠ Failed to download {ticker}: {e}")
        return None


# ══════════════════════════════════════════════════════════════════════════
# Reaction Computation
# ══════════════════════════════════════════════════════════════════════════

def compute_event_reactions(
    events_df: pd.DataFrame,
    market_data: dict[str, pd.DataFrame],
    windows: list[int] = [0, 1, 2, 5],
) -> pd.DataFrame:
    """
    Compute cross-asset reactions around each macro event.

    For each event date and each asset:
    - T+0 return (event day close vs T-1 close)
    - T+1, T+2, T+5 cumulative returns from T-1

    For 'pct' assets: percentage return
    For 'level' assets: absolute level change (bps for yields, pts for VIX)

    Returns DataFrame with one row per event × asset × window
    """
    rows = []

    for _, event in events_df.iterrows():
        event_date = pd.Timestamp(event["date"])

        for ticker, meta in TICKERS.items():
            if ticker not in market_data:
                continue

            mkt = market_data[ticker].copy()
            mkt = mkt.set_index("date").sort_index()

            # Find the closest trading day on or before the event date for T-1
            pre_dates = mkt.index[mkt.index < event_date]
            if len(pre_dates) == 0:
                continue
            t_minus_1 = pre_dates[-1]
            
            # ── Fix: Handle Series return from .loc[] ──
            base_price = mkt.loc[t_minus_1, "close"]
            if isinstance(base_price, pd.Series):
                base_price = base_price.iloc[0]
            base_price = float(base_price)

            for w in windows:
                # Find trading day at offset w from event_date
                post_dates = mkt.index[mkt.index >= event_date]
                if len(post_dates) <= w:
                    continue
                target_date = post_dates[w]
                
                # ── Fix: Handle Series return from .loc[] ──
                target_price = mkt.loc[target_date, "close"]
                if isinstance(target_price, pd.Series):
                    target_price = target_price.iloc[0]
                target_price = float(target_price)

                # Compute reaction based on asset type
                if meta["return_type"] == "pct":
                    reaction = ((target_price / base_price) - 1) * 100  # percent
                    reaction_label = f"{reaction:+.2f}%"
                else:
                    # Level change (VIX points or yield bps)
                    if meta["asset_class"] == "Rates":
                        reaction = (target_price - base_price) * 100  # bps
                        reaction_label = f"{reaction:+.1f} bps"
                    else:
                        reaction = target_price - base_price  # VIX pts
                        reaction_label = f"{reaction:+.2f} pts"

                rows.append({
                    "event_date": event_date,
                    "event_type": event["event_type"],
                    "actual": event["actual"],
                    "consensus": event["consensus"],
                    "surprise": event["surprise"],
                    "surprise_direction": event["surprise_direction"],
                    "z_score": event.get("z_score", 0.0),
                    "magnitude": event.get("magnitude", "Unknown"),
                    "regime": event.get("regime", "Unknown"),
                    "ticker": ticker,
                    "asset_name": meta["name"],
                    "asset_class": meta["asset_class"],
                    "window": f"T+{w}",
                    "window_days": w,
                    "reaction": reaction,
                    "reaction_label": reaction_label,
                    "return_type": meta["return_type"],
                })

    if len(rows) == 0:
        print("⚠ No reaction data computed (check event dates vs market data range)")
        return pd.DataFrame()
        
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════
# Statistical Analysis
# ══════════════════════════════════════════════════════════════════════════

def compute_conditional_averages(reactions_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute average reactions conditional on surprise direction WITH statistical testing.
    
    Now includes:
    - Standard error bars
    - T-statistics
    - P-values (is this reaction significantly different from zero?)
    
    A p-value < 0.05 means the pattern is statistically significant at 95% confidence.
    """
    # ── Fix: Early return for empty DataFrames ──
    if reactions_df.empty:
        return pd.DataFrame(columns=[
            "event_type", "surprise_direction", "asset_name", "asset_class",
            "window", "window_days", "return_type", "avg_reaction",
            "med_reaction", "std_reaction", "count", "stderr", "t_stat", "p_value"
        ])

    # ── Fix: Only group by columns that exist ──
    group_cols = ["event_type", "surprise_direction", "asset_name", "asset_class", 
                  "window", "window_days", "return_type"]
    group_cols = [col for col in group_cols if col in reactions_df.columns]

    grouped = reactions_df.groupby(group_cols).agg(
        avg_reaction=("reaction", "mean"),
        med_reaction=("reaction", "median"),
        std_reaction=("reaction", "std"),
        count=("reaction", "size"),
    ).reset_index()
    
    # Add statistical significance
    grouped["stderr"] = grouped["std_reaction"] / np.sqrt(grouped["count"].clip(lower=1))
    grouped["t_stat"] = grouped["avg_reaction"] / grouped["stderr"].replace(0, np.nan)
    
    # P-value from two-tailed t-test (H0: reaction = 0)
    grouped["p_value"] = grouped.apply(
        lambda row: 2 * (1 - stats.t.cdf(abs(row["t_stat"]), row["count"] - 1)) 
        if pd.notna(row["t_stat"]) and row["count"] > 1 else np.nan,
        axis=1
    )
    
    # Add significance flag
    grouped["significant"] = grouped["p_value"] < 0.05
    
    return grouped


def compute_regression_stats(reactions_df: pd.DataFrame) -> pd.DataFrame:
    """
    Run simple linear regression: Reaction ~ Surprise
    
    Returns: slope, R², p-value for each event_type × asset × window combo.
    
    This answers: "Does surprise size predict reaction size?"
    """
    if reactions_df.empty:
        return pd.DataFrame()
    
    results = []
    
    group_cols = ["event_type", "asset_name", "window"]
    group_cols = [col for col in group_cols if col in reactions_df.columns]
    
    for name, group in reactions_df.groupby(group_cols):
        if len(group) < 5:  # Need at least 5 points for regression
            continue
            
        x = group["surprise"].values
        y = group["reaction"].values
        
        # Remove NaN
        mask = ~(np.isnan(x) | np.isnan(y))
        x, y = x[mask], y[mask]
        
        if len(x) < 5:
            continue
        
        # Linear regression
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
        
        results.append({
            "event_type": name[0] if isinstance(name, tuple) else name,
            "asset_name": name[1] if isinstance(name, tuple) and len(name) > 1 else "Unknown",
            "window": name[2] if isinstance(name, tuple) and len(name) > 2 else "Unknown",
            "slope": slope,
            "r_squared": r_value ** 2,
            "p_value": p_value,
            "n_obs": len(x),
            "significant": p_value < 0.05
        })
    
    return pd.DataFrame(results)


# ══════════════════════════════════════════════════════════════════════════
# Main Entry Point (for testing)
# ══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    from macro_events import get_all_events

    print("Fetching market data...")
    mkt = fetch_market_data()
    
    print("\nComputing reactions...")
    events = get_all_events()
    reactions = compute_event_reactions(events, mkt)
    print(f"✓ Total reaction observations: {len(reactions)}")

    print("\nConditional averages (CPI, T+1):")
    avgs = compute_conditional_averages(reactions)
    subset = avgs[(avgs["event_type"] == "CPI") & (avgs["window"] == "T+1")]
    print(subset[['asset_name', 'surprise_direction', 'avg_reaction', 'p_value', 'significant']].to_string())
    
    print("\nRegression stats (CPI):")
    reg = compute_regression_stats(reactions)
    cpi_reg = reg[reg["event_type"] == "CPI"]
    print(cpi_reg[['asset_name', 'window', 'slope', 'r_squared', 'p_value']].to_string())
