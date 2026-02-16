"""
FastAPI backend for the Macro Event Reaction Dashboard.
Serves computed data as JSON for the React frontend.
"""

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import pandas as pd
import numpy as np
import json
import os
import sys

# Ensure we can import local modules
sys.path.insert(0, os.path.dirname(__file__))

from macro_events import get_all_events
from market_data import fetch_market_data, compute_event_reactions, compute_conditional_averages

# Global data store
data = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load data once at startup."""
    print("Loading event data...")
    events_df = get_all_events()
    print(f"  {len(events_df)} events loaded")

    print("Fetching market data...")
    market_data = fetch_market_data()
    print(f"  {len(market_data)} tickers loaded")

    print("Computing reactions...")
    reactions_df = compute_event_reactions(events_df, market_data)
    print(f"  {len(reactions_df)} reaction observations")

    print("Computing conditional averages...")
    cond_avgs_df = compute_conditional_averages(reactions_df)
    print(f"  {len(cond_avgs_df)} conditional average rows")

    data["events"] = events_df
    data["reactions"] = reactions_df
    data["cond_avgs"] = cond_avgs_df

    print("Ready!")
    yield
    data.clear()


app = FastAPI(title="Macro Reaction API", lifespan=lifespan)

# CORS — allow frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Asset name mapping (frontend uses short names, backend uses full names)
MARKET_MAP = {
    "S&P 500": "S&P 500 (SPY)",
    "Dollar Index": "US Dollar Index (DXY)",
    "10Y Bonds": "10Y Treasury Yield",
    "VIX": "VIX",
}
MARKET_MAP_REVERSE = {v: k for k, v in MARKET_MAP.items()}

HORIZON_MAP = {
    "Same day": "T+0",
    "Next day": "T+1",
    "Day 3": "T+2",
    "Week later": "T+5",
}
HORIZON_MAP_REVERSE = {v: k for k, v in HORIZON_MAP.items()}


def safe_json(df: pd.DataFrame) -> list:
    """Convert DataFrame to JSON-safe list of dicts."""
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = df[col].dt.strftime("%Y-%m-%d")
        elif df[col].dtype == "object":
            pass
        else:
            df[col] = df[col].apply(lambda x: None if pd.isna(x) else x)
    return json.loads(df.to_json(orient="records"))


@app.get("/")
def root():
    """Root endpoint - API status and documentation link."""
    return {
        "status": "ok",
        "message": "Macro Reaction API",
        "docs": "/docs",
        "endpoints": [
            "/api/stats",
            "/api/scatter",
            "/api/conditional",
            "/api/path",
            "/api/histogram",
            "/api/events"
        ]
    }


@app.get("/api/stats")
def get_stats(indicator: str = "CPI"):
    """Summary statistics for the metric cards."""
    events = data["events"]
    filtered = events[events["event_type"] == indicator]
    total = len(filtered)
    above = int((filtered["surprise_direction"] == "Above").sum())
    below = int((filtered["surprise_direction"] == "Below").sum())
    avg = float(filtered["surprise"].mean()) if total > 0 else 0.0

    # Format surprise with units
    if indicator == "CPI":
        avg_formatted = f"{avg:+.2f} pp"
    elif indicator == "NFP":
        avg_formatted = f"{avg:+.0f}K" if abs(avg) >= 1 else f"{avg:+.1f}K"
    else:
        avg_formatted = f"{avg:+.1f} pts"

    return {
        "totalReleases": total,
        "beatExpectation": above,
        "missExpectation": below,
        "avgSurprise": avg_formatted,
        "avgSurpriseRaw": round(avg, 4),
        "beatPct": round(above / total * 100) if total > 0 else 0,
        "missPct": round(below / total * 100) if total > 0 else 0,
        "years": "2 years",
    }


@app.get("/api/scatter")
def get_scatter(indicator: str = "CPI", market: str = "S&P 500", horizon: str = "Same day"):
    """Data for the scatter chart (surprise vs reaction)."""
    reactions = data["reactions"]
    asset_name = MARKET_MAP.get(market, market)
    window = HORIZON_MAP.get(horizon, horizon)

    subset = reactions[
        (reactions["event_type"] == indicator)
        & (reactions["asset_name"] == asset_name)
        & (reactions["window"] == window)
    ].copy()

    if subset.empty:
        return {"points": [], "trend": None, "stats": None}

    points = []
    for _, row in subset.iterrows():
        points.append({
            "x": float(row["surprise"]),
            "y": float(row["reaction"]),
            "direction": row["surprise_direction"],
            "date": row["event_date"].strftime("%Y-%m-%d") if hasattr(row["event_date"], "strftime") else str(row["event_date"]),
            "actual": float(row["actual"]),
            "consensus": float(row["consensus"]),
        })

    # Compute trend line
    x = subset["surprise"].astype(float).values
    y = subset["reaction"].astype(float).values
    trend = None
    r_squared = None
    p_value = None

    if len(x) >= 4:
        z = np.polyfit(x, y, 1)
        p = np.poly1d(z)
        x_range = np.linspace(x.min(), x.max(), 50)
        trend = [{"x": float(xi), "y": float(p(xi))} for xi in x_range]

        # R-squared
        ss_res = np.sum((y - p(x)) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = round(1 - ss_res / ss_tot, 3) if ss_tot > 0 else 0

        # Approximate p-value from correlation
        n = len(x)
        r = np.corrcoef(x, y)[0, 1]
        t_stat = r * np.sqrt((n - 2) / (1 - r**2)) if abs(r) < 1 else 0
        # Rough two-tailed p-value approximation
        try:
            from scipy import stats as scipy_stats
            p_value = round(2 * scipy_stats.t.sf(abs(t_stat), n - 2), 4)
        except Exception:
            p_value = None

    return {
        "points": points,
        "trend": trend,
        "stats": {
            "rSquared": r_squared,
            "pValue": p_value,
            "n": len(points),
            "significant": bool(p_value is not None and p_value < 0.05),
        },
    }


@app.get("/api/conditional")
def get_conditional(indicator: str = "CPI", horizon: str = "Same day"):
    """Data for the conditional bar chart (above vs below averages)."""
    avgs = data["cond_avgs"]
    window = HORIZON_MAP.get(horizon, horizon)

    subset = avgs[
        (avgs["event_type"] == indicator)
        & (avgs["window"] == window)
        & (avgs["surprise_direction"].isin(["Above", "Below"]))
    ].copy()

    if subset.empty:
        return []

    results = []
    for _, row in subset.iterrows():
        asset_short = MARKET_MAP_REVERSE.get(row["asset_name"], row["asset_name"])
        results.append({
            "asset": asset_short,
            "direction": row["surprise_direction"],
            "avgReaction": round(float(row["avg_reaction"]), 4),
            "medReaction": round(float(row["med_reaction"]), 4) if pd.notna(row.get("med_reaction")) else None,
            "stdReaction": round(float(row["std_reaction"]), 4) if pd.notna(row.get("std_reaction")) else None,
            "count": int(row["count"]),
        })

    return results


@app.get("/api/path")
def get_path(indicator: str = "CPI", market: str = "S&P 500"):
    """Data for the reaction path chart (T+0 through T+5)."""
    reactions = data["reactions"]
    asset_name = MARKET_MAP.get(market, market)

    subset = reactions[
        (reactions["event_type"] == indicator)
        & (reactions["asset_name"] == asset_name)
    ].copy()

    if subset.empty:
        return {"individual": [], "averages": []}

    # Individual event paths
    individual = []
    for event_date, grp in subset.groupby("event_date"):
        grp = grp.sort_values("window_days")
        direction = grp["surprise_direction"].iloc[0]
        path = []
        for _, row in grp.iterrows():
            path.append({
                "window": row["window"],
                "windowDays": int(row["window_days"]),
                "reaction": float(row["reaction"]),
            })
        individual.append({
            "date": event_date.strftime("%Y-%m-%d") if hasattr(event_date, "strftime") else str(event_date),
            "direction": direction,
            "path": path,
        })

    # Average paths by direction
    averages = []
    for direction in ["Above", "Below"]:
        dir_subset = subset[subset["surprise_direction"] == direction]
        if dir_subset.empty:
            continue
        avg = dir_subset.groupby("window_days").agg(
            {"reaction": "mean", "window": "first"}
        ).sort_index()
        path = []
        for w_days, row in avg.iterrows():
            path.append({
                "window": row["window"],
                "windowDays": int(w_days),
                "reaction": float(row["reaction"]),
            })
        averages.append({"direction": direction, "path": path})

    return {"individual": individual, "averages": averages}


@app.get("/api/histogram")
def get_histogram(indicator: str = "CPI"):
    """Data for the surprise distribution histogram."""
    events = data["events"]
    filtered = events[events["event_type"] == indicator]

    surprises = filtered["surprise"].astype(float).tolist()

    return {
        "values": surprises,
        "count": len(surprises),
        "mean": round(float(filtered["surprise"].mean()), 4) if len(surprises) > 0 else 0,
        "std": round(float(filtered["surprise"].std()), 4) if len(surprises) > 1 else 0,
    }


@app.get("/api/events")
def get_events(indicator: str = None):
    """Raw event data."""
    events = data["events"]
    if indicator:
        events = events[events["event_type"] == indicator]
    return safe_json(events)
