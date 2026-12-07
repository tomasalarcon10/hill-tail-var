"""Load index closes and turn them into daily log returns."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("HTV_RAW", ROOT / "data" / "raw"))
CFG = json.load(open(ROOT / "data" / "indices.json"))
MIN_DAYS = 2500  # at least ten years of history to enter the study


def returns() -> dict:
    """{ticker: {"name", "region", "dates", "r"}} with log returns rounded to 1e-10 (the dashboard uses the same numbers)."""
    px = pd.read_csv(RAW / "indices.csv", parse_dates=["Date"], index_col="Date")
    log = RAW / "download_log.json"
    if log.exists():  # the download day's close may still be intraday
        px = px[px.index < pd.Timestamp(json.load(open(log))["downloaded"][:10])]
    out = {}
    for ix in CFG["indices"]:
        t = ix["ticker"]
        if t not in px:
            continue
        s = px[t].dropna()
        s = s[s > 0]
        s = s[~s.index.duplicated()]
        r = np.log(s).diff().dropna()
        r = r[r != 0.0] if (r == 0.0).mean() > 0.05 else r  # drop stale closes only where they are common
        r = r.round(10)
        if len(r) < MIN_DAYS:
            continue
        out[t] = {"name": ix["name"], "region": ix["region"], "dates": [d.strftime("%Y-%m-%d") for d in r.index],
                  "r": r.to_numpy()}
    return out
