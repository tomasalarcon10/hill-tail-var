"""Download 20 years of daily index closes with yfinance.

    python src/download.py

Writes data/raw/indices.csv (one column per index, local-currency price index) and data/raw/download_log.json.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

try:
    import pandas as pd
    import yfinance as yf
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "yfinance", "pandas"])
    import pandas as pd
    import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)
CFG = json.load(open(ROOT / "data" / "indices.json"))


def one(ticker):
    for attempt in range(4):
        try:
            df = yf.download(ticker, start=CFG["start"], auto_adjust=False, progress=False, threads=False)
            if len(df):
                s = df["Close"]
                s = s.iloc[:, 0] if isinstance(s, pd.DataFrame) else s
                return s.dropna()
            return None
        except Exception as e:  # rate limits or network hiccups
            print(f"  retry {attempt + 1} for {ticker}: {e}")
            time.sleep(8 * (attempt + 1))
    return None


if __name__ == "__main__":
    cols, used, missing = {}, {}, []
    for ix in CFG["indices"]:
        got = None
        for t in [ix["ticker"]] + ix.get("alternatives", []):
            s = one(t)
            if s is not None and len(s) > 250:
                got = (t, s)
                break
        if got is None:
            missing.append(ix["ticker"])
            print(f"{ix['name']:28s} MISSING")
            continue
        cols[ix["ticker"]] = got[1]
        used[ix["ticker"]] = got[0]
        print(f"{ix['name']:28s} {got[0]:10s} {got[1].index[0].date()} to {got[1].index[-1].date()}  {len(got[1])} days")
        time.sleep(1)
    px = pd.DataFrame(cols).sort_index()
    px.index.name = "Date"
    px.to_csv(RAW / "indices.csv")
    log = {"downloaded": pd.Timestamp.now().isoformat(timespec="seconds"), "start": CFG["start"],
           "last_date": str(px.index.max().date()), "tickers_used": used, "missing": missing,
           "yfinance": yf.__version__}
    json.dump(log, open(RAW / "download_log.json", "w"), indent=1)
    print(f"\n{len(cols)}/{len(CFG['indices'])} indices. Missing: {missing or 'none'}")
