"""Augmented Dickey-Fuller tests reported in Chapter 4 (Normality Assessment) and Appendix I.

    python -m scripts.adf_check                         # default inputs, writes results/adf_results.json
    python -m scripts.adf_check --if-stale              # skip when the output is newer than every input
    python -m scripts.adf_check --raw path/to/file.csv --out results/adf_results.json

Series tested (constant-only ADF, statsmodels.tsa.stattools.adfuller; H0 = unit root):
  * daily close: last one-minute close of each UTC day, 2012-01-01 to 2025-12-31 (lag length by AIC),
    also with a linear trend, and daily log returns
  * one-minute close in the training / validation / test splits (data/processed/y_*.npy), 30 lags
  * the one-step change of that close (what the forecast heads predict), 30 lags

Not rejecting H0 for the level does not show that a unit root exists; rejecting it for the changes says nothing
about constant variance. With millions of rows the test rejects even small departures from a unit root.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_RAW = os.path.join("data", "raw", "dukascopy_eurusd_1min_2012_2026.csv")
DEFAULT_PROCESSED = os.path.join("data", "processed")
DEFAULT_OUT = os.path.join("results", "adf_results.json")


def _adf(name: str, x, results: dict, **kw) -> None:
    from statsmodels.tsa.stattools import adfuller
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    r = adfuller(x, **kw)
    results[name] = dict(n=int(len(x)), stat=float(r[0]), p=float(r[1]), lags=int(r[2]), nobs=int(r[3]),
                         crit={k: float(v) for k, v in r[4].items()}, spec={k: str(v) for k, v in kw.items()})
    p = results[name]["p"]
    print(f"  {name:<28} ADF = {r[0]:>9.3f}   p {'< .001' if p < 0.001 else f'= {p:.3f}'}   n = {len(x):,}   "
          f"lags = {r[2]}", flush=True)


def _inputs(raw: str, processed: str) -> list[str]:
    return [raw] + [os.path.join(processed, f"y_{s}.npy") for s in ("train", "val", "test")]


def is_stale(out: str, raw: str, processed: str) -> bool:
    if not os.path.exists(out):
        return True
    t = os.path.getmtime(out)
    return any(os.path.exists(f) and os.path.getmtime(f) > t for f in _inputs(raw, processed))


def run(raw: str, processed: str, out: str) -> dict:
    import pandas as pd
    import statsmodels
    results: dict = {}
    print(f"[adf] daily series from {raw}", flush=True)
    df = pd.read_csv(raw, usecols=["timestamp", "close"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df[(df.timestamp >= "2012-01-01") & (df.timestamp < "2026-01-01")].set_index("timestamp")
    daily = df["close"].resample("1D").last().dropna()
    _adf("daily_close_level", daily.values, results, regression="c", autolag="AIC")
    _adf("daily_close_level_ct", daily.values, results, regression="ct", autolag="AIC")
    _adf("daily_log_return", np.diff(np.log(daily.values)), results, regression="c", autolag="AIC")
    noon = df["close"].between_time("12:00", "12:00")
    _adf("noon_close_level", noon.values, results, regression="c", autolag="AIC")
    print(f"[adf] one-minute series from {processed}", flush=True)
    for s in ("train", "val", "test"):
        y = np.load(os.path.join(processed, f"y_{s}.npy")).astype(np.float64).ravel()
        _adf(f"min_close_level_{s}", y, results, regression="c", maxlag=30, autolag=None)
        _adf(f"min_close_change_{s}", np.diff(y), results, regression="c", maxlag=30, autolag=None)
    meta = {"computed_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
            "statsmodels": statsmodels.__version__, "pandas": pd.__version__, "numpy": np.__version__,
            "inputs": _inputs(raw, processed)}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf8") as fh:
        json.dump(dict(results, _meta=meta), fh, indent=1)
    print(f"[adf] wrote {out}", flush=True)
    return results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=DEFAULT_RAW)
    ap.add_argument("--processed", default=DEFAULT_PROCESSED)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--if-stale", action="store_true", help="do nothing when the output is newer than every input")
    ap.add_argument("--check-only", action="store_true", help="say whether the tests would run; compute nothing")
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    missing = [f for f in _inputs(a.raw, a.processed) if not os.path.exists(f)]
    if missing:
        print("[adf] inputs missing, not run: " + ", ".join(missing), flush=True)
        return 2
    if a.check_only:
        print(f"[adf] {'would run: the data are newer than ' + a.out if is_stale(a.out, a.raw, a.processed) else a.out + ' is current; would be skipped'}", flush=True)
        return 0
    if a.if_stale and not is_stale(a.out, a.raw, a.processed):
        print(f"[adf] {a.out} is current (newer than its inputs), skipped", flush=True)
        return 0
    try:
        import statsmodels  # noqa: F401
    except ImportError:
        print("[adf] statsmodels is not installed: python -m pip install statsmodels", flush=True)
        return 2
    run(a.raw, a.processed, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
