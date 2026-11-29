"""Synthetic panel with a known nonlinear factor (for tests and the demo).

The generator exists so that *recovery* can be measured: we implant a factor,
then ask whether the search finds it. It is not a market simulator.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def make_panel(n_dates: int = 120, n_stocks: int = 200, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_dates)
    frames = []
    for d in dates:
        style = rng.normal(0.0, 1.0)
        x0 = style + 0.6 * rng.normal(0.0, 1.0, n_stocks)
        x1 = rng.normal(0.0, 1.0, n_stocks)
        x2 = rng.normal(0.0, 1.0, n_stocks)
        x3 = np.abs(rng.normal(0.0, 1.0, n_stocks)) + 1e-3
        # implanted truth: a slow trend on x0 plus an interaction between x1 and x2
        ret = 0.0008 * x0 + 0.0012 * x1 * x2 + rng.normal(0.0, 0.018, n_stocks)
        frames.append(pd.DataFrame({"date": d, "sid": np.arange(n_stocks), "x0": x0,
                                    "x1": x1, "x2": x2, "x3": x3, "fwd_ret": ret}))
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df["sid"] = df["sid"].astype("int32")
    for c in ("x0", "x1", "x2", "x3", "fwd_ret"):
        df[c] = df[c].astype("float64")
    return df
