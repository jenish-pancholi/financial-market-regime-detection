"""Download, validation and causal (past-only) features."""
import numpy as np
import pandas as pd
import yaml
import yfinance as yf

FEATURES = ["log_return", "vol_21", "momentum_63", "ma_ratio", "drawdown"]


def load_config(path="config/config.yaml"):
    with open(path) as file:
        return yaml.safe_load(file)


def slug(ticker):
    return ticker.replace("^", "").replace(".", "_")


def download(ticker, start):
    data = yf.download(ticker, start=start, auto_adjust=True, progress=False,
                       multi_level_index=False)
    if data.empty:
        raise ValueError(f"No data returned for {ticker}")
    # today's bar may still be forming, so drop it
    data = data[data.index.date < pd.Timestamp.today().date()]
    data = data[~data.index.duplicated()].sort_index().dropna(subset=["Close"])
    return data[data["Close"] > 0]  # gaps are left as gaps, never filled


def add_features(data):
    out = data.copy()
    close = out["Close"]
    out["return"] = close.pct_change()
    out["log_return"] = np.log(close).diff()
    out["vol_21"] = out["log_return"].rolling(21).std() * np.sqrt(252)
    out["vol_change"] = out["vol_21"].diff(21)
    out["momentum_63"] = close.pct_change(63)
    out["ma_ratio"] = close.rolling(50).mean() / close.rolling(200).mean() - 1
    out["drawdown"] = close / close.cummax() - 1
    return out.dropna(subset=FEATURES)
