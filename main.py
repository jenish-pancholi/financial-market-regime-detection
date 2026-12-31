"""Offline training: python main.py [--ticker ^GSPC]"""
import argparse
import os

import joblib

from src.evaluation import walk_forward
from src.prediction import infer
from src.preprocessing import FEATURES, add_features, download, load_config, slug
from src.training import NAMES, fit_all


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    config = load_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker")
    ticker = parser.parse_args().ticker
    for name in [ticker] if ticker else config["tickers"]:
        raw = download(name, config["start"])
        raw.to_csv(f"data/raw/{slug(name)}.csv")
        data = add_features(raw)
        for folder in ["data/processed", "outputs/predictions", "outputs/reports", "models"]:
            os.makedirs(folder, exist_ok=True)
        data.to_csv(f"data/processed/{slug(name)}.csv")
        oos, folds = walk_forward(data, config)
        oos.to_csv(f"outputs/reports/{slug(name)}_oos.csv")
        folds.to_csv(f"outputs/reports/{slug(name)}_folds.csv", index=False)
        bundle = fit_all(data, config)
        bundle["ticker"] = name
        joblib.dump(bundle, f"models/{slug(name)}.joblib", compress=3)
        result = data[["Close"] + FEATURES].copy()
        for model in NAMES:
            _, result[model], _ = infer(bundle, model, data)
        result.to_csv(f"outputs/predictions/{slug(name)}.csv")
        print(name, "saved; data through", data.index[-1].date())



if __name__ == "__main__":
    main()
