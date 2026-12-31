"""Walk-forward evaluation."""
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from src.prediction import infer
from src.training import NAMES, fit_all


def walk_forward(data, config):
    """Expanding window: fit on the past only, score the next block."""
    size, start = config["walk_forward"]["test"], config["walk_forward"]["min_train"]
    frames, rows = [], []
    for fold, begin in enumerate(range(start, len(data), size), 1):
        end = min(begin + size, len(data))
        bundle = fit_all(data.iloc[:begin], config)
        out = data.iloc[begin:end][["log_return"]].copy()
        states = {}
        for name in NAMES:
            s, regime, _ = infer(bundle, name, data.iloc[:end])
            states[name], out[name] = s[begin:], regime.iloc[begin:]
        for name in NAMES:
            rows.append({"fold": fold, "model": name, "train_end": data.index[begin - 1],
                         "test_end": data.index[end - 1],
                         "states": len(bundle["labels"][name]),
                         "switch_rate": np.mean(np.diff(states[name]) != 0),
                         "agreement_with_HMM": adjusted_rand_score(states["HMM"], states[name])})
        frames.append(out)
    if not frames:
        raise ValueError("Not enough history for walk-forward evaluation")
    return pd.concat(frames), pd.DataFrame(rows)
