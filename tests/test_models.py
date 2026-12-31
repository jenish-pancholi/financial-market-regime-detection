import numpy as np
import pandas as pd

from src.preprocessing import add_features, load_config
from src.prediction import filtered_proba
from src.training import fit_all


def prices(n=700):
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame({"Close": close}, index=pd.bdate_range("2020-01-01", periods=n))


def test_features_and_hmm_use_no_future():
    full, cut = add_features(prices()), add_features(prices().iloc[:600])
    pd.testing.assert_frame_equal(full.loc[cut.index], cut)
    bundle = fit_all(full, load_config())
    X = bundle["scaler"].transform(full[["log_return", "vol_21", "momentum_63", "ma_ratio", "drawdown"]])
    np.testing.assert_allclose(filtered_proba(bundle["HMM"], X)[:300],
                               filtered_proba(bundle["HMM"], X[:300]))
