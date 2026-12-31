"""Model fitting and state labels."""
from hmmlearn.hmm import GaussianHMM
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.prediction import probabilities
from src.preprocessing import FEATURES

NAMES = ["HMM", "GMM", "KMeans"]


def label_states(data, states, config):
    """Name each state from its training-period return and volatility."""
    overall = data["log_return"].std()
    labels = {}
    for state, returns in data["log_return"].groupby(states):
        annual = returns.mean() * 252
        limit = config["trend_threshold"]
        trend = "Bullish" if annual > limit else "Bearish" if annual < -limit else "Sideways"
        labels[int(state)] = f"{trend}, {'high' if returns.std() > overall else 'low'} vol"
    return labels


def fit_all(train, config):
    scaler = StandardScaler().fit(train[FEATURES])
    X, seed = scaler.transform(train[FEATURES]), config["random_state"]
    hmms = [GaussianHMM(k, covariance_type="diag", n_iter=200, random_state=seed).fit(X)
            for k in config["states"]]
    gmms = [GaussianMixture(k, n_init=3, random_state=seed).fit(X) for k in config["states"]]
    hmm = min(hmms, key=lambda m: m.bic(X))
    gmm = min(gmms, key=lambda m: m.bic(X))
    kmeans = KMeans(hmm.n_components, n_init=10, random_state=seed).fit(X)
    bundle = {"scaler": scaler, "HMM": hmm, "GMM": gmm, "KMeans": kmeans,
              "train_end": train.index[-1], "labels": {}}
    for name in NAMES:
        states = probabilities(bundle, name, train).argmax(axis=1)
        bundle["labels"][name] = label_states(train, states, config)
    return bundle
