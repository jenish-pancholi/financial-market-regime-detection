"""Causal inference."""
import numpy as np
import pandas as pd
from scipy.special import logsumexp

from src.preprocessing import FEATURES


def filtered_proba(hmm, X):
    """P(state_t | data up to t). hmm.predict_proba would also use the future."""
    emission = hmm._compute_log_likelihood(X)
    with np.errstate(divide="ignore"):
        start, trans = np.log(hmm.startprob_), np.log(hmm.transmat_)
    alpha = np.empty_like(emission)
    for t in range(len(X)):
        prior = start if t == 0 else logsumexp(alpha[t - 1][:, None] + trans, axis=0)
        alpha[t] = prior + emission[t]
        alpha[t] -= logsumexp(alpha[t])
    return np.exp(alpha)


def probabilities(bundle, name, data):
    X = bundle["scaler"].transform(data[FEATURES])
    model = bundle[name]
    if name == "HMM":
        return filtered_proba(model, X)
    if name == "GMM":
        return model.predict_proba(X)
    return np.eye(model.n_clusters)[model.predict(X)]  # hard assignment


def infer(bundle, name, data):
    proba = probabilities(bundle, name, data)
    states = proba.argmax(axis=1)
    labels = bundle["labels"][name]
    regime = pd.Series([labels.get(s, "Unlabelled") for s in states], index=data.index)
    columns = [f"{i}: {labels.get(i, 'Unlabelled')}" for i in range(proba.shape[1])]
    return states, regime, pd.DataFrame(proba, index=data.index, columns=columns)
