"""SDOF SVM + Bayes decision; run with D:\\Projects\\.venv\\Scripts\\python.exe SVM.py.

States: 0=ND, 1=MD, 2=SD. Actions: 0=none, 1=minor, 2=major.
Python counterpart of the MATLAB workflow; solver/decoding differences mean
the selected models and numbers need not exactly match MATLAB.
"""

from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.svm import SVC

DATA = (Path(__file__).parent / "data/original data"
        / "Meeting_Package_SVM_VoI_2026-10-29/SDOF_MC50/SDOF_MC50_features.csv")
DATA_5 = Path(__file__).parent / "data/original data/SDOF_MC50_5class/SDOF_MC50_5class.csv"
FEATURES = ["log_f_peak", "f_selected", "e_high", "spectral_centroid",
            "relative_bandwidth", "log_a_peak"]
PRIOR = np.array([0.995, 0.004, 0.001])
COST = np.array([[0, 10000, 400000], 
                 [2000, 5000, 100000],
                 [8000, 15000, 20000]])  # rows=actions, columns=true states


def data_config(classes=3, config=None):
    """Return the CSV, state prior and action-by-state costs; read optional JSON.

    Five states require engineering priors/costs in cost_5class.json or --config.
    Its keys are 'prior' (five probabilities) and 'cost' (one row per action).
    """
    if classes not in (3, 5):
        raise ValueError("classes must be 3 or 5")
    path = DATA if classes == 3 else DATA_5
    if config is None and classes == 3:
        return path, PRIOR, COST
    config = Path(config) if config is not None else Path(__file__).parent / "cost_5class.json"
    if not config.is_file():
        raise ValueError(f"Provide engineering 'prior' and 'cost' in {config} or use --config FILE")
    settings = json.loads(config.read_text(encoding="utf-8-sig"))
    prior, cost = np.asarray(settings["prior"], dtype=float), np.asarray(settings["cost"], dtype=float)
    if (prior.shape != (classes,) or not np.isfinite(prior).all()
            or (prior < 0).any() or not np.isclose(prior.sum(), 1)):
        raise ValueError(f"prior must contain {classes} finite nonnegative probabilities summing to 1")
    if (cost.ndim != 2 or cost.shape[1] != classes or cost.shape[0] == 0
            or not np.isfinite(cost).all() or (cost < 0).any() or cost.max() <= 0):
        raise ValueError(f"cost must have one row per action and {classes} columns of nonnegative costs")
    return path, prior, cost


def load_data(path=DATA):
    """Read prepared features/labels, or rebuild the original three-state data."""
    t = pd.read_csv(path)
    if all(name in t.columns for name in FEATURES):
        X, y = t[FEATURES].to_numpy(dtype=float), t.label.to_numpy(dtype=int)
    else:
        healthy_k = t.loc[t.label == "ND"].set_index("time_index").k_value
        loss = 1 - t.k_value.to_numpy() / t.time_index.map(healthy_k).to_numpy()
        y = np.digitize(loss, [0.02, 0.15])
        eps = np.finfo(float).eps
        X = np.column_stack([
            np.log(np.maximum(t.f_peak, eps)), t.f_selected, t.e_high,
            t.spectral_centroid,
            t.spectral_bandwidth / np.maximum(t.spectral_centroid, eps),
            np.log(np.maximum(t.a_peak, eps)),
        ])
    return {s: (X[t.split.str.upper() == s], y[t.split.str.upper() == s])
            for s in ("TRAIN", "VALIDATION", "TEST")}


def train(X, y, family="RBF", wMD=1, wSD=8):
    """Fit a weighted SVM; return (model, training mean, training std)."""
    mu, sigma = X.mean(axis=0), X.std(axis=0, ddof=1)
    sigma[sigma < np.finfo(float).eps] = 1
    weights = np.array([1, wMD, wSD])[y] * len(y) / (3 * np.bincount(y)[y])
    model = SVC(kernel={"Linear": "linear", "Poly2": "poly", "RBF": "rbf"}[family],
                C=3 if family == "Linear" else 1, degree=2, gamma=1, coef0=1)
    model.fit((X - mu) / sigma, y, sample_weight=weights)
    return model, mu, sigma


def predict(fitted, X):
    """Return predicted states (0/1/2), using training-set scaling."""
    model, mu, sigma = fitted
    return model.predict((X - mu) / sigma)


def posterior_cost(y_true, y_pred, prior=PRIOR, cost=COST, actions=None, alpha=0.5):
    """Estimate likelihood/posterior and cost; pass validation actions for TEST.

    likelihood: rows=true states, columns=predictions.
    posterior: rows=predictions, columns=true states.
    action_costs: rows=predictions, columns=actions.
    """
    # Predictions can be states, or direct actions (not necessarily as many as states).
    outputs = len(prior) if actions is None else len(actions)
    M = np.zeros((len(prior), outputs), dtype=int)
    np.add.at(M, (y_true, y_pred), 1)
    likelihood = (M + alpha) / (M + alpha).sum(axis=1, keepdims=True)
    joint = prior[:, None] * likelihood  # P(true state, prediction)
    posterior = (joint / joint.sum(axis=0, keepdims=True)).T
    action_costs = posterior @ cost.T
    actions = action_costs.argmin(axis=1) if actions is None else np.asarray(actions)
    expected_cost = float(np.sum(joint * cost[actions, :].T))
    return dict(confusion=M, likelihood=likelihood, posterior=posterior,
                action_costs=action_costs, actions=actions,
                expected_cost=expected_cost,
                voi=float(np.min(cost @ prior) - expected_cost),
                accuracy=float(np.trace(M) / M.sum()) if M.shape[0] == M.shape[1] else np.nan,
                balanced_accuracy=float(np.mean(np.diag(M) / M.sum(axis=1)))
                if M.shape[0] == M.shape[1] else np.nan)


if __name__ == "__main__":
    data = load_data()
    Xtrain, ytrain = data["TRAIN"]
    Xval, yval = data["VALIDATION"]
    Xtest, ytest = data["TEST"]
    candidates = []
    for config in product(("Linear", "Poly2", "RBF"), (1, 2, 4, 6), (1, 2, 4, 8)):
        val = posterior_cost(yval, predict(train(Xtrain, ytrain, *config), Xval))
        candidates.append((config, val))
        print(f"Candidate {len(candidates):2}/48 {config}: "
              f"BA={val['balanced_accuracy']:.4f}, cost={val['expected_cost']:.2f}",
              flush=True)

    selected = {
        "Traditional": max(candidates, key=lambda item: item[1]["balanced_accuracy"]),
        "VoI": min(candidates, key=lambda item: item[1]["expected_cost"]),
    }
    Xdev, ydev = np.concatenate([Xtrain, Xval]), np.concatenate([ytrain, yval])
    for name, (config, val) in selected.items():
        fitted = train(Xdev, ydev, *config)
        test = posterior_cost(ytest, predict(fitted, Xtest), actions=val["actions"])
        print(f"\n{name}: {config}; validation actions={val['actions']}")
        print("Validation posterior [prediction rows, true-state columns]:")
        print(np.round(val["posterior"], 6))
        print(f"TEST BA={test['balanced_accuracy']:.4f}, "
              f"cost={test['expected_cost']:.2f}, VoI={test['voi']:.2f}")
