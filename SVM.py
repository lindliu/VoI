"""SDOF SVM + Bayes decision; run with D:\\Projects\\.venv\\Scripts\\python.exe SVM.py.

Use --classes 3 or 5 (default 3).
Use --decision score-based for logistic calibration instead of the default label-based rule.
Five-state priors and action costs come from cost_5class.json or --config.
Python counterpart of the MATLAB workflow; solver/decoding differences mean
the selected models and numbers need not exactly match MATLAB.
"""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GroupKFold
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


def train(X, y, family="RBF", wMD=1, wSD=8, classes=3):
    """Fit a weighted state classifier; return (model, training mean, std).

    Five states split MD into 1/2 and SD into 3/4. Share each group's extra
    weight to retain the original 48 candidates; balance each class separately.
    """
    if classes not in (3, 5):
        raise ValueError("classes must be 3 or 5")
    mu, sigma = X.mean(axis=0), X.std(axis=0, ddof=1)
    sigma[sigma < np.finfo(float).eps] = 1
    class_weights = np.array([1, wMD, wSD] if classes == 3 else [1, wMD, wMD, wSD, wSD])
    weights = class_weights[y] * len(y) / (classes * np.bincount(y, minlength=classes)[y])
    model = SVC(kernel={"Linear": "linear", "Poly2": "poly", "RBF": "rbf"}[family],
                C=3 if family == "Linear" else 1, degree=2, gamma=1, coef0=1)
    model.fit((X - mu) / sigma, y, sample_weight=weights)
    return model, mu, sigma


def predict(fitted, X):
    """Return predicted state IDs, using training-set scaling."""
    model, mu, sigma = fitted
    return model.predict((X - mu) / sigma)


def svm_scores(fitted, X):
    model, mu, sigma = fitted
    return model.decision_function((X - mu) / sigma)


def calibrated_posterior(cal_scores, cal_y, scores, prior):
    """Fit on unweighted calibration data, then replace its state frequencies by the engineering prior."""
    q = np.bincount(cal_y, minlength=len(prior)) / len(cal_y)
    if np.any(q == 0):
        raise ValueError("Each calibration fold must contain every state")
    calibrator = LogisticRegression(max_iter=1000).fit(cal_scores, cal_y)
    p = calibrator.predict_proba(scores) * (prior / q)
    return p / p.sum(axis=1, keepdims=True)


def posterior_cost(y_true, y_pred, prior=PRIOR, cost=COST, actions=None, alpha=0.5,
                   *, direct_actions=False):
    """Evaluate state labels or direct actions, with BA averaged over true states.

    For state predictions, learn the label-to-action mapping on validation
    and pass it as actions on test. Direct actions bypass this mapping and
    have state_ba=None. Both BA metrics use unsmoothed counts.
    """
    if direct_actions:
        if actions is not None:
            raise ValueError("Direct actions do not require a label-to-action mapping")
        actions = np.arange(cost.shape[0])
    outputs = cost.shape[0] if direct_actions else len(prior)
    M = np.zeros((len(prior), outputs), dtype=int)
    np.add.at(M, (y_true, y_pred), 1)
    likelihood = (M + alpha) / (M + alpha).sum(axis=1, keepdims=True)
    joint = prior[:, None] * likelihood  # P(true state, prediction)
    posterior = (joint / joint.sum(axis=0, keepdims=True)).T
    action_costs = posterior @ cost.T
    actions = action_costs.argmin(axis=1) if actions is None else np.asarray(actions)
    expected_cost = float(np.sum(joint * cost[actions, :].T))

    # Several predicted labels can lead to the same intervention.
    action_counts = np.zeros_like(cost.T, dtype=int)
    for label, action in enumerate(actions):
        action_counts[:, action] += M[:, label]
    totals = M.sum(axis=1)
    present = totals > 0
    state_ba = None if direct_actions else float(np.mean(np.diag(M)[present] / totals[present]))
    # Count every least-cost action, including ties and non-diagonal optima.
    optimal = (cost == cost.min(axis=0)).T
    action_hits = (action_counts * optimal).sum(axis=1)
    action_recall = action_hits / np.where(present, totals, np.nan)
    action_ba = float(action_recall[present].mean())
    correct = action_hits.sum() if direct_actions else np.trace(M)
    return dict(confusion=M, action_confusion=action_counts, likelihood=likelihood, posterior=posterior,
                action_costs=action_costs, actions=actions,
                expected_cost=expected_cost,
                voi=float(np.min(cost @ prior) - expected_cost),
                state_ba=state_ba, action_ba=action_ba, action_recall=action_recall,
                accuracy=float(correct / M.sum()),
                balanced_accuracy=action_ba if direct_actions else state_ba)  # legacy key


def score_cost(y_true, pred, posterior, prior, cost):
    """Keep the original SVM state metrics, but choose an action for each sample."""
    risks = posterior @ cost.T
    actions = risks.argmin(axis=1)
    decisions = posterior_cost(y_true, actions, prior, cost, direct_actions=True)
    return dict(confusion=confusion_matrix(y_true, pred, labels=np.arange(len(prior))),
                state_ba=balanced_accuracy_score(y_true, pred), accuracy=np.mean(y_true == pred),
                posterior=posterior, actions=actions,
                action_costs=risks, action_confusion=decisions["action_confusion"],
                action_ba=decisions["action_ba"], expected_cost=decisions["expected_cost"],
                voi=decisions["voi"])


def format_metrics(result):
    """Use the same BA labels and percentage scale for validation and test."""
    state = "N/A" if result["state_ba"] is None else f"{result['state_ba']:.2%}"
    return (f"BA_S={state}, BA_A={result['action_ba']:.2%}, "
            f"cost={result['expected_cost']:.2f}, VoI={result['voi']:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--classes", type=int, choices=(3, 5), default=3)
    parser.add_argument("--decision", choices=("label-based", "score-based"), default="label-based")
    parser.add_argument("--config", help="JSON with prior and action-by-state cost matrix")
    args = parser.parse_args()
    path, prior, cost = data_config(args.classes, args.config)
    data = load_data(path)
    Xtrain, ytrain = data["TRAIN"]
    Xval, yval = data["VALIDATION"]
    Xtest, ytest = data["TEST"]
    score_based = args.decision == "score-based"
    if score_based:
        meta = pd.read_csv(path, usecols=["split", "realization_id"])
        groups = meta.loc[meta.split.str.upper() == "VALIDATION", "realization_id"]
        folds = list(GroupKFold(4).split(Xval, yval, groups))
        print("Score-based decisions: logistic calibration with engineering prior correction.")
    print(f"States={len(prior)}, actions={cost.shape[0]}", flush=True)
    if args.classes == 5:
        print("Candidate weights: [1, wMD, wMD, wSD, wSD]; each class is frequency-balanced.", flush=True)
    candidates = []
    for config in product(("Linear", "Poly2", "RBF"), (1, 2, 4, 6), (1, 2, 4, 8)):
        fitted = train(Xtrain, ytrain, *config, classes=args.classes)
        pred = predict(fitted, Xval)
        if score_based:
            # Each validation realisation is scored by a calibrator fitted on the other folds.
            scores = svm_scores(fitted, Xval)
            p = np.empty((len(yval), len(prior)))
            for cal, hold in folds:
                p[hold] = calibrated_posterior(scores[cal], yval[cal], scores[hold], prior)
            val = score_cost(yval, pred, p, prior, cost)
            val["scores"] = scores
        else:
            val = posterior_cost(yval, pred, prior=prior, cost=cost)
        candidates.append((config, val))
        print(f"Candidate {len(candidates):2}/48 {config}: VAL {format_metrics(val)}", flush=True)

    selected = {
        "Traditional": max(candidates, key=lambda item: item[1]["state_ba"]),
        "VoI": min(candidates, key=lambda item: item[1]["expected_cost"]),
    }
    Xdev, ydev = np.concatenate([Xtrain, Xval]), np.concatenate([ytrain, yval])
    for name, (config, val) in selected.items():
        fitted = train(Xdev, ydev, *config, classes=args.classes)
        pred = predict(fitted, Xtest)
        if score_based:
            # Calibrate on the original held-out scores, never on labels from TEST.
            p = calibrated_posterior(val["scores"], yval, svm_scores(fitted, Xtest), prior)
            test = score_cost(ytest, pred, p, prior, cost)
            print(f"\n{name}: {config}; score-based decisions")
        else:
            test = posterior_cost(ytest, pred, prior=prior, cost=cost, actions=val["actions"])
            print(f"\n{name}: {config}; validation actions={val['actions']}")
            print("Validation posterior [prediction rows, true-state columns]:")
            print(np.round(val["posterior"], 6))
        print("TEST counts [true-state rows, predicted-state columns]:")
        print(test["confusion"])
        print("TEST counts [true-state rows, action columns]:")
        print(test["action_confusion"])
        print(f"TEST state accuracy={test['accuracy']:.2%}, {format_metrics(test)}")
