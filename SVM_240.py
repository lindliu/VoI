"""Reproduce the 240-SVM study. Run python SVM_240.py [--classes 3|5]."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from SVM import data_config, load_data, posterior_cost, score_cost, format_metrics


GRID = list(product(("Linear", "Poly2", "RBF"), (0.1, 1, 3, 10, 100),
                    (1, 2, 4, 6), (1, 2, 4, 8)))


def dataset(k):
    path, prior, cost = data_config(k)
    data = load_data(path)
    meta = pd.read_csv(path, usecols=["split", "realization_id"])
    groups = {s: meta.loc[meta.split.str.upper() == s, "realization_id"].to_numpy()
              for s in data}
    return data, groups, prior, cost


def pair_key(config, i, j, k):
    family, C, m, d = config
    b = (1, m, d) if k == 3 else (1, m, m, d, d)
    return family, C, i, j, b[i], b[j]


def score_grid(train, Xeval, k, configs, jobs):
    """Train each distinct one-vs-one problem once, sharing it across configs."""
    X, y = train
    mu, sd = X.mean(0), X.std(0, ddof=1)
    sd[sd < np.finfo(float).eps] = 1
    X, Xeval = (X - mu) / sd, (Xeval - mu) / sd
    counts = np.bincount(y, minlength=k)
    pairs = list(combinations(range(k), 2))
    keys = {c: [pair_key(c, i, j, k) for i, j in pairs] for c in configs}

    def fit(key):
        family, C, i, j, bi, bj = key
        mask = (y == i) | (y == j)
        yi = y[mask]
        # Frequencies refer to the full fitting set, before restricting to the pair.
        w = np.where(yi == i, bi, bj) * len(y) / (k * counts[yi])
        model = SVC(kernel={"Linear": "linear", "Poly2": "poly", "RBF": "rbf"}[family],
                    C=C, degree=2, gamma=1, coef0=1, cache_size=100)
        model.fit(X[mask], yi, sample_weight=w)
        # Positive OVO margins favour the first class, unlike binary SVC.
        return -model.decision_function(Xeval)

    tasks = set(key for row in keys.values() for key in row)
    # Start expensive pairs early to keep the workers busy.
    order = sorted(tasks, key=lambda a: (a[1], counts[a[2]] + counts[a[3]]), reverse=True)
    margins = {}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        work = {pool.submit(fit, key): key for key in order}
        for done, future in enumerate(as_completed(work), 1):
            margins[work[future]] = future.result()
            if done % 100 == 0 or done == len(work):
                print(f"K={k} fitted {done}/{len(work)} distinct pairs", flush=True)
    for c in configs:
        yield c, np.column_stack([margins[key] for key in keys[c]])


def vote(scores, k):
    votes = np.zeros((len(scores), k), dtype=int)
    for col, (i, j) in enumerate(combinations(range(k), 2)):
        votes[:, i] += scores[:, col] > 0
        votes[:, j] += scores[:, col] <= 0
    return votes.argmax(1)


def fit_platt(scores, y, k):
    """Unweighted sigmoid per pair with Platt's smoothed targets."""
    params = []
    for col, (i, j) in enumerate(combinations(range(k), 2)):
        mask = (y == i) | (y == j)
        pos = y[mask] == i
        n1, n0 = pos.sum(), (~pos).sum()
        if min(n1, n0) == 0:
            raise ValueError(f"Missing class in calibration pair {i}, {j}")
        target = np.where(pos, (n1 + 1) / (n1 + 2), 1 / (n0 + 2))
        f = scores[mask, col]

        def loss(ab):
            z = ab[0] * f + ab[1]
            err = expit(z) - target
            return np.sum(np.logaddexp(0, z) - target*z), np.array([err @ f, err.sum()])

        result = minimize(loss, [0, np.log((n1 + 1) / (n0 + 1))], jac=True,
                          method="L-BFGS-B", options={"ftol": 1e-12})
        if not result.success:
            raise RuntimeError(result.message)
        params.append(result.x)
    return np.array(params)


def couple(pair_probs, k):
    """Wu, Lin & Weng (2004), method 2, Eq. (23). Enforce sum(p)=1."""
    n = len(pair_probs)
    system = np.zeros((n, k+1, k+1))
    system[:, k, :k] = system[:, :k, k] = 1
    for col, (i, j) in enumerate(combinations(range(k), 2)):
        r = pair_probs[:, col].clip(1e-7, 1-1e-7)
        # Minimise the sum of ((1-r_ij)*p_i - r_ij*p_j)^2.
        system[:, i, i] += (1-r)**2
        system[:, j, j] += r**2
        system[:, i, j] = system[:, j, i] = -r*(1-r)
    rhs = np.zeros((n, k+1, 1))
    rhs[:, k, 0] = 1
    return np.linalg.solve(system, rhs)[:, :k, 0]


def posterior(scores, params, prior, q):
    a, b = params.T
    p = couple(expit(scores*a + b), len(prior)) * (prior / q)
    return p / p.sum(axis=1, keepdims=True)


def validate(scores, y, folds, prior, cost):
    k = len(prior)
    labels = vote(scores, k)
    lab = posterior_cost(y, labels, prior, cost)
    prob = np.empty((len(y), k))
    for cal, hold in folds:
        params = fit_platt(scores[cal], y[cal], k)
        q = np.bincount(y[cal], minlength=k) / len(cal)
        prob[hold] = posterior(scores[hold], params, prior, q)
    return lab, score_cost(y, labels, prob, prior, cost)


def evaluate(val_scores, yval, test_scores, ytest, prior, cost):
    """Freeze the label mapping and sigmoid parameters at their validation fits."""
    k = len(prior)
    mapping = posterior_cost(yval, vote(val_scores, k), prior, cost)["actions"]
    params = fit_platt(val_scores, yval, k)
    q = np.bincount(yval, minlength=k) / len(yval)
    pred = vote(test_scores, k)
    prob = posterior(test_scores, params, prior, q)
    lab = posterior_cost(ytest, pred, prior, cost, actions=mapping)
    return lab, score_cost(ytest, pred, prob, prior, cost)


def select(margins, y, groups, prior, cost):
    """Rank the same candidates three ways using validation data only."""
    folds = list(LeaveOneGroupOut().split(groups, y, groups))
    rows = []
    for config, scores in margins.items():
        lab, post = validate(scores, y, folds, prior, cost)
        rows.append((*config, lab["state_ba"], lab["voi"], post["voi"]))
        if len(rows) % 40 == 0:
            print(f"K={len(prior)} validated {len(rows)}/{len(margins)}", flush=True)
    criteria = ("BA", "Label VoI", "Posterior VoI")
    frame = pd.DataFrame(rows, columns=["kernel", "C", "bM", "bS", *criteria])
    configs = list(margins)
    selected = {}
    for criterion in criteria:
        idx = frame[criterion].idxmax()
        selected[criterion] = configs[idx]
        rank = 1 + (frame["Label VoI"] > frame.at[idx, "Label VoI"]).sum()
        print(f"{criterion}: {configs[idx]} VAL BA={rows[idx][4]:.2%}, "
              f"label VoI={rows[idx][5]:.2f} (rank {rank}), posterior VoI={rows[idx][6]:.2f}")
    return selected, frame


def paired_savings(results, groups, y, prior, cost, seed=42):
    """Bootstrap whole test realisations, sharing draws across all rules."""
    ids, group = np.unique(groups, return_inverse=True)
    n = len(ids)
    draws = np.random.default_rng(seed).multinomial(n, np.full(n, 1/n), size=20_000)
    risks = {}
    for key, (outputs, mapping) in results.items():
        counts = np.zeros((n, len(prior), len(mapping)))
        np.add.at(counts, (group, y, outputs), 1)
        # Smooth label counts before mapping, or action counts for direct decisions.
        M = np.einsum("bg,gsa->bsa", draws, counts) + 0.5
        M /= M.sum(axis=2, keepdims=True)
        risks[key] = np.einsum("bsa,s,as->b", M, prior, cost[mapping])
    for first, second in [(("BA", "Label"), ("Label VoI", "Label")),
                          (("BA", "Label"), ("BA", "Posterior")),
                          (("BA", "Posterior"), ("Posterior VoI", "Posterior"))]:
        lo, hi = np.percentile(risks[first] - risks[second], [2.5, 97.5])
        print(f"Paired saving {first} -> {second}: 95% interval [{lo:.2f}, {hi:.2f}]")


def test_selected(selected, val, test, yval, ytest, groups, prior, cost):
    results, rows = {}, []
    for criterion, config in selected.items():
        lab, post = evaluate(val[config], yval, test[config], ytest, prior, cost)
        results[criterion, "Label"] = vote(test[config], len(prior)), lab["actions"]
        results[criterion, "Posterior"] = post["actions"], np.arange(len(cost))
        for rule, metrics in [("Label", lab), ("Posterior", post)]:
            print(f"{criterion:13} {rule:9} TEST {format_metrics(metrics)}")
            rows.append((criterion, rule, *config, metrics["state_ba"], metrics["action_ba"],
                         metrics["expected_cost"], metrics["voi"]))
    paired_savings(results, groups, ytest, prior, cost)
    return pd.DataFrame(rows, columns=["selection", "rule", "kernel", "C", "bM", "bS",
                                       "BA_S", "BA_A", "R", "delta_R"])


def run(k, jobs, output=None):
    data, groups, prior, cost = dataset(k)
    train = data["TRAIN"]
    Xval, yval = data["VALIDATION"]
    Xtest, ytest = data["TEST"]
    print(f"K={k}: {len(GRID)} candidates, {len(np.unique(groups['VALIDATION']))} validation groups")
    val = dict(score_grid(train, Xval, k, GRID, jobs))
    selected, validation = select(val, yval, groups["VALIDATION"], prior, cost)
    dev = (np.vstack([train[0], Xval]), np.r_[train[1], yval])
    test = dict(score_grid(dev, Xtest, k, list(dict.fromkeys(selected.values())), jobs))
    table = test_selected(selected, val, test, yval, ytest, groups["TEST"], prior, cost)
    if output:
        output.mkdir(parents=True, exist_ok=True)
        validation.to_csv(output / f"validation_{k}.csv", index=False)
        table.to_csv(output / f"test_{k}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classes", type=int, choices=(3, 5), help="Default: run both scenarios")
    parser.add_argument("--jobs", type=int, default=6, help="Concurrent binary SVM fits")
    parser.add_argument("--output", type=Path, help="Optional directory for validation and test CSVs")
    args = parser.parse_args()
    with threadpool_limits(1):
        for k in ([args.classes] if args.classes else [3, 5]):
            run(k, args.jobs, args.output)
