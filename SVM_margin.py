"""Three cost-sensitive action models; reuse SVM.py's data and reporting.

Scores represent ACTIONS (class IDs for the five-class classification option).
For state s, a*(s)=argmin_a COST[a,s], and regret D[a,s]=COST[a,s]-min COST[:,s].
train_action() loss = ||W||^2/2 + C * sum_i (prior[s_i]/q[s_i]) *
       sum_a (D[a,s_i]/cost_scale) * max(0, 1+f_a(x_i)-f_a*(s_i)(x_i))^2.
q is the training-state frequency. This is a convex cost-sensitive surrogate,
not the exact discrete decision cost. C controls regularization, not fees.

train_cost() fits prior-weighted action costs.
Its returned scores are negative normalized costs, compatible with predict().
train_prob() learns a softmax action policy from expected regret.
All three methods use standardised linear features by default. Pass --kernel rbf
to use the same Nyström RBF feature map with any of the three losses.
Use --classes 3 or 5 (default 5).
"""

import argparse

import numpy as np
from scipy.optimize import minimize
from sklearn.kernel_approximation import Nystroem

from SVM import COST, PRIOR, data_config, format_metrics, load_data, posterior_cost


def _fit_features(X, kernel, gamma, n_components):
    """Fit scaling and the optional Nyström map on the supplied training set."""
    if kernel not in ("linear", "rbf"):
        raise ValueError("kernel must be 'linear' or 'rbf'")
    mu, sigma = X.mean(axis=0), X.std(axis=0, ddof=1)
    sigma[sigma < np.finfo(float).eps] = 1
    Z = (X - mu) / sigma
    if kernel == "linear":
        return Z, mu, sigma, None

    feature_map = Nystroem(kernel="rbf", gamma=gamma,
                          n_components=min(n_components, len(X)), random_state=42)
    Z = feature_map.fit_transform(Z)
    feature_mu, feature_sigma = Z.mean(axis=0), Z.std(axis=0, ddof=1)
    feature_sigma[feature_sigma < np.finfo(float).eps] = 1
    Z = (Z - feature_mu) / feature_sigma
    return Z, mu, sigma, (feature_map, feature_mu, feature_sigma)


def _fitted_model(result, d, k, mu, sigma, rbf):
    """Return weights, bias, input scaling and (for RBF) the fitted map."""
    if not result.success:
        raise RuntimeError(result.message)
    W, b = result.x[:k*d].reshape(d, k), result.x[k*d:]
    if rbf is None:
        return W, b, mu, sigma
    # Fold RBF feature standardisation into the coefficients for predict().
    feature_map, feature_mu, feature_sigma = rbf
    W = W / feature_sigma[:, None]
    return W, b - feature_mu @ W, mu, sigma, feature_map


def train_action(X, y, C=1.0, prior=PRIOR, cost=COST, *, kernel="linear",
                 gamma=0.3, n_components=256):
    """Fit action scores with a regret-weighted squared hinge loss."""
    Z, mu, sigma, rbf = _fit_features(X, kernel, gamma, n_components)
    n, d = Z.shape
    k = cost.shape[0]
    best = cost.argmin(axis=0)[y]  # cheapest action if the true state is known
    regret = (cost - cost.min(axis=0)).T[y] / cost.max()
    weight = prior[y]  / (np.bincount(y, minlength=len(prior))[y] / n)
    penalty = C * weight[:, None] * regret

    def objective(params):
        W, b = params[:k*d].reshape(d, k), params[k*d:]
        scores = Z @ W + b
        hinge = np.maximum(0, 1 + scores - scores[np.arange(n), best, None])
        value = 0.5 * np.sum(W * W) + np.sum(penalty * hinge**2)
        grad_scores = 2 * penalty * hinge
        grad_scores[np.arange(n), best] -= grad_scores.sum(axis=1)
        grad = np.r_[(W + Z.T @ grad_scores).ravel(), grad_scores.sum(axis=0)]
        return value, grad

    # Correlated RBF features can require more iterations at large C.
    result = minimize(objective, np.zeros(k*d + k), jac=True, method="L-BFGS-B",
                      options={"maxiter": 15000 if rbf is not None else 2000,
                               "ftol": 1e-12, "gtol": 1e-7})
    return _fitted_model(result, d, k, mu, sigma, rbf)


def train_cost(X, y, C=1.0, prior=PRIOR, cost=COST, gamma=0.3, n_components=256,
               *, kernel="linear"):
    """Fit negative action costs by prior-weighted least squares."""
    Z, mu, sigma, rbf = _fit_features(X, kernel, gamma, n_components)
    n, d = Z.shape
    k = cost.shape[0]
    targets = -cost.T[y] / max(1.0, np.abs(cost).max())
    weight = prior[y] / (np.bincount(y, minlength=len(prior))[y] / n)
    penalty = (C / (2 * n)) * weight[:, None]

    # The MSE is quadratic: its Hessian is constant, with no bias penalty.
    design = np.column_stack([Z, np.ones(n)])
    curvature = (C / n) * (design.T @ (weight[:, None] * design))
    curvature[np.arange(d), np.arange(d)] += 1
    hessian = np.kron(curvature, np.eye(k))

    def objective(params):
        W, b = params[:k*d].reshape(d, k), params[k*d:]
        scores = Z @ W + b
        residual = scores - targets
        value = 0.5 * np.sum(W * W) + np.sum(penalty * residual**2)
        grad_scores = 2 * penalty * residual
        grad = np.r_[(W + Z.T @ grad_scores).ravel(), grad_scores.sum(axis=0)]
        return value, grad

    result = minimize(objective, np.zeros(k*d + k), jac=True,
                      hess=lambda params: hessian, method="trust-exact",
                      options={"maxiter": 100, "gtol": 1e-8})
    return _fitted_model(result, d, k, mu, sigma, rbf)


def train_prob(X, y, C=1.0, prior=PRIOR, cost=COST, temperature=1.0, *,
               kernel="linear", gamma=0.3, n_components=256):
    """Fit a softmax action policy using true action costs.

    Minimize ||W||^2/2 + C * mean((prior[y]/q[y]) * E_action[regret/K]).
    Subtracting each state's minimum cost leaves the policy gradient unchanged.
    K=max(EVPI, 1) scales the decision benefit instead of the largest rare loss;
    the old max(cost) scale made regularization dominate for C <= 100.
    This nonconvex mean loss uses its own validation grid, up to C=10000.
    """
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    Z, mu, sigma, rbf = _fit_features(X, kernel, gamma, n_components)
    n, d = Z.shape
    k = cost.shape[0]
    minimum_cost = cost.min(axis=0)
    evpi = np.min(cost @ prior) - minimum_cost @ prior
    costs = (cost - minimum_cost).T[y] / max(float(evpi), 1.0)
    weight = prior[y] / (np.bincount(y, minlength=len(prior))[y] / n)

    def objective(params):
        W, b = params[:k*d].reshape(d, k), params[k*d:]
        scores = (Z @ W + b) / temperature
        scores -= scores.max(axis=1, keepdims=True)
        probabilities = np.exp(scores)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        expected_cost = np.sum(probabilities * costs, axis=1)
        value = 0.5 * np.sum(W * W) + C * np.mean(weight * expected_cost)
        grad_scores = ((C / (n * temperature)) * weight[:, None]
                       * probabilities * (costs - expected_cost[:, None]))
        grad = np.r_[(W + Z.T @ grad_scores).ravel(), grad_scores.sum(axis=0)]
        return value, grad

    result = minimize(objective, np.zeros(k*d + k), jac=True, method="L-BFGS-B",
                      options={"maxiter": 15000 if rbf is not None else 2000,
                               "ftol": 1e-12, "gtol": 1e-7})
    return _fitted_model(result, d, k, mu, sigma, rbf)


def predict(fitted, X):
    """Return action/class IDs directly, without a second Bayes remapping."""
    W, b, mu, sigma = fitted[:4]
    Z = (X - mu) / sigma
    if len(fitted) == 5:
        Z = fitted[4].transform(Z)
    return (Z @ W + b).argmax(axis=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--classes", type=int, choices=(3, 5), default=5)
    parser.add_argument("--config", help="JSON with prior and action-by-state cost matrix")
    parser.add_argument("--method", choices=("action", "cost", "prob"), default="action")
    parser.add_argument("--kernel", choices=("linear", "rbf"), default="linear",
                        help="Feature map for action, cost or prob (default: linear)")
    args = parser.parse_args()
    path, prior, cost = data_config(args.classes, args.config)
    actions = np.arange(cost.shape[0])
    data = load_data(path)
    Xtrain, ytrain = data["TRAIN"]
    Xval, yval = data["VALIDATION"]
    Xtest, ytest = data["TEST"]

    trainer = {"action": train_action, "cost": train_cost, "prob": train_prob}[args.method]
    train_options = dict(prior=prior, cost=cost, kernel=args.kernel)
    margin_grid = (0.1, 1, 10, 100)
    grids = {train_action: margin_grid,
             train_cost: margin_grid if args.kernel == "linear" else (10, 1000, 100000),
             train_prob: (0.1, 1, 10, 100, 1000, 10000)}
    candidates = []
    print(f"States={len(prior)}, actions={len(actions)}, kernel={args.kernel}")
    for C in grids[trainer]:
        val = posterior_cost(yval, predict(trainer(Xtrain, ytrain, C, **train_options), Xval),
                             prior=prior, cost=cost, direct_actions=True)
        candidates.append((C, val))
        print(f"C={C:g}: VAL {format_metrics(val)}", flush=True)

    C, val = min(candidates, key=lambda item: item[1]["expected_cost"])
    fitted = trainer(np.concatenate([Xtrain, Xval]), np.concatenate([ytrain, yval]), C,
                     **train_options)
    test = posterior_cost(ytest, predict(fitted, Xtest), prior=prior, cost=cost, direct_actions=True)
    print(f"\n{trainer.__name__}: C={C:g}; direct outputs={actions}")
    print("TEST counts [true-state rows, action columns]:")
    print(test["confusion"])
    M = test["confusion"]
    print(f"TEST action accuracy={test['accuracy']:.2%}, {format_metrics(test)}")
    print("TEST action recall by state:", test["action_recall"])
    raw_cost = float(np.sum(prior * np.sum(M * cost.T, axis=1) / M.sum(axis=1)))
    print(f"TEST empirical cost (without smoothing)={raw_cost:.2f}, "
          f"VoI={np.min(cost @ prior) - raw_cost:.2f}")
