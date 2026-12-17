"""Small PyTorch MLP with cost, action-margin or policy-probability loss.

Reuse SVM.py's features, splits, prior, costs and alpha=0.5 reporting.
Run NN.py --loss action (default), --loss cost, or --loss prob.
Use --classes 3 or 5 (default 5), with optional priors/costs in --config.
All losses use prior-weighted sample means; Adam weight_decay sets regularization.
"""

import argparse
from copy import deepcopy
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from SVM import COST, PRIOR, data_config, format_metrics, load_data, posterior_cost


def train(X, y, lr=0.003, weight_decay=0.0, epochs=1000, validation=None,
          seed=42, prior=PRIOR, cost=COST, loss_type="cost", temperature=1.0):
    """Return (model, mean, std, selected_epoch); model stores its loss_type.

    cost: MSE negative-cost regression; action: regret-weighted squared hinge;
    prob: softmax policy's expected regret (not state posterior probabilities).
    """
    if loss_type not in ("cost", "action", "prob"):
        raise ValueError("loss_type must be 'cost', 'action', or 'prob'")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    torch.manual_seed(seed)
    mu, sigma = X.mean(axis=0), X.std(axis=0, ddof=1)
    sigma[sigma < np.finfo(float).eps] = 1
    Z = torch.tensor((X - mu) / sigma, dtype=torch.float32)
    targets = torch.tensor(-cost.T[y] / cost.max(), dtype=torch.float32)
    regret = torch.tensor((cost - cost.min(axis=0)).T[y], dtype=torch.float32)
    best = torch.tensor(cost.argmin(axis=0)[y], dtype=torch.long)
    evpi = float(np.min(cost @ prior) - cost.min(axis=0) @ prior)
    weight = torch.tensor(prior[y] / (np.bincount(y, minlength=len(prior))[y] / len(y)),
                          dtype=torch.float32)
    model = nn.Sequential(nn.Linear(X.shape[1], 32), nn.ReLU(),
                          nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, cost.shape[0]))
    model.loss_type = loss_type  # Training objective metadata; all outputs use argmax.
    # Cost regression starts at negative prior costs; action logits start at zero.
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    with torch.no_grad():
        if loss_type == "cost":
            model[-1].bias.copy_(torch.tensor(-(cost @ prior) / cost.max(), dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_value, best_epoch, best_state = float("inf"), epochs, None
    if validation is not None:
        Xval, yval = validation
        V = torch.tensor((Xval - mu) / sigma, dtype=torch.float32)

    for epoch in range(epochs + 1):
        if validation is not None and (epoch % 10 == 0 or epoch == epochs):
            model.eval()
            with torch.no_grad():
                scores = model(V)
                actions = scores.argmax(1).numpy()
            value = posterior_cost(yval, actions, prior=prior, cost=cost,
                                   direct_actions=True)["expected_cost"]
            if value < best_value:
                best_value, best_epoch = value, epoch
                best_state = deepcopy(model.state_dict())
        if epoch == epochs:
            break
        model.train()
        scores = model(Z)
        if loss_type == "cost":
            residual = scores - targets
            loss = (weight * residual.square().sum(dim=1)).mean()
        elif loss_type == "action":
            hinge = (1 + scores - scores.gather(1, best[:, None])).clamp_min(0)
            loss = (weight * (regret / cost.max() * hinge.square()).sum(dim=1)).mean()
        elif loss_type == "prob":  # prob: differentiate through the action probabilities.
            probabilities = (scores / temperature).softmax(dim=1)
            loss = (weight * (probabilities * regret / max(evpi, 1.0)).sum(dim=1)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    if best_state is not None:
        model.load_state_dict(best_state)
    return model.eval(), mu, sigma, best_epoch


def predict(fitted, X):
    """Return action IDs directly, without a second Bayes remapping."""
    model, mu, sigma, _ = fitted
    with torch.no_grad():
        scores = model(torch.tensor((X - mu) / sigma, dtype=torch.float32))
        return scores.argmax(1).numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--loss", choices=("action", "cost", "prob"), default="action")
    parser.add_argument("--classes", type=int, choices=(3, 5), default=5)
    parser.add_argument("--config", help="JSON with prior and action-by-state cost matrix")
    args = parser.parse_args()
    loss_type = args.loss
    path, prior, cost = data_config(args.classes, args.config)
    torch.set_num_threads(1)  # This small CPU network needs little parallelism.
    data = load_data(path)
    Xtrain, ytrain = data["TRAIN"]
    Xval, yval = data["VALIDATION"]
    Xtest, ytest = data["TEST"]
    candidates = []
    # Fixed small grid; TEST does not select settings or the training epoch.
    for lr, decay in product((0.001, 0.003), (0.0, 0.0001)):
        fitted = train(Xtrain, ytrain, lr, decay, validation=(Xval, yval), loss_type=loss_type,
                       prior=prior, cost=cost)
        val = posterior_cost(yval, predict(fitted, Xval), prior=prior, cost=cost, direct_actions=True)
        candidates.append(dict(lr=lr, weight_decay=decay, epochs=fitted[3],
                               validation_state_ba=val["state_ba"], validation_action_ba=val["action_ba"],
                               validation_cost=val["expected_cost"]))
        print(f"lr={lr:g}, decay={decay:g}, epoch={fitted[3]}: "
              f"VAL {format_metrics(val)}", flush=True)

    selected = min(candidates, key=lambda row: row["validation_cost"])
    fitted = train(np.concatenate([Xtrain, Xval]), np.concatenate([ytrain, yval]),
                   lr=selected["lr"], weight_decay=selected["weight_decay"],
                   epochs=selected["epochs"], loss_type=loss_type, prior=prior, cost=cost)
    test = posterior_cost(ytest, predict(fitted, Xtest), prior=prior, cost=cost, direct_actions=True)
    M = test["confusion"]
    raw_cost = float(np.sum(prior * np.sum(M * cost.T, axis=1) / M.sum(axis=1)))
    print(f"\nMLP {Xtrain.shape[1]}->32->32->{cost.shape[0]}, "
          f"states={len(prior)}, loss={loss_type}, seed=42")
    print(f"Selected lr={selected['lr']:g}, decay={selected['weight_decay']:g}, "
          f"epochs={selected['epochs']}")
    print("TEST counts [true-state rows, action columns]:\n", M)
    print(f"TEST action accuracy={test['accuracy']:.2%}, {format_metrics(test)}")
    print("TEST action recall by state:", test["action_recall"])
    print(f"TEST empirical cost (without smoothing)={raw_cost:.2f}")
    report = dict(architecture=[Xtrain.shape[1], 32, 32, cost.shape[0]], classes=args.classes,
                  prior=prior.tolist(), cost=cost.tolist(),
                  loss_type=loss_type, seed=42, max_epochs=1000,
                  candidates=candidates, selected=selected,
                  test_cost=test["expected_cost"], test_voi=test["voi"],
                  test_state_ba=test["state_ba"], test_action_ba=test["action_ba"],
                  test_accuracy=test["accuracy"], test_balanced_accuracy=test["action_ba"],
                  test_raw_cost=raw_cost, test_confusion=M.tolist())
    suffix = "_5class" if args.classes == 5 else ""
    output = Path(__file__).parent / "experiments" / "2026-11-03" / f"nn_{loss_type}{suffix}_results.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
