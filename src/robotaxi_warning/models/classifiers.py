"""Supervised baselines: gradient-boosted trees, logistic regression and a recurrent classifier."""

import copy
import os

import lightgbm as lgb
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from torch import nn

from ..features import history, training_moments
from ..workspace import Split

INVERSE_REGULARISATION = (1e-4, 1e-3)
CLIP = 8.0  # standard deviations
VALIDATE_EVERY = 250
EVALUATION_BATCH = 2048


def fit_trees(x, y, weights, x_val, y_val, seed: int) -> lgb.Booster:
    """Gradient-boosted trees, stopped early on validation average precision."""
    parameters = {
        "objective": "binary",
        "metric": "average_precision",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 100,
        "feature_fraction": 0.3,
        "bagging_fraction": 0.7,
        "bagging_freq": 1,
        "lambda_l2": 5.0,
        "seed": seed,
        "num_threads": os.cpu_count(),
        "verbose": -1,
    }
    return lgb.train(
        parameters,
        lgb.Dataset(x, y, weight=weights),
        num_boost_round=800,
        valid_sets=[lgb.Dataset(x_val, y_val)],
        callbacks=[lgb.early_stopping(80, verbose=False)],
    )


class ScaledLogisticRegression:
    """Logistic regression on standardised, clipped inputs; regularisation chosen on validation."""

    def __init__(self, x, y, weights, x_val, y_val):
        self.scaler = StandardScaler().fit(x)
        scaled, scaled_val = self._scale(x), self._scale(x_val)
        candidates = [
            LogisticRegression(C=c, max_iter=300).fit(scaled, y, weights) for c in INVERSE_REGULARISATION
        ]
        self.model = max(
            candidates, key=lambda m: average_precision_score(y_val, m.decision_function(scaled_val))
        )

    def _scale(self, x):
        return np.clip(self.scaler.transform(x), -CLIP, CLIP)

    def predict(self, x) -> np.ndarray:
        return self.model.decision_function(self._scale(x))


class RecurrentClassifier(nn.Module):
    """A GRU over the 40 s history, trained on labels only."""

    def __init__(self, n_inputs: int):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n_inputs, 256), nn.SiLU(), nn.Linear(256, 128), nn.SiLU())
        self.gru = nn.GRU(128, 192, batch_first=True)
        self.output = nn.Linear(192, 1)

    def forward(self, x):
        _, last = self.gru(self.encoder(x))
        return self.output(last[0])[:, 0]

    @torch.no_grad()
    def score(self, split: Split, with_fleet: bool) -> np.ndarray:
        rows = split.moments.row
        batches = [rows[i : i + EVALUATION_BATCH] for i in range(0, len(rows), EVALUATION_BATCH)]
        return np.concatenate(
            [self(torch.from_numpy(history(split, b, with_fleet))).numpy() for b in batches]
        )


def train_recurrent_classifier(
    train: Split,
    val: Split,
    seed: int,
    steps: int,
    with_fleet: bool,
    n_label_runs: int | None = None,
    batch: int = 256,
) -> RecurrentClassifier:
    """Train on batches with one quarter positives, and keep the best validation checkpoint."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    moments, _ = training_moments(train, n_label_runs)
    labels = torch.tensor(moments.label, dtype=torch.float32)
    positive, negative = np.where(moments.label == 1)[0], np.where(moments.label == 0)[0]

    model = RecurrentClassifier(history(train, moments.row[:1], with_fleet).shape[-1])
    optimiser = torch.optim.AdamW(model.parameters(), 5e-4, weight_decay=1e-2)
    best_precision, best_state = -1.0, None
    for step in range(1, steps + 1):
        chosen = np.r_[rng.choice(positive, batch // 4), rng.choice(negative, batch - batch // 4)]
        logits = model(torch.from_numpy(history(train, moments.row[chosen], with_fleet)))
        loss = nn.functional.binary_cross_entropy_with_logits(logits, labels[chosen])
        optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        if step % VALIDATE_EVERY == 0:
            precision = average_precision_score(val.moments.label, model.score(val, with_fleet))
            if precision > best_precision:
                best_precision, best_state = precision, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    print(f"recurrent classifier, seed {seed}: validation AP {best_precision:.4f}", flush=True)
    return model
