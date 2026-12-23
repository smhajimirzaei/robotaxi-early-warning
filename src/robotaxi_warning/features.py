"""Model inputs built from the per-second arrays. Every method sees the same 40 s of history."""

import numpy as np

from .config import FLEET_COLUMNS, HISTORY, ROUTE_COLUMNS, ROUTE_COLUMNS_NO_PARKED
from .workspace import Moments, Split

MAX_TRAINING_NEGATIVES = 150_000
BATCH = 4096

LOOK_AHEAD_COLUMNS = {
    "fleet": FLEET_COLUMNS,
    "route": ROUTE_COLUMNS_NO_PARKED,
    "route_with_parked": ROUTE_COLUMNS,
}


def training_moments(split: Split, n_label_runs: int | None = None) -> tuple[Moments, np.ndarray]:
    """All positive moments and a fixed sample of negatives, with weights that undo the sampling."""
    moments = split.moments
    if n_label_runs is not None:
        moments = moments[moments.run < n_label_runs]
    positive = np.where(moments.label == 1)[0]
    negative = np.where(moments.label == 0)[0]
    n_kept = min(len(negative), MAX_TRAINING_NEGATIVES)
    kept = negative[np.random.default_rng(0).choice(len(negative), n_kept, replace=False)]
    weights = np.r_[np.ones(len(positive)), np.full(n_kept, len(negative) / n_kept)]
    return moments[np.r_[positive, kept]], weights


def history(split: Split, rows: np.ndarray, with_fleet: bool = False) -> np.ndarray:
    """Inputs of the last 40 s, shape (moments, seconds, features)."""
    window = rows[:, None] + np.arange(-HISTORY + 1, 1)
    own = np.asarray(split.own[window], np.float32)
    if not with_fleet:
        return own
    fleet = np.asarray(split.look_ahead[window.ravel()][:, FLEET_COLUMNS], np.float32)
    return np.concatenate([own, fleet.reshape(*window.shape, -1)], axis=-1)


def own_summary(split: Split, rows: np.ndarray) -> np.ndarray:
    """Own sensors now, their 10 s and 40 s means, and their change over 10 s."""
    parts = []
    for start in range(0, len(rows), BATCH):
        x = history(split, rows[start : start + BATCH])
        now = x[:, -1]
        parts.append(np.concatenate([now, x[:, -10:].mean(1), x.mean(1), now - x[:, -11]], axis=1))
    return np.concatenate(parts)


def look_ahead_summary(split: Split, rows: np.ndarray, columns: list[int]) -> np.ndarray:
    """Look-ahead features now and their 10 s mean."""
    recent = [np.asarray(split.look_ahead[rows - lag], np.float32)[:, columns] for lag in range(10)]
    return np.concatenate([recent[0], np.mean(recent, axis=0)], axis=1)


def tabular_features(split: Split, rows: np.ndarray, view: str = "own") -> np.ndarray:
    """Inputs for trees and logistic regression: own sensors, plus a look-ahead view if named."""
    own = own_summary(split, rows)
    if view == "own":
        return own
    return np.c_[own, look_ahead_summary(split, rows, LOOK_AHEAD_COLUMNS[view])]
