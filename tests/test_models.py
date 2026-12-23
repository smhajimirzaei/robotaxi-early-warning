import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

from robotaxi_warning.config import FLEET_DIM, OWN_DIM, ROUTE_DIM
from robotaxi_warning.features import history, tabular_features, training_moments
from robotaxi_warning.models import fleet_world_model, own_world_model
from robotaxi_warning.models.classifiers import fit_trees, train_recurrent_classifier
from robotaxi_warning.models.latent import Gaussian, kl_divergence
from robotaxi_warning.workspace import Split

N_TRIPS, TRIP = 4, 400


@pytest.fixture(scope="module")
def split(tmp_path_factory):
    """Random inputs with the real layout: four trips of 400 s."""
    rng = np.random.default_rng(0)
    directory = tmp_path_factory.mktemp("split")
    n = N_TRIPS * TRIP
    row = np.concatenate([np.arange(40, TRIP - 150, 5) + TRIP * trip for trip in range(N_TRIPS)])
    label = rng.random(len(row)) < 0.2
    zeros = np.zeros(len(row))
    np.save(directory / "own.npy", rng.normal(size=(n, OWN_DIM)).astype(np.float16))
    np.save(directory / "look_ahead.npy", rng.random((n, ROUTE_DIM + FLEET_DIM)).astype(np.float16))
    np.save(directory / "distance.npy", np.tile(np.arange(TRIP) * 8.0, N_TRIPS).astype(np.float32))
    np.save(directory / "trip_lengths.npy", np.full(N_TRIPS, TRIP))
    np.save(directory / "moments.npy", np.c_[row, label, row // TRIP, zeros, row % TRIP, zeros + 9999])
    return Split(directory)


def test_history_ends_at_the_scored_moment(split):
    rows = split.moments.row[:3]
    x = history(split, rows, with_fleet=True)
    assert x.shape == (3, 40, OWN_DIM + FLEET_DIM)
    np.testing.assert_array_equal(x[:, -1, :OWN_DIM], split.own[rows].astype(np.float32))


@pytest.mark.parametrize(
    ("view", "n_look_ahead"),
    [("own", 0), ("fleet", 60), ("route", 36), ("route_with_parked", 48)],
)
def test_tabular_features(split, view, n_look_ahead):
    x = tabular_features(split, split.moments.row[:5], view)
    assert x.shape == (5, 4 * OWN_DIM + 2 * n_look_ahead)


def test_few_label_runs_are_the_first_runs(split):
    moments, weights = training_moments(split, n_label_runs=2)
    assert set(moments.run) == {0, 1}
    assert len(weights) == len(moments)


def test_kl_divergence_is_zero_only_for_equal_distributions():
    p = Gaussian(torch.zeros(1, 3), torch.ones(1, 3))
    assert kl_divergence(p, p).item() == 0
    assert kl_divergence(Gaussian(torch.ones(1, 3), torch.ones(1, 3)), p).item() == pytest.approx(1.5)


def test_own_world_model_trains_and_imagines(split):
    model = own_world_model.train_own_world_model(split, seed=0, steps=2, batch=4)
    latent, futures = own_world_model.imagine_futures(model, split, split.moments.row[:5])
    assert latent.shape == (5, model.n_hidden + model.n_latent)
    assert np.isfinite(futures).all()
    assert ((futures[:, 0] >= 0) & (futures[:, 0] <= 1)).all()


def test_fleet_world_model_trains_and_imagines(split):
    model = fleet_world_model.train_fleet_world_model(split, split, seed=0, steps=2, batch=4)
    latent, futures = fleet_world_model.imagine_futures(model, split, split.moments.row[:5])
    assert latent.shape == (5, model.n_hidden + model.n_latent)
    assert np.isfinite(futures).all()
    stuck = futures[:, fleet_world_model.ANY_STUCK_EVENT]
    assert ((stuck >= 0) & (stuck <= 1)).all()


def test_steps_after_the_end_of_a_trip_are_masked(split):
    rows, ends = np.array([350]), np.array([TRIP])
    _, _, valid = fleet_world_model.sequences(split, rows, 24, ends)
    context, future = valid[0, :8], valid[0, 8:]
    assert context.all()
    assert future.tolist() == [True] * 9 + [False] * 15


def test_progress_tokens_match_distance(split):
    _, tokens, _ = fleet_world_model.sequences(split, np.array([100]), 2)
    # 8 m/s for 5 s is 40 m, which falls in the bin that ends at 40 m.
    assert (fleet_world_model.PROGRESS_VALUES[tokens] == 37.5).all()


def test_trees_learn_a_simple_signal():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 5))
    y = (x[:, 0] > 1).astype(float)
    trees = fit_trees(x[:1000], y[:1000], np.ones(1000), x[1000:], y[1000:], seed=0)
    assert roc_auc_score(y[1000:], trees.predict(x[1000:])) > 0.95


def test_recurrent_classifier_scores_every_moment(split):
    model = train_recurrent_classifier(split, split, seed=0, steps=250, with_fleet=True, batch=8)
    assert model.score(split, with_fleet=True).shape == (len(split.moments),)
