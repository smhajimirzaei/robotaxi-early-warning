"""The two experiments: train every method and save its scores.

Scores are saved as ``scores/<experiment>/<method>/<split>_seed<seed>.npy``. Method names:

======================  ==========================================================
trees, logreg, gru      supervised baselines
world_model             trees on the world model's latent state and imagined futures
world_model_latent      trees on the latent state only
trees_plus_imagined     trees on the raw inputs and the imagined futures
trees_plus_world_model  trees on the raw inputs, latent state and imagined futures
world_model_no_labels   ranking by the imagined futures alone
======================  ==========================================================
"""

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from .config import FLEET_CHANNELS, FLEET_COLUMNS, N_SEGMENTS
from .features import tabular_features, training_moments
from .models import fleet_world_model, own_world_model
from .models.classifiers import ScaledLogisticRegression, fit_trees, train_recurrent_classifier
from .workspace import Moments, Workspace

OWN_SPLITS = ("val", "test_own", "test_own_seen_towns")
FLEET_SPLITS = ("val", "test_fleet")


class Experiment:
    """Shared steps: load moments, fit scorers on given features, save scores."""

    def __init__(self, workspace: Workspace, splits: tuple[str, ...]):
        self.workspace = workspace
        self.seeds = workspace.settings.seeds
        self.splits = splits
        self.train = workspace.split("train")

    def rows(self, train_moments: Moments) -> dict[str, np.ndarray]:
        rows = {name: self.workspace.split(name).moments.row for name in self.splits}
        return {"train": train_moments.row, **rows}

    def tabular(self, train_moments: Moments, view: str) -> dict[str, np.ndarray]:
        return {
            name: tabular_features(self.workspace.split(name), rows, view)
            for name, rows in self.rows(train_moments).items()
        }

    def score_with_trees(self, method: str, features, moments: Moments, weights, seed: int):
        labels = self.workspace.split("val").moments.label
        model = fit_trees(features["train"], moments.label, weights, features["val"], labels, seed)
        for name in self.splits:
            self.workspace.save_scores(method, name, seed, model.predict(features[name], raw_score=True))
        self._report(method, seed)

    def score_with_logistic_regression(self, method: str, features, moments: Moments, weights):
        labels = self.workspace.split("val").moments.label
        model = ScaledLogisticRegression(features["train"], moments.label, weights, features["val"], labels)
        for name in self.splits:
            self.workspace.save_scores(method, name, 0, model.predict(features[name]))
        self._report(method, 0)

    def score_with_recurrent_classifier(
        self, method: str, seed: int, with_fleet: bool, n_label_runs: int | None = None
    ):
        model = train_recurrent_classifier(
            self.train,
            self.workspace.split("val"),
            seed,
            self.workspace.settings.classifier_steps,
            with_fleet,
            n_label_runs,
        )
        for name in self.splits:
            self.workspace.save_scores(
                method, name, seed, model.score(self.workspace.split(name), with_fleet)
            )

    def imagination(self, model: str, seed: int) -> dict[str, dict[str, np.ndarray]]:
        """Saved latent states and imagined futures of one trained world model."""
        files = {
            name: np.load(self.workspace.imagination_file(model, name, seed))
            for name in ("train", *self.splits)
        }
        return {name: {key: file[key] for key in file} for name, file in files.items()}

    def _imagine(self, module, model, name: str, model_name: str, rows: np.ndarray, seed: int):
        split = self.workspace.split(name.removesuffix("_few_labels"))
        latent, futures = module.imagine_futures(model, split, rows)
        np.savez(self.workspace.imagination_file(model_name, name, seed), latent=latent, futures=futures)
        return futures

    def _report(self, method: str, seed: int):
        scores = np.load(self.workspace.score_file(method, "val", seed))
        precision = average_precision_score(self.workspace.split("val").moments.label, scores)
        print(f"{method}, seed {seed}: validation AP {precision:.4f}", flush=True)


def combine(*parts: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Join feature sets column by column, for every split."""
    return {name: np.concatenate([part[name] for part in parts], axis=1) for name in parts[0]}


class OwnSensorsExperiment(Experiment):
    """Test 1: every method sees only the taxi's own sensors."""

    def __init__(self, workspace: Workspace):
        super().__init__(workspace, OWN_SPLITS)
        few = workspace.settings.few_label_runs
        self.label_budgets = {"own": None, "own_few_labels": few}

    def train_world_models(self):
        module, settings = own_world_model, self.workspace.settings
        for seed in self.seeds:
            model = module.train_own_world_model(self.train, seed, settings.own_world_model_steps)
            torch.save(model.state_dict(), self.workspace.model_file("own", seed))
            torch.manual_seed(seed)
            for name in self.splits:
                self._imagine(module, model, name, "own", self.workspace.split(name).moments.row, seed)
            for experiment, budget in self.label_budgets.items():
                rows = training_moments(self.train, budget)[0].row
                self._imagine(module, model, experiment.replace("own", "train"), "own", rows, seed)

    def score(self):
        for experiment, budget in self.label_budgets.items():
            moments, weights = training_moments(self.train, budget)
            raw = self.tabular(moments, "own")
            self.score_with_logistic_regression(f"{experiment}/logreg", raw, moments, weights)
            for seed in self.seeds:
                self.score_with_recurrent_classifier(f"{experiment}/gru", seed, False, budget)
                self.score_with_trees(f"{experiment}/trees", raw, moments, weights, seed)

                saved = self.imagination("own", seed)
                train_file = self.workspace.imagination_file("own", experiment.replace("own", "train"), seed)
                saved["train"] = dict(np.load(train_file))
                latent = {name: s["latent"] for name, s in saved.items()}
                futures = {name: s["futures"] for name, s in saved.items()}
                for method, features in {
                    "world_model": combine(latent, futures),
                    "world_model_latent": latent,
                    "trees_plus_imagined": combine(raw, futures),
                }.items():
                    self.score_with_trees(f"{experiment}/{method}", features, moments, weights, seed)
                for name in self.splits:
                    # Share of futures ending in a standstill, ties broken by mean progress.
                    risk = futures[name][:, 0] - futures[name][:, 2] / 1e4
                    self.workspace.save_scores(f"{experiment}/world_model_no_labels", name, seed, risk)

    def score_with_route_view(self):
        """Follow-up: how much is lost because a taxi cannot see far enough?"""
        moments, weights = training_moments(self.train)
        features = self.tabular(moments, "route_with_parked")
        for seed in self.seeds:
            self.score_with_trees("own/trees_perfect_view", features, moments, weights, seed)


class FleetExperiment(Experiment):
    """Test 2: every method also gets what the fleet has seen on the next 600 m."""

    def __init__(self, workspace: Workspace):
        super().__init__(workspace, FLEET_SPLITS)
        self.moments, self.weights = training_moments(self.train)

    def score_views(self):
        """Test A: trees with own sensors, with the fleet view, and with a perfect view."""
        for method, view in {
            "trees_own_only": "own",
            "trees": "fleet",
            "trees_perfect_view": "route",
        }.items():
            features = self.tabular(self.moments, view)
            for seed in self.seeds:
                self.score_with_trees(f"fleet/{method}", features, self.moments, self.weights, seed)

    def train_world_models(self):
        module, settings = fleet_world_model, self.workspace.settings
        for seed in self.seeds:
            model = module.train_fleet_world_model(
                self.train, self.workspace.split("val"), seed, settings.fleet_world_model_steps
            )
            torch.save(model.state_dict(), self.workspace.model_file("fleet", seed))
            torch.manual_seed(seed)
            rows = self.rows(self.moments)
            for name in ("val", "train", "test_fleet"):
                futures = self._imagine(module, model, name, "fleet", rows[name], seed)
                if name != "train":
                    predicted, true = module.standstill_calibration(self.workspace.split(name), futures)
                    print(f"standstill 30 to 70 s ahead, {name}: predicted {predicted:.3f}, true {true:.3f}")

    def score_methods(self):
        """Test B: does a world model beat the supervised baselines on the same inputs?"""
        raw = self.tabular(self.moments, "fleet")
        self.score_with_logistic_regression("fleet/logreg", raw, self.moments, self.weights)
        for seed in self.seeds:
            self.score_with_recurrent_classifier("fleet/gru", seed, with_fleet=True)
            saved = self.imagination("fleet", seed)
            latent = {name: s["latent"] for name, s in saved.items()}
            futures = {name: s["futures"] for name, s in saved.items()}
            for method, parts in {
                "world_model": (latent, futures),
                "trees_plus_world_model": (raw, latent, futures),
                "trees_plus_imagined": (raw, futures),
            }.items():
                self.score_with_trees(f"fleet/{method}", combine(*parts), self.moments, self.weights, seed)

    def score_with_few_or_no_labels(self):
        """Follow-up: labels from only a few runs, and no labels at all."""
        few = self.moments.run < self.workspace.settings.few_label_runs
        moments, weights = self.moments[few], self.weights[few]
        raw = self.tabular(moments, "fleet")
        for seed in self.seeds:
            saved = self.imagination("fleet", seed)
            saved["train"] = {key: values[few] for key, values in saved["train"].items()}
            latent = {name: s["latent"] for name, s in saved.items()}
            futures = {name: s["futures"] for name, s in saved.items()}
            for method, parts in {
                "trees": (raw,),
                "world_model": (latent, futures),
                "trees_plus_imagined": (raw, futures),
            }.items():
                self.score_with_trees(f"fleet_few_labels/{method}", combine(*parts), moments, weights, seed)
            for name in self.splits:
                risk = futures[name][:, fleet_world_model.ANY_STUCK_EVENT]
                self.workspace.save_scores("fleet_no_labels/world_model", name, seed, risk)

        for name in self.splits:
            split = self.workspace.split(name)
            view = np.asarray(split.look_ahead[split.moments.row], np.float32)[:, FLEET_COLUMNS]
            standstill = view.reshape(-1, N_SEGMENTS, FLEET_CHANNELS)[..., 2]
            self.workspace.save_scores("fleet_no_labels/longest_standstill", name, 0, standstill.max(1))
