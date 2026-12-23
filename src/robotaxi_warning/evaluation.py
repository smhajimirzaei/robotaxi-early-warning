"""Average precision, alarm statistics, bootstrap intervals and the pass or fail decisions."""

import functools
from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import WARN_MAX
from .datasets import TEST_INTERVAL
from .workspace import Moments, Workspace

MERGE_ALARMS_WITHIN = 60  # seconds; repeated false alarms of one taxi count once
REQUIRED_GAIN = 0.10


def average_over_seeds(scores: list[np.ndarray]) -> np.ndarray:
    """Average the ranks, so that seeds on different scales count equally."""
    return sum(rankdata(s) for s in scores) / len(scores)


@dataclass
class AlarmStatistics:
    false_alarms_per_hour: float
    share_caught: float
    median_lead: float  # seconds


def _alarms_at(moments: Moments, alarm: np.ndarray, taxi_id, event_id, n_events) -> AlarmStatistics:
    warned = np.where(alarm)[0]
    upcoming = moments.to_onset[warned] <= WARN_MAX

    n_false, last_taxi, last_time = 0, None, -np.inf
    for i in warned[~upcoming]:
        if taxi_id[i] != last_taxi or moments.time[i] - last_time > MERGE_ALARMS_WITHIN:
            n_false += 1
            last_taxi, last_time = taxi_id[i], moments.time[i]

    lead: dict[float, float] = {}  # earliest warning of each event
    for i in warned[upcoming]:
        lead[event_id[i]] = max(lead.get(event_id[i], 0.0), moments.to_onset[i])
    hours = len(moments) * TEST_INTERVAL / 3600
    return AlarmStatistics(
        n_false / hours, len(lead) / n_events, float(np.median(list(lead.values()))) if lead else 0.0
    )


def alarm_statistics(moments: Moments, scores: np.ndarray, rate: float) -> AlarmStatistics:
    """Alarm at the threshold that gives about ``rate`` false alarms per scored taxi-hour."""
    order = np.lexsort((moments.time, moments.taxi, moments.run))
    moments, scores = moments[order], scores[order]
    taxi_id = moments.run * 100 + moments.taxi
    event_id = taxi_id * 1e5 + moments.time + moments.to_onset
    n_events = len(np.unique(event_id[moments.to_onset <= WARN_MAX]))

    low, high = 0.3, 1.0  # bisection on the score quantile
    for _ in range(14):
        middle = (low + high) / 2
        alarm = scores >= np.quantile(scores, middle)
        if _alarms_at(moments, alarm, taxi_id, event_id, n_events).false_alarms_per_hour > rate:
            low = middle
        else:
            high = middle
    return _alarms_at(moments, scores >= np.quantile(scores, high), taxi_id, event_id, n_events)


def decide(gain: float, interval: tuple[float, float]) -> str:
    """The pass rule written before the tests: at least +10%, and an interval above zero."""
    if gain >= REQUIRED_GAIN and interval[0] > 0:
        return "PASS"
    if interval[1] < REQUIRED_GAIN:
        return "FAIL"
    return "INCONCLUSIVE"


class Evaluator:
    """Compares methods on one test split, resampling whole runs for the intervals."""

    def __init__(self, workspace: Workspace, split: str, n_draws: int):
        self.workspace = workspace
        self.split = split
        self.moments = workspace.split(split).moments
        n_runs = int(self.moments.run.max()) + 1
        rows_of_run = [np.where(self.moments.run == r)[0] for r in range(n_runs)]
        rng = np.random.default_rng(0)
        draws = (
            np.concatenate([rows_of_run[r] for r in rng.integers(0, n_runs, n_runs)]) for _ in range(n_draws)
        )
        # A draw without any event is only possible in the tiny smoke run.
        self.draws = [d for d in draws if self.moments.label[d].any()]

    @functools.cache  # noqa: B019 (one short-lived evaluator per report)
    def scores(self, method: str) -> np.ndarray:
        return average_over_seeds(self.workspace.load_scores(method, self.split))

    @functools.cache  # noqa: B019
    def precision(self, method: str) -> float:
        return average_precision_score(self.moments.label, self.scores(method))

    @functools.cache  # noqa: B019
    def resampled(self, method: str) -> np.ndarray:
        scores, labels = self.scores(method), self.moments.label
        return np.array([average_precision_score(labels[d], scores[d]) for d in self.draws])

    def validation_precision(self, method: str) -> float:
        scores = average_over_seeds(self.workspace.load_scores(method, "val"))
        return average_precision_score(self.workspace.split("val").moments.label, scores)

    def best_on_validation(self, methods: list[str]) -> str:
        return max(methods, key=self.validation_precision)

    def gain(self, method: str, baseline: str) -> tuple[float, tuple[float, float]]:
        """Relative gain in average precision, with its 95% interval."""
        ratio = self.resampled(method) / self.resampled(baseline) - 1
        low, high = np.percentile(ratio, [2.5, 97.5])
        return self.precision(method) / self.precision(baseline) - 1, (low, high)

    def share_of_gain_kept(self, method: str, baseline: str, best: str):
        """How much of the gain of ``best`` over ``baseline`` does ``method`` keep?"""

        def share(m, b, p):
            return (m - b) / (p - b)

        kept = share(self.precision(method), self.precision(baseline), self.precision(best))
        resampled = share(self.resampled(method), self.resampled(baseline), self.resampled(best))
        low, high = np.percentile(resampled, [2.5, 97.5])
        return kept, (low, high)

    # --- Text reports -------------------------------------------------------------------------

    def table(self, methods: list[str]) -> str:
        lines = [
            f"Random guessing: {self.moments.label.mean():.4f} average precision (AP).",
            f"{'method':38} {'val AP':>7} {'test AP':>8} {'AUROC':>6}   caught and median lead at",
            f"{'':38} {'':7} {'':8} {'':6}   1 false alarm/h   3 false alarms/h",
        ]
        for method in methods:
            one, three = (alarm_statistics(self.moments, self.scores(method), rate) for rate in (1, 3))
            lines.append(
                f"{method:38} {self.validation_precision(method):7.4f} {self.precision(method):8.4f} "
                f"{roc_auc_score(self.moments.label, self.scores(method)):6.3f}   "
                f"{one.share_caught:5.1%}  {one.median_lead:3.0f} s     "
                f"{three.share_caught:5.1%}  {three.median_lead:3.0f} s"
            )
        return "\n".join(lines)

    def comparison(self, method: str, baseline: str) -> str:
        gain, (low, high) = self.gain(method, baseline)
        return f"{method} vs {baseline}: {gain:+.1%} (95% interval {low:+.1%} to {high:+.1%})"


def report_own_sensors(workspace: Workspace) -> str:
    evaluator = Evaluator(workspace, "test_own", n_draws=1000)
    sections = []
    for experiment, title in {"own": "All labels", "own_few_labels": "Labels from 5% of runs"}.items():
        baselines = [f"{experiment}/{m}" for m in ("logreg", "trees", "gru")]
        primary = f"{experiment}/world_model"
        others = [
            f"{experiment}/{m}"
            for m in ("world_model_latent", "trees_plus_imagined", "world_model_no_labels")
        ]
        best = evaluator.best_on_validation(baselines)
        gain, interval = evaluator.gain(primary, best)
        sections += [
            f"== Test 1, {title.lower()} ==",
            evaluator.table([*baselines, primary, *others]),
            evaluator.comparison(primary, best)
            + (f" -> {decide(gain, interval)}" if experiment == "own" else ""),
            *(evaluator.comparison(m, best) for m in others[:2]),
            "",
        ]
    sections += [
        "== Follow-up: trees with a perfect view of the next 600 m ==",
        evaluator.table(["own/trees", "own/trees_perfect_view"]),
        evaluator.comparison("own/trees_perfect_view", "own/trees"),
    ]
    return "\n".join(sections)


def report_fleet(workspace: Workspace) -> str:
    evaluator = Evaluator(workspace, "test_fleet", n_draws=500)
    own, fleet, perfect = "fleet/trees_own_only", "fleet/trees", "fleet/trees_perfect_view"
    gain, interval = evaluator.gain(fleet, own)
    kept, (low, high) = evaluator.share_of_gain_kept(fleet, own, perfect)
    passed_a = kept >= 0.5 and interval[0] > 0

    baselines = [fleet, "fleet/logreg", "fleet/gru"]
    world_models = ["fleet/world_model", "fleet/trees_plus_world_model"]
    best = evaluator.best_on_validation(baselines)
    primary = evaluator.best_on_validation(world_models)
    gain_b, interval_b = evaluator.gain(primary, best)
    others = [m for m in (*world_models, "fleet/trees_plus_imagined") if m != primary]
    few = [f"fleet_few_labels/{m}" for m in ("trees", "world_model", "trees_plus_imagined")]
    no_labels = ["fleet_no_labels/world_model", "fleet_no_labels/longest_standstill"]
    return "\n".join(
        [
            "== Test A: does the gain survive with fleet sightings only? ==",
            evaluator.table([own, fleet, perfect]),
            evaluator.comparison(fleet, own),
            f"share of the perfect view's gain kept: {kept:.1%} (95% interval {low:.1%} to {high:.1%})"
            f" -> {'PASS' if passed_a else 'FAIL'}",
            "",
            "== Test B: does a world model beat the best baseline? ==",
            evaluator.table([*baselines, *world_models, "fleet/trees_plus_imagined"]),
            f"{evaluator.comparison(primary, best)} -> {decide(gain_b, interval_b)}",
            *(evaluator.comparison(m, best) for m in others),
            "",
            "== Follow-up: labels from 5% of runs, and no labels ==",
            evaluator.table([*few, *no_labels]),
            *(evaluator.comparison(m, few[0]) for m in few[1:]),
        ]
    )
