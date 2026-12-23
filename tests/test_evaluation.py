import numpy as np
import pytest

from robotaxi_warning.evaluation import alarm_statistics, average_over_seeds, decide
from robotaxi_warning.events import NO_EVENT
from robotaxi_warning.workspace import Moments


@pytest.mark.parametrize(
    ("gain", "interval", "expected"),
    [
        (0.15, (0.02, 0.30), "PASS"),
        (0.15, (-0.02, 0.30), "INCONCLUSIVE"),
        (0.05, (0.01, 0.12), "INCONCLUSIVE"),
        (-0.01, (-0.05, 0.03), "FAIL"),
    ],
)
def test_decision_rule(gain, interval, expected):
    assert decide(gain, interval) == expected


def test_seed_average_ignores_scale():
    scores = np.array([0.1, 0.2, 0.3])
    np.testing.assert_allclose(average_over_seeds([scores, 1000 * scores]), [1, 2, 3])


@pytest.fixture
def moments():
    """One taxi, scored every 5 s for 10 hours, with an event after each full hour."""
    time = np.arange(0, 36_000, 5.0)
    to_onset = 3600 - time % 3600
    to_onset[to_onset > 1800] = NO_EVENT
    n = len(time)
    label = (to_onset >= 10) & (to_onset <= 60)
    return Moments(np.arange(n), label.astype(float), np.zeros(n), np.zeros(n), time, to_onset)


def test_perfect_scores_catch_every_event_at_the_earliest_moment(moments):
    result = alarm_statistics(moments, moments.label + 0.0, rate=1)
    assert result.false_alarms_per_hour == 0
    assert result.share_caught == 1
    assert result.median_lead == 60


def test_false_alarm_rate_is_respected(moments):
    scores = np.random.default_rng(0).random(len(moments))
    result = alarm_statistics(moments, scores, rate=3)
    assert 2 < result.false_alarms_per_hour <= 3


def test_nearby_false_alarms_are_merged(moments):
    scores = np.zeros(len(moments))
    scores[100:110] = 1  # 50 s of alarms far from any event
    assert alarm_statistics(moments, scores, rate=1).false_alarms_per_hour == pytest.approx(0.1)
