import numpy as np
import pytest

from robotaxi_warning.events import NO_EVENT, find_events, seconds_to_next_onset, split_trips

SPEED = 10.0
STOP_AT = 200


@pytest.fixture
def stuck_trip():
    """Drives at 10 m/s, stands still for 120 s, then drives on."""
    speed = np.full(600, SPEED)
    speed[STOP_AT : STOP_AT + 120] = 0
    return np.cumsum(speed)


def test_free_flow_has_no_events():
    events = find_events(np.arange(600) * SPEED)
    assert len(events.onsets) == 0
    assert not events.label.any()
    assert events.scored[40:450].all()


def test_event_starts_where_progress_stops(stuck_trip):
    (onset,) = find_events(stuck_trip).onsets
    assert abs(onset - STOP_AT) <= 1


def test_warnings_count_10_to_60_seconds_ahead(stuck_trip):
    events = find_events(stuck_trip)
    onset = events.onsets[0]
    labelled = np.where(events.label)[0]
    assert labelled[0] == onset - 60
    assert labelled[-1] == onset - 10


def test_moments_just_before_and_during_an_event_are_not_scored(stuck_trip):
    events = find_events(stuck_trip)
    onset = events.onsets[0]
    assert not events.scored[onset - 9 : onset + 30].any()
    assert events.scored[onset - 10]


def test_a_short_red_light_is_not_an_event():
    speed = np.full(600, SPEED)
    speed[200:260] = 0
    assert len(find_events(np.cumsum(speed)).onsets) == 0


def test_moments_with_unknown_outcome_are_not_scored():
    assert not find_events(np.arange(600) * SPEED).scored[450:].any()


def test_seconds_to_next_onset():
    remaining = seconds_to_next_onset(np.array([3, 6]), 8)
    assert remaining.tolist() == [3, 2, 1, 3, 2, 1, NO_EVENT, NO_EVENT]


def test_trips_are_split_at_gaps_and_restarts():
    time = np.r_[np.arange(100), np.arange(150, 250), np.arange(250, 350)]
    distance = np.r_[np.arange(200), np.arange(100)].astype(float)
    trips = list(split_trips(np.zeros(300), time, distance))
    assert [len(t) for t in trips] == [100, 100, 100]
