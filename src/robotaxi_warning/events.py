"""Find stuck events in a taxi's log and choose the moments at which a warning is scored."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .config import HISTORY, STUCK_DISTANCE, STUCK_WINDOW, WARN_MAX, WARN_MIN

MIN_TRIP_SECONDS = 60
RECENT_MOTION_WINDOW = 20
RECENT_MOTION_DISTANCE = 10.0
NO_EVENT = 9999.0


@dataclass
class TripEvents:
    """Events of one uninterrupted trip, sampled once per second."""

    onsets: np.ndarray  # seconds at which an event starts
    label: np.ndarray  # True if an event starts WARN_MIN to WARN_MAX seconds later
    scored: np.ndarray  # True if a warning is scored at this second


def find_events(distance: np.ndarray) -> TripEvents:
    """Label a trip from its cumulative distance in metres at 1 Hz.

    A second is scored only if the taxi moved recently, is not already stuck, no event starts
    within the next ``WARN_MIN - 1`` seconds, enough history exists, and the outcome is known.
    """
    n = len(distance)
    stuck = np.zeros(n, bool)
    if n > STUCK_WINDOW:
        progress = distance[STUCK_WINDOW:] - distance[:-STUCK_WINDOW]
        stuck[: n - STUCK_WINDOW] = progress < STUCK_DISTANCE
    onsets = np.where(stuck & ~np.r_[False, stuck[:-1]])[0]

    label = np.zeros(n, bool)
    for onset in onsets:
        label[max(0, onset - WARN_MAX) : max(0, onset - WARN_MIN + 1)] = True

    scored = np.zeros(n, bool)
    last = n - (WARN_MAX + STUCK_WINDOW)
    if last > HISTORY:
        scored[HISTORY:last] = True
    moving = np.zeros(n, bool)
    moved = distance[RECENT_MOTION_WINDOW:] - distance[:-RECENT_MOTION_WINDOW]
    moving[RECENT_MOTION_WINDOW:] = moved >= RECENT_MOTION_DISTANCE
    scored &= moving & ~stuck
    for onset in onsets:
        scored[max(0, onset - WARN_MIN + 1) : onset + 1] = False
    return TripEvents(onsets, label, scored)


def seconds_to_next_onset(onsets: np.ndarray, n: int) -> np.ndarray:
    """Seconds from each moment to the next event, or ``NO_EVENT`` if none follows."""
    remaining = np.full(n, NO_EVENT)
    for onset in onsets[::-1]:
        remaining[:onset] = onset - np.arange(onset)
    return remaining


def split_trips(taxi: np.ndarray, time: np.ndarray, distance: np.ndarray) -> Iterator[np.ndarray]:
    """Yield row indices of each uninterrupted trip, taxi by taxi."""
    for k in np.unique(taxi):
        rows = np.where(taxi == k)[0]
        gap = np.diff(time[rows]) != 1
        restarted = np.diff(distance[rows]) < -1
        for trip in np.split(rows, np.where(gap | restarted)[0] + 1):
            if len(trip) >= MIN_TRIP_SECONDS:
                yield trip
