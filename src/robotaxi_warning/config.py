"""Experiment settings: data splits, input layout, event definition and training length."""

from dataclasses import dataclass
from typing import NamedTuple

# --- Input layout -----------------------------------------------------------------------------
N_TAXIS = 12  # taxis per simulated run
EGO_DIM = 16  # own motion, signal ahead, leader
GRID_CHANNELS, GRID_LENGTH, GRID_WIDTH = 4, 10, 6
OWN_DIM = EGO_DIM + GRID_CHANNELS * GRID_LENGTH * GRID_WIDTH  # everything one taxi senses

SEGMENT_LENGTH = 50.0  # metres of road per look-ahead segment
N_SEGMENTS = 12  # segments ahead, so 600 m
ROUTE_CHANNELS = 4  # count, speed, longest standstill, parked vehicles (perfect knowledge)
FLEET_CHANNELS = 5  # count, speed, longest standstill, age of sighting, ever seen
ROUTE_DIM = N_SEGMENTS * ROUTE_CHANNELS
FLEET_DIM = N_SEGMENTS * FLEET_CHANNELS

# Columns of the look-ahead array: the perfect route view first, then the fleet view.
ROUTE_COLUMNS = list(range(ROUTE_DIM))
ROUTE_COLUMNS_NO_PARKED = [c for c in ROUTE_COLUMNS if c % ROUTE_CHANNELS != 3]
FLEET_COLUMNS = list(range(ROUTE_DIM, ROUTE_DIM + FLEET_DIM))

# --- Event definition (seconds and metres) ----------------------------------------------------
STUCK_WINDOW = 90  # an event is less than STUCK_DISTANCE of progress in this time
STUCK_DISTANCE = 10.0
WARN_MIN, WARN_MAX = 10, 60  # a warning counts if the event starts this far ahead
HISTORY = 40  # seconds of past input every method may use


class SplitSpec(NamedTuple):
    """Runs of one split. Run ``i`` uses town ``first_town + i % n_towns`` and its own seed."""

    n_runs: int
    first_run: int
    first_town: int
    n_towns: int
    first_seed: int


SPLITS = {
    "train": SplitSpec(160, 0, 0, 16, 1000),
    "val": SplitSpec(24, 1000, 100, 6, 5000),
    # Test 1 (own sensors): new towns, and training towns with new traffic.
    "test_own": SplitSpec(72, 2000, 200, 12, 7000),
    "test_own_seen_towns": SplitSpec(24, 3000, 0, 16, 9000),
    # Test 2 (fleet view): towns that no earlier experiment used.
    "test_fleet": SplitSpec(72, 4000, 300, 12, 12000),
}


@dataclass(frozen=True)
class Settings:
    """How long to train and how much to simulate."""

    max_runs: int | None = None  # cap on the number of runs per split
    keep_every_negative: int = 1  # thin out negative moments
    seeds: tuple[int, ...] = (0, 1, 2)
    own_world_model_steps: int = 7000
    fleet_world_model_steps: int = 6000
    classifier_steps: int = 5000
    seconds_per_run: int = 2520
    few_label_runs: int = 8


FULL = Settings()
# Checks that every step runs. The scores mean nothing.
SMOKE = Settings(
    max_runs=4,
    keep_every_negative=20,
    own_world_model_steps=20,
    fleet_world_model_steps=20,
    classifier_steps=250,
    few_label_runs=2,
)
