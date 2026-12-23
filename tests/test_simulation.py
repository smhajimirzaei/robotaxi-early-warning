import numpy as np
import pytest

from robotaxi_warning.config import FLEET_COLUMNS, FLEET_DIM, OWN_DIM, ROUTE_DIM
from robotaxi_warning.simulation import (
    FleetMap,
    Run,
    Vehicle,
    in_sensor_range,
    in_taxi_frame,
    simulate_run,
)


def vehicle(name, x, y, still=0, position=0.0):
    return Vehicle(name, x, y, 0.0, 90.0, "road", position, still, 0.0)  # facing east


def test_taxi_frame_points_forward_and_left():
    ahead, left = in_taxi_frame(np.array([[30.0, 0.0], [0.0, 5.0]]), vehicle("taxi", 0, 0))
    np.testing.assert_allclose(ahead, [30, 0], atol=1e-9)
    np.testing.assert_allclose(left, [0, 5], atol=1e-9)


def test_sensor_range():
    ahead, left = np.array([79.0, 81.0, -19.0, 10.0]), np.array([0.0, 0.0, 0.0, 16.0])
    assert in_sensor_range(ahead, left).tolist() == [True, False, True, False]


def test_fleet_map_keeps_old_sightings_and_counts_only_watched_standstill():
    fleet_map = FleetMap([("road", 0), ("road", 1)], np.array([[25.0, 0.0], [75.0, 0.0]]))
    parked = vehicle("van", 60, 0, still=500, position=60.0)

    def look_from(x, now):
        taxi = vehicle("x0", x, 0, position=x)
        everyone = [taxi, parked]
        fleet_map.update(now, [taxi], everyone, np.array([(v.x, v.y) for v in everyone]))

    look_from(10, now=0.0)
    count, _, standstill = fleet_map.content[1]
    assert count == 1
    assert standstill == 0  # the van has stood for 500 s, but the fleet has only just seen it

    for second in range(1, 4):
        look_from(10, now=float(second))
    assert fleet_map.content[1][2] == pytest.approx(3 / 30)

    look_from(5000, now=100.0)
    assert fleet_map.seen_at[1] == 3.0
    assert fleet_map.content[1][0] == 1


@pytest.fixture(scope="module")
def logs(tmp_path_factory):
    directory = tmp_path_factory.mktemp("simulation")
    run = Run(index=0, town=0, seed=1000)
    paths = [simulate_run(run, 180, directory / "networks", directory / f"{i}.npz") for i in range(2)]
    return [dict(np.load(path)) for path in paths]


def test_simulation_log_has_the_documented_layout(logs):
    log = logs[0]
    n = len(log["time"])
    assert n > 0
    assert log["own"].shape == (n, OWN_DIM)
    assert log["look_ahead"].shape == (n, ROUTE_DIM + FLEET_DIM)
    age = log["look_ahead"][:, FLEET_COLUMNS].reshape(n, 12, 5)[..., 3]
    assert age.min() >= 0
    assert age.max() <= 10


def test_simulation_is_reproducible(logs):
    first, second = logs
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
