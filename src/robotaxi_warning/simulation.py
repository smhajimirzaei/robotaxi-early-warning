"""Simulate a robotaxi fleet in random towns and log what each taxi knows, once per second.

Three kinds of information are logged for every taxi:

* its own sensors: ego state plus a grid of the traffic within an 80 m box ahead;
* the perfect route view: the true traffic on the next 600 m of its route;
* the fleet view: the last sighting of those 600 m by any taxi, and how old it is.
"""

import math
import os
import random
import subprocess
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import sumolib

from .config import (
    FLEET_CHANNELS,
    GRID_CHANNELS,
    GRID_LENGTH,
    GRID_WIDTH,
    N_SEGMENTS,
    N_TAXIS,
    ROUTE_CHANNELS,
    SEGMENT_LENGTH,
    SplitSpec,
)

STEPS_PER_SECOND = 2
WARM_UP_STEPS = 240
SENSOR_BACK, SENSOR_FRONT, SENSOR_SIDE = 20.0, 80.0, 15.0  # metres around the taxi
LOOK_AHEAD = N_SEGMENTS * SEGMENT_LENGTH
STANDSTILL_SPEED = 0.3  # m/s
MAX_AGE = 600.0  # seconds after which a sighting is simply "old"
NEVER = -1e9
SIGHTING_GAP = 2.5  # seconds unseen before a vehicle counts as newly sighted


@dataclass(frozen=True)
class Run:
    index: int
    town: int
    seed: int


def runs_of(spec: SplitSpec, max_runs: int | None = None) -> list[Run]:
    n = spec.n_runs if max_runs is None else min(spec.n_runs, max_runs)
    return [
        Run(spec.first_run + i, spec.first_town + i % spec.n_towns, spec.first_seed + i) for i in range(n)
    ]


def build_town(town: int, directory: Path) -> Path:
    """Generate the random road network of a town, or reuse it if it exists."""
    path = directory / f"t{town}.net.xml"
    if path.exists():
        return path
    directory.mkdir(parents=True, exist_ok=True)
    rng = random.Random(town)
    options = {
        "--rand.iterations": rng.randint(45, 70),
        "--rand.min-distance": 80,
        "--rand.max-distance": 220,
        "--default.lanenumber": rng.choice([1, 1, 2]),
        "--default.speed": rng.choice([11.1, 13.9]),
        "--tls.guess": "true",
        "--tls.guess.threshold": rng.choice([25, 35, 45]),
        "--opposites.guess": "true",
        "--no-turnarounds": "true",
        "--seed": town,
        "-o": path,
    }
    arguments = [str(part) for option in options.items() for part in option]
    subprocess.run(
        ["netgenerate", "--rand", *arguments, "--no-warnings"],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return path


@dataclass
class Vehicle:
    """State of one vehicle in the current second."""

    name: str
    x: float
    y: float
    speed: float
    angle: float  # degrees clockwise from north
    edge: str
    lane_position: float
    still_seconds: int
    parked: float


def in_taxi_frame(points: np.ndarray, taxi: Vehicle) -> tuple[np.ndarray, np.ndarray]:
    """Distance ahead of and to the left of the taxi, for an array of (x, y) points."""
    heading = math.radians(90 - taxi.angle)
    cos, sin = math.cos(heading), math.sin(heading)
    dx, dy = points[:, 0] - taxi.x, points[:, 1] - taxi.y
    return dx * cos + dy * sin, -dx * sin + dy * cos


def in_sensor_range(ahead: np.ndarray, left: np.ndarray) -> np.ndarray:
    return (ahead > -SENSOR_BACK) & (ahead < SENSOR_FRONT) & (abs(left) < SENSOR_SIDE)


def n_segments_of(edge_length: float) -> int:
    return max(1, math.ceil(edge_length / SEGMENT_LENGTH))


@dataclass
class FleetMap:
    """Shared memory of road segments, refreshed wherever some taxi is looking."""

    keys: list[tuple[str, int]]  # (edge, segment number)
    midpoints: np.ndarray
    index: dict[tuple[str, int], int] = field(init=False)
    content: np.ndarray = field(init=False)  # count, summed speed / 10, longest standstill / 30
    seen_at: np.ndarray = field(init=False)
    first_seen: dict[str, float] = field(default_factory=dict)
    last_seen: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        self.index = {key: i for i, key in enumerate(self.keys)}
        self.content = np.zeros((len(self.keys), 3), np.float32)
        self.seen_at = np.full(len(self.keys), NEVER)

    @classmethod
    def for_network(cls, network) -> "FleetMap":
        keys, midpoints = [], []
        for edge in network.getEdges():
            length = edge.getLength()
            for s in range(n_segments_of(length)):
                middle = (s * SEGMENT_LENGTH + min(length, (s + 1) * SEGMENT_LENGTH)) / 2
                point = sumolib.geomhelper.positionAtShapeOffset(edge.getShape(), min(length * 0.999, middle))
                keys.append((edge.getID(), s))
                midpoints.append(point)
        return cls(keys, np.array(midpoints)[:, :2])

    def update(self, now: float, taxis: list[Vehicle], vehicles: list[Vehicle], points: np.ndarray):
        """Record everything that at least one taxi can see right now."""
        seen_vehicles, seen_segments = set(), set()
        for taxi in taxis:
            for candidates, seen in ((points, seen_vehicles), (self.midpoints, seen_segments)):
                visible = in_sensor_range(*in_taxi_frame(candidates, taxi))
                seen.update(np.where(visible)[0].tolist())

        for i in seen_vehicles:
            name = vehicles[i].name
            if now - self.last_seen.get(name, -99) > SIGHTING_GAP:
                self.first_seen[name] = now
            self.last_seen[name] = now

        contents: dict[tuple[str, int], list] = {}
        for vehicle in vehicles:
            if self.last_seen.get(vehicle.name) != now:
                continue
            key = (vehicle.edge, int(vehicle.lane_position // SEGMENT_LENGTH))
            entry = contents.setdefault(key, [0, 0.0, 0.0])
            entry[0] += 1
            entry[1] += vehicle.speed / 10
            # The fleet knows a standstill only for as long as it has been watching.
            watched = now - self.first_seen[vehicle.name]
            entry[2] = max(entry[2], min(vehicle.still_seconds, watched, 300) / 30)
        for i in seen_segments:
            self.seen_at[i] = now
            self.content[i] = contents.get(self.keys[i], (0, 0, 0))


class TownSimulation:
    """One simulated run: background traffic, double-parked vehicles and a taxi fleet."""

    def __init__(self, run: Run, network_file: Path):
        import libsumo  # one simulation per process, so imported inside the worker

        self.sumo = libsumo
        self.rng = random.Random(run.seed)
        network = sumolib.net.readNet(str(network_file))
        self.edges = [e for e in network.getEdges() if e.getLength() > 40 and e.allows("passenger")]
        self.edge_length = {e.getID(): e.getLength() for e in network.getEdges()}
        self.fleet_map = FleetMap.for_network(network)
        self._start(network_file, run.seed)

        lane_km = sum(e.getLength() * e.getLaneNumber() for e in self.edges) / 1000
        self.density = self.rng.uniform(3, 11)  # background vehicles per lane-km
        self.target_traffic = int(self.density * lane_km)
        self.double_parking_rate = self.rng.uniform(0.4, 1.6) * lane_km / 3600 * 3  # per second
        self.taxi_names = [f"x{i}" for i in range(N_TAXIS)]
        self.still_seconds: dict[str, int] = {}
        self.n_added = 0

    def _start(self, network_file: Path, seed: int):
        options = {
            "-n": network_file,
            "--step-length": 1 / STEPS_PER_SECOND,
            "--time-to-teleport": 400,
            "--seed": seed,
            "--collision.action": "none",
            "--lanechange.duration": 0,
            "--device.rerouting.probability": 0,
        }
        arguments = [str(part) for option in options.items() for part in option]
        self.sumo.start(["sumo", *arguments, "--no-step-log", "--no-warnings"])

        types = self.sumo.vehicletype
        types.copy("DEFAULT_VEHTYPE", "background")
        types.setImperfection("background", 0.5)
        types.setParameter("background", "lcOpposite", "1")
        # Taxis are cautious: larger gaps, and never overtaking through oncoming traffic.
        types.copy("DEFAULT_VEHTYPE", "taxi")
        types.setTau("taxi", 1.8)
        types.setMinGap("taxi", 3.0)
        types.setAccel("taxi", 1.8)
        types.setImperfection("taxi", 0.1)
        for name, value in {
            "lcOpposite": "0",
            "lcAssertive": "0.6",
            "lcCooperative": "1.0",
            "jmTimegapMinor": "2.2",
        }.items():
            types.setParameter("taxi", name, value)

    # --- Traffic ------------------------------------------------------------------------------

    def _add_vehicle(self, name: str, vehicle_type: str):
        for _ in range(6):
            start, end = self.rng.choice(self.edges), self.rng.choice(self.edges)
            route = self.sumo.simulation.findRoute(start.getID(), end.getID(), vehicle_type)
            if len(route.edges) < 3:
                continue
            route_name = f"r{self.n_added}"
            self.n_added += 1
            self.sumo.route.add(route_name, route.edges)
            try:
                self.sumo.vehicle.add(
                    name,
                    route_name,
                    vehicle_type,
                    departLane="best",
                    departSpeed="0",
                    departPos="random_free",
                )
            except self.sumo.TraCIException:
                pass  # no room to insert the vehicle now; a later second tries again
            return

    def _extend_route(self, taxi: str):
        """Taxis roam: add a new destination before the current route ends."""
        vehicle, simulation = self.sumo.vehicle, self.sumo.simulation
        route, position = vehicle.getRoute(taxi), vehicle.getRouteIndex(taxi)
        if len(route) - position > 5 or vehicle.getRoadID(taxi).startswith(":"):
            return
        try:
            extension = simulation.findRoute(route[-1], self.rng.choice(self.edges).getID(), "taxi").edges
            if len(extension) > 1:
                vehicle.setRoute(taxi, list(route[position:]) + list(extension[1:]))
        except self.sumo.TraCIException:
            pass  # the taxi changed road in the meantime; retried 10 s later

    def _double_park(self, name: str):
        """Make a vehicle stop in its lane for a random time, usually a few minutes."""
        vehicle = self.sumo.vehicle
        edge = vehicle.getRoadID(name)
        if edge.startswith(":") or not edge:
            return
        stop_at = vehicle.getLanePosition(name) + 25
        if stop_at >= self.sumo.lane.getLength(vehicle.getLaneID(name)) - 12:
            return
        duration = min(1500, self.rng.lognormvariate(math.log(110), 1.0))
        try:
            vehicle.setStop(name, edge, stop_at, vehicle.getLaneIndex(name), duration=duration)
        except self.sumo.TraCIException:
            pass  # too close to brake

    def _manage_traffic(self, step: int):
        names = self.sumo.vehicle.getIDList()
        background = [n for n in names if n[0] == "b"]
        missing = max(0, self.target_traffic - len(background))
        for _ in range(min(12 if step < 200 else 3, missing)):
            self._add_vehicle(f"b{self.n_added}", "background")
        present = set(names) | set(self.sumo.simulation.getPendingVehicles())
        for taxi in self.taxi_names:
            if taxi not in present:
                self._add_vehicle(taxi, "taxi")
        if step % (10 * STEPS_PER_SECOND) == 0:
            for taxi in self.taxi_names:
                if taxi in names:
                    self._extend_route(taxi)
        if background and self.rng.random() < self.double_parking_rate:
            self._double_park(self.rng.choice(background))
        return names

    def _read_vehicles(self, names) -> dict[str, Vehicle]:
        api = self.sumo.vehicle
        vehicles = {}
        for name in names:
            speed = api.getSpeed(name)
            still = self.still_seconds.get(name, 0) + 1 if speed < STANDSTILL_SPEED else 0
            self.still_seconds[name] = still
            vehicles[name] = Vehicle(
                name,
                *api.getPosition(name),
                speed,
                api.getAngle(name),
                api.getRoadID(name),
                api.getLanePosition(name),
                still,
                float(api.getStopState(name) & 1),
            )
        return vehicles

    # --- What a taxi knows --------------------------------------------------------------------

    def _ego_features(self, taxi: Vehicle, vehicles: dict[str, Vehicle]) -> list[float]:
        api = self.sumo.vehicle
        lane = api.getLaneID(taxi.name)
        to_lane_end = self.sumo.lane.getLength(lane) - taxi.lane_position

        signals = api.getNextTLS(taxi.name)
        signal_state = [0.0, 0.0, 0.0, 1.0]  # red, yellow, green, none within 80 m
        if signals and signals[0][2] <= 80:
            state = signals[0][3]
            signal_state = [float(state in "rRu"), float(state in "yY"), float(state in "gG"), 0.0]
        signal_distance = min(signals[0][2], 200) / 100 if signals else 2.0

        links = api.getNextLinks(taxi.name)
        has_priority = float(links[0][1]) if links and len(links[0]) > 1 else 1.0

        leader = api.getLeader(taxi.name, 80.0)
        has_leader = bool(leader) and leader[0] != ""
        leader_state = (0.0, 0.0, 1.0)  # speed, standstill, gap
        if has_leader and leader[0] in vehicles:
            ahead = vehicles[leader[0]]
            leader_state = (ahead.speed / 10, min(ahead.still_seconds, 120) / 30, leader[1] / 80)

        return [
            taxi.speed / 10,
            min(taxi.still_seconds, 120) / 30,
            min(to_lane_end, 200) / 100,
            self.sumo.edge.getLaneNumber(taxi.edge) - 1,
            float(taxi.edge[0] == ":"),  # inside a junction
            has_priority,
            *signal_state,
            signal_distance,
            *leader_state,
            float(has_leader),
            self.sumo.lane.getMaxSpeed(lane) / 10,
        ]

    @staticmethod
    def _sensor_grid(taxi: Vehicle, others: list[Vehicle], points: np.ndarray) -> np.ndarray:
        """Vehicle count, speed along the taxi's heading, longest standstill and heading per cell."""
        ahead, left = in_taxi_frame(points, taxi)
        visible = in_sensor_range(ahead, left)
        visible &= np.array([v.name != taxi.name for v in others])
        speed = np.array([v.speed for v in others])[visible]
        still = np.array([v.still_seconds for v in others])[visible]
        alignment = np.cos(np.radians(np.array([v.angle for v in others])[visible] - taxi.angle))
        cell = (
            ((ahead[visible] + SENSOR_BACK) // 10).astype(int),
            ((left[visible] + SENSOR_SIDE) // 5).astype(int),
        )
        grid = np.zeros((GRID_CHANNELS, GRID_LENGTH, GRID_WIDTH), np.float32)
        np.add.at(grid[0], cell, 1)
        np.add.at(grid[1], cell, speed / 10 * alignment)
        np.maximum.at(grid[2], cell, np.minimum(still, 120) / 30)
        np.add.at(grid[3], cell, alignment)
        return grid

    def _look_ahead(self, taxi: Vehicle, by_edge: dict[str, list[Vehicle]], now: float):
        """The next 600 m of the route: the truth, and what the fleet last saw of it."""
        truth = np.zeros((N_SEGMENTS, ROUTE_CHANNELS), np.float32)
        fleet = np.zeros((N_SEGMENTS, FLEET_CHANNELS), np.float32)
        fleet[:, 3] = MAX_AGE / 60

        route = self.sumo.vehicle.getRoute(taxi.name)
        position = self.sumo.vehicle.getRouteIndex(taxi.name)
        in_junction = taxi.edge[0] == ":"
        edge_start = 0.0 if in_junction else -taxi.lane_position
        for edge in route[position + in_junction :]:
            if edge_start > LOOK_AHEAD:
                break
            for vehicle in by_edge.get(edge, ()):
                distance = edge_start + vehicle.lane_position
                if 0 < distance < LOOK_AHEAD:
                    cell = truth[int(distance // SEGMENT_LENGTH)]
                    cell[0] += 1
                    cell[1] += vehicle.speed / 10
                    cell[2] = max(cell[2], min(vehicle.still_seconds, 300) / 30)
                    cell[3] += vehicle.parked
            length = self.edge_length[edge]
            for s in range(n_segments_of(length)):
                i = self.fleet_map.index[edge, s]
                distance = edge_start + min((s + 0.5) * SEGMENT_LENGTH, length)
                if not 0 < distance < LOOK_AHEAD or self.fleet_map.seen_at[i] == NEVER:
                    continue
                cell = fleet[int(distance // SEGMENT_LENGTH)]
                age = min(now - self.fleet_map.seen_at[i], MAX_AGE) / 60
                count, speed, still = self.fleet_map.content[i]
                cell[0] += count
                cell[1] += speed
                cell[2] = max(cell[2], still)
                cell[3] = max(cell[3], age) if cell[4] else age
                cell[4] = 1
            edge_start += length
        return truth, fleet

    # --- Main loop ----------------------------------------------------------------------------

    def record(self, seconds: int) -> dict[str, np.ndarray]:
        own, look_ahead, meta = [], [], []
        for step in range(seconds * STEPS_PER_SECOND):
            now = self.sumo.simulation.getTime()
            if step % STEPS_PER_SECOND == 0:
                vehicles = self._read_vehicles(self._manage_traffic(step))
                if step >= WARM_UP_STEPS and vehicles:
                    everyone = list(vehicles.values())
                    points = np.array([(v.x, v.y) for v in everyone])
                    by_edge: dict[str, list[Vehicle]] = {}
                    for vehicle in everyone:
                        by_edge.setdefault(vehicle.edge, []).append(vehicle)
                    taxis = [(k, vehicles[n]) for k, n in enumerate(self.taxi_names) if n in vehicles]
                    self.fleet_map.update(now, [t for _, t in taxis], everyone, points)
                    for k, taxi in taxis:
                        ego = self._ego_features(taxi, vehicles)
                        grid = self._sensor_grid(taxi, everyone, points)
                        truth, fleet = self._look_ahead(taxi, by_edge, now)
                        own.append(np.r_[ego, grid.ravel()].astype(np.float16))
                        look_ahead.append(np.r_[truth.ravel(), fleet.ravel()].astype(np.float16))
                        meta.append((k, now, self.sumo.vehicle.getDistance(taxi.name)))
            self.sumo.simulationStep()
        self.sumo.close()
        taxi, time, distance = np.array(meta, np.float32).T
        return {
            "own": np.array(own),
            "look_ahead": np.array(look_ahead),
            "taxi": taxi,
            "time": time,
            "distance": distance,
        }


def simulate_run(run: Run, seconds: int, network_dir: Path, output: Path) -> Path:
    """Simulate one run and save its log. Existing logs are kept."""
    if not output.exists():
        log = TownSimulation(run, build_town(run.town, network_dir)).record(seconds)
        partial = output.with_suffix(".partial.npz")
        np.savez_compressed(partial, **log)
        partial.rename(output)
    return output


def simulate_runs(runs: list[Run], seconds: int, network_dir: Path, run_dir: Path):
    """Simulate many runs in parallel, one process per run."""
    run_dir.mkdir(parents=True, exist_ok=True)
    for town in sorted({run.town for run in runs}):
        build_town(town, network_dir)
    jobs = [(run, seconds, network_dir, run_dir / f"{run.index}.npz") for run in runs]
    with Pool(os.cpu_count(), maxtasksperchild=1) as pool:
        for path in pool.starmap(simulate_run, jobs, chunksize=1):
            print("simulated", path, flush=True)
