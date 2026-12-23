"""Turn simulation logs into one set of arrays per data split."""

import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .config import SPLITS, Settings
from .events import find_events, seconds_to_next_onset, split_trips
from .simulation import runs_of
from .workspace import Workspace

TEST_INTERVAL = 5  # outside training, a moment is scored every 5 seconds


def load_run(path: Path, run_number: int, keep_all_moments: bool) -> dict[str, np.ndarray]:
    """Cut one log into trips and tabulate its scored moments."""
    log = np.load(path)
    time, taxi, distance = log["time"], log["taxi"], log["distance"]
    trips = list(split_trips(taxi, time, distance))
    tables, n_events, offset = [], 0, 0
    for trip in trips:
        events = find_events(distance[trip])
        scored = np.where(events.scored)[0]
        if not keep_all_moments:
            scored = scored[time[trip[scored]] % TEST_INTERVAL == 0]
        to_onset = seconds_to_next_onset(events.onsets, len(trip))
        tables.append(
            np.c_[
                offset + scored,
                events.label[scored],
                np.full(len(scored), run_number),
                taxi[trip[scored]],
                time[trip[scored]],
                to_onset[scored],
            ]
        )
        n_events += len(events.onsets)
        offset += len(trip)
    rows = np.concatenate(trips)
    return {
        "own": log["own"][rows],
        "look_ahead": log["look_ahead"][rows],
        "distance": distance[rows],
        "moments": np.concatenate(tables),
        "trip_lengths": np.array([len(trip) for trip in trips]),
        "n_events": np.array([n_events]),
    }


def thin_negatives(moments: np.ndarray, settings: Settings) -> np.ndarray:
    keep = np.arange(len(moments)) % settings.keep_every_negative == 0
    return moments[(moments[:, 1] == 1) | keep]


def build_split(workspace: Workspace, name: str):
    """Combine the logs of a split and save its arrays."""
    runs = runs_of(SPLITS[name], workspace.settings.max_runs)
    jobs = [(workspace.runs / f"{run.index}.npz", i, name == "train") for i, run in enumerate(runs)]
    with Pool(min(4, os.cpu_count() or 1)) as pool:
        parts = pool.starmap(load_run, jobs, chunksize=2)

    offset = 0
    for part in parts:
        part["moments"][:, 0] += offset
        offset += len(part["own"])
    directory = workspace.split_directory(name)
    directory.mkdir(parents=True, exist_ok=True)
    moments = thin_negatives(np.concatenate([p["moments"] for p in parts]), workspace.settings)
    np.save(directory / "moments.npy", moments)
    for key in ("own", "look_ahead", "distance", "trip_lengths"):
        np.save(directory / f"{key}.npy", np.concatenate([p.pop(key) for p in parts]))

    n_events = sum(int(p["n_events"][0]) for p in parts)
    print(
        f"{name}: {offset / 3600:.0f} taxi-hours, {n_events} events, {len(moments)} moments, "
        f"{moments[:, 1].mean():.4f} positive",
        flush=True,
    )
