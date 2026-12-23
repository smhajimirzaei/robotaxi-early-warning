"""Where every file of an experiment lives, and cached access to the arrays."""

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np

from .config import FULL, Settings


@dataclass(frozen=True)
class Moments:
    """The moments at which warnings are scored, one entry per moment."""

    row: np.ndarray  # row of the per-second arrays
    label: np.ndarray  # 1 if the taxi gets stuck 10 to 60 s later
    run: np.ndarray
    taxi: np.ndarray
    time: np.ndarray
    to_onset: np.ndarray  # seconds to the next event

    @classmethod
    def from_table(cls, table: np.ndarray) -> "Moments":
        row, *rest = table.T
        return cls(row.astype(int), *rest)

    def __len__(self) -> int:
        return len(self.row)

    def __getitem__(self, selection) -> "Moments":
        columns = (self.row, self.label, self.run, self.taxi, self.time, self.to_onset)
        return Moments(*(column[selection] for column in columns))


@dataclass
class Split:
    """Per-second arrays of one data split. Large arrays are memory-mapped, not loaded."""

    directory: Path

    def _open(self, name: str) -> np.ndarray:
        return np.load(self.directory / f"{name}.npy", mmap_mode="r")

    @cached_property
    def own(self) -> np.ndarray:
        """What the taxi's own sensors saw."""
        return self._open("own")

    @cached_property
    def look_ahead(self) -> np.ndarray:
        """Perfect route view, then fleet view (see ``config``)."""
        return self._open("look_ahead")

    @cached_property
    def distance(self) -> np.ndarray:
        return np.array(self._open("distance"))

    @cached_property
    def trip_lengths(self) -> np.ndarray:
        return np.array(self._open("trip_lengths"))

    @cached_property
    def moments(self) -> Moments:
        return Moments.from_table(np.array(self._open("moments")))


@dataclass
class Workspace:
    """All inputs and outputs of an experiment, under one directory."""

    root: Path
    settings: Settings = FULL
    _splits: dict[str, Split] = field(default_factory=dict)

    @property
    def networks(self) -> Path:
        return self.root / "networks"

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    @property
    def results(self) -> Path:
        return self._directory("results")

    def _directory(self, *parts: str) -> Path:
        path = self.root.joinpath(*parts)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def split_directory(self, name: str) -> Path:
        return self.root / "arrays" / name

    def split(self, name: str) -> Split:
        if name not in self._splits:
            self._splits[name] = Split(self.split_directory(name))
        return self._splits[name]

    def model_file(self, name: str, seed: int) -> Path:
        return self._directory("models") / f"{name}_seed{seed}.pt"

    def imagination_file(self, model: str, split: str, seed: int) -> Path:
        return self._directory("imagination", model) / f"{split}_seed{seed}.npz"

    def score_file(self, method: str, split: str, seed: int) -> Path:
        return self._directory("scores", method) / f"{split}_seed{seed}.npy"

    def save_scores(self, method: str, split: str, seed: int, scores: np.ndarray):
        np.save(self.score_file(method, split, seed), scores)

    def load_scores(self, method: str, split: str) -> list[np.ndarray]:
        """Scores of a method, one array per training seed."""
        files = sorted((self.root / "scores" / method).glob(f"{split}_seed*.npy"))
        if not files:
            raise FileNotFoundError(f"no scores for {method!r} on {split!r}; run its training step first")
        return [np.load(f) for f in files]
