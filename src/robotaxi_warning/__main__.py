"""Command line: ``python -m robotaxi_warning [simulate|build|own|fleet|report|all]``."""

import argparse
from pathlib import Path

import torch

from .config import FULL, SMOKE, SPLITS
from .datasets import build_split
from .evaluation import report_fleet, report_own_sensors
from .experiments import FleetExperiment, OwnSensorsExperiment
from .simulation import runs_of, simulate_runs
from .workspace import Workspace


def simulate(workspace: Workspace):
    settings = workspace.settings
    runs = [run for spec in SPLITS.values() for run in runs_of(spec, settings.max_runs)]
    simulate_runs(runs, settings.seconds_per_run, workspace.networks, workspace.runs)


def build(workspace: Workspace):
    for name in SPLITS:
        build_split(workspace, name)


def own(workspace: Workspace):
    experiment = OwnSensorsExperiment(workspace)
    experiment.train_world_models()
    experiment.score()
    experiment.score_with_route_view()


def fleet(workspace: Workspace):
    experiment = FleetExperiment(workspace)
    experiment.score_views()
    experiment.train_world_models()
    experiment.score_methods()
    experiment.score_with_few_or_no_labels()


def report(workspace: Workspace):
    for name, make in {"own_sensors": report_own_sensors, "fleet_view": report_fleet}.items():
        text = make(workspace)
        (workspace.results / f"{name}.txt").write_text(text + "\n")
        print(text, end="\n\n", flush=True)


STAGES = {"simulate": simulate, "build": build, "own": own, "fleet": fleet, "report": report}


def main():
    parser = argparse.ArgumentParser(prog="robotaxi_warning", description=__doc__)
    parser.add_argument("stage", choices=[*STAGES, "all"], help="step to run; 'all' runs them in order")
    parser.add_argument("--workspace", type=Path, default=Path("work"), help="directory for all outputs")
    parser.add_argument("--smoke", action="store_true", help="tiny run that only checks the code works")
    parser.add_argument("--threads", type=int, default=torch.get_num_threads(), help="PyTorch threads")
    arguments = parser.parse_args()

    torch.set_num_threads(arguments.threads)
    workspace = Workspace(arguments.workspace, SMOKE if arguments.smoke else FULL)
    for name, stage in STAGES.items():
        if arguments.stage in (name, "all"):
            stage(workspace)


if __name__ == "__main__":
    main()
