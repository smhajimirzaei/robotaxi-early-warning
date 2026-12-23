# Robotaxi early warning

[![tests](https://github.com/smhajimirzaei/robotaxi-early-warning/actions/workflows/tests.yml/badge.svg)](https://github.com/smhajimirzaei/robotaxi-early-warning/actions/workflows/tests.yml)

Can a world model warn 10 to 60 seconds ahead that a driverless taxi is about to get stuck? This repository holds two tests of that question in the [SUMO](https://eclipse.dev/sumo/) traffic simulator, with pass rules written before each test ran.

**Short answer:** no gain from the world model in either test. What helped was information: telling each taxi what the rest of the fleet had already seen on its route raised average precision about four times, using plain gradient-boosted trees.

"Stuck" means less than 10 m of progress in 90 seconds. All results below are on simulated towns never used in training.

## Test 1: each taxi uses only its own sensors

Average precision by random guessing: 0.025.

| Method | Average precision | Events caught at 1 false alarm per taxi-hour |
| --- | --- | --- |
| Logistic regression | 0.048 | 5% |
| Recurrent classifier | 0.055 | 6% |
| Gradient-boosted trees (best baseline) | 0.059 | 7% |
| World model | 0.060 | 7% |

The world model's gain over the trees was 1.9% (95% interval -6.9% to +10.7%). The rule required at least 10%, so this is formally **inconclusive, not a pass**. Its imagined futures were badly calibrated: 45% standstill against a true share of about 9%.

A follow-up, added after seeing this result, gave the trees a perfect view of the next 600 m of the route, including which vehicles were parked. Average precision rose to 0.310.

## Test 2: each taxi also gets what the fleet has seen

Each taxi receives the last sighting, by any of 12 taxis, of each 50 m stretch of its next 600 m, with the age of that sighting. The test set is new. Average precision by random guessing: 0.023.

| Method | Average precision | Events caught at 1 false alarm per taxi-hour |
| --- | --- | --- |
| Trees, own sensors only | 0.060 | 9% |
| **Trees + fleet sightings (best baseline)** | **0.256** | **30%, typically 41 s ahead** |
| World model + fleet sightings | 0.253 | 29% |
| Recurrent classifier + fleet sightings | 0.241 | 28% |
| Logistic regression + fleet sightings | 0.203 | 22% |
| Trees + perfect 600 m view (no parked flag) | 0.288 | 33% |

- **Test A, does the gain survive with fleet sightings only? Passed.** They kept 86% of the gain from the perfect view (95% interval 80% to 94%).
- **Test B, does a world model beat the best baseline by 10%? Failed.** It scored 1.2% lower (95% interval -4.9% to +3.4%), although its imagined futures were now realistic (9.3% standstill against 8.4% true on validation data).

Raw outputs are in [`results/`](results) and the rules in [`protocols/`](protocols).

## Limits

- Simulation only, with tidy traffic data as input. Nothing here tests world models that work from video.
- The fleet is dense, about one taxi per 1.6 km of one-way road. Sensing has no blind spots and sharing has no delay, so the fleet gain is probably optimistic.
- The first fleet world model trained unstably and was replaced before any test scoring. That version is in the [first commit](https://github.com/smhajimirzaei/robotaxi-early-warning/tree/62d77b4/src/superseded).
- Checks marked as follow-ups or extra checks were added after seeing results.

## Run it

Needs Python 3.11 or later on Linux. No GPU is needed.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt && pip install -e ".[dev]"

pytest                                                              # unit tests
python -m robotaxi_warning all --smoke --workspace /tmp/smoke-run   # every step at a tiny size
python -m robotaxi_warning all                                      # the full experiment
```

The full run takes many hours on 4 CPU cores and needs about 16 GB of memory and 20 GB of disk. The steps can also be run one at a time: `simulate`, `build`, `own` (test 1), `fleet` (test 2) and `report`. Simulated data and trained weights are not included, because the code regenerates them.

## Code

| Module in `src/robotaxi_warning/` | What it does |
| --- | --- |
| `simulation.py` | Simulates towns, traffic and the taxi fleet, and logs what each taxi knows |
| `events.py` | Finds stuck events and the moments at which warnings are scored |
| `datasets.py`, `features.py` | Build the arrays and the model inputs |
| `models/own_world_model.py` | Test 1 world model: a recurrent state-space model in 1 s steps |
| `models/fleet_world_model.py` | Test 2 world model: trained on 120 s open-loop rollouts, with categorical progress |
| `models/classifiers.py` | Trees, logistic regression and the recurrent classifier |
| `experiments.py` | Trains and scores every method |
| `evaluation.py` | Average precision, alarm statistics, bootstrap intervals and the pass rule |

The published scores were produced by an earlier script version of this code (the [first commit](https://github.com/smhajimirzaei/robotaxi-early-warning/tree/62d77b4)). This package was checked against it: simulation logs, datasets, features and imagined futures are identical on the samples compared, the first world-model training steps agree to about one part in a million, and the reports in `results/` were generated by this package from the original scores. The full training was not repeated.

## Credits

A project by Morteza Mirzaei, who set the research question and direction. The experiments, code and write-up were produced with [Claude](https://claude.com/claude-code), Anthropic's AI model.

Released under the [MIT license](LICENSE).
