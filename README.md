# Robotaxi early warning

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
- The first fleet world model trained unstably and was replaced before any test scoring. It is kept in `src/superseded/`, with its logs in `results/logs/`.
- Checks marked as follow-ups or extra checks were added after seeing results.

## Run it

Python 3.13 on Linux. No GPU is needed.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
SMOKE=1 ./reproduce.sh all   # tiny run that only checks the code works; its scores mean nothing
./reproduce.sh all           # or: local, fleet
```

The full run takes many hours on 4 CPU cores and needs about 16 GB of memory and 15 GB of disk. Simulated data and model weights are not included, because the script regenerates them in `work/`.

## Code

| File in `src/` | What it does |
| --- | --- |
| `sim_local.py`, `sim_route_view.py`, `sim_fleet.py` | Simulate the same traffic, logging own sensors, plus a perfect 600 m view, plus fleet sightings |
| `events.py` | Finds stuck events and the moments to score |
| `prep_local.py`, `prep_fleet.py` | Build the arrays for tests 1 and 2 |
| `wm_local.py`, `score_local.py`, `eval_local.py` | Test 1: world model and recurrent classifier, other scorers, evaluation |
| `route_view_check.py` | Test 1 follow-up with the perfect route view |
| `test_a.py` | Test A: trees with own, fleet and perfect views |
| `wm_fleet.py`, `test_b.py` | Test B: world model, baselines and scorers |
| `extra_checks.py` | Fleet follow-up with few labels and no labels |
| `eval_fleet.py` | Fleet evaluation with bootstrap intervals |
