# Stage 0 protocol, robotaxi early warning (written 2026-12-23 before any model was trained)
Simulator: SUMO 1.29, random towns. 12 robotaxis per run, 40 min logged per run (first 2 min dropped).
Splits: train 160 runs in towns 0-15; validation 24 runs in towns 100-105; test-unseen 72 runs in towns 200-211; test-seen 24 runs in towns 0-15 with new traffic.
Event: progress under 10 m in 90 s. Label at t: an event starts in [t+10, t+60] s. Scored moments: the taxi moved at least 10 m in the last 20 s, is not already in an event and none starts within 9 s. Moments are thinned to every 5 s for test.
Inputs, the same for all methods: 16 ego/leader/signal features + a 10x6 grid (100 m x 30 m) of vehicle count, speed, stationary time and heading; 40 s of history at 1 Hz.
Methods
- logistic regression and gradient-boosted trees on the current frame, 10 s and 40 s means, and change over 10 s
- recurrent classifier (GRU) trained on labels only
- world model: recurrent stochastic latent model trained to predict future observations on all training runs without labels; then (a) label-free: share of imagined 60 s futures that end in a long standstill; (b) PRIMARY: a small classifier on its latent state plus statistics of its imagined futures. Same labels as the baselines.
- control: the classifier of (b) without the imagined futures (latent state only)
Selection: validation average precision only. 3 training seeds for neural models, scores averaged over seeds per method.
Primary metric: average precision, test-unseen. Compared with the best baseline as chosen on VALIDATION. Bootstrap over test runs, 1000 draws.
PASS: relative gain >= 10% and 95% interval above 0. FAIL: upper end of interval < 10%. Otherwise INCONCLUSIVE.
Secondary: seen towns; labels from only 5% of training runs (8 runs); events caught at one false alarm per taxi-hour (alarms within 60 s merged) and median lead time.
Added before any training: a further secondary method, gradient-boosted trees on the raw features plus the imagined-future statistics, which shows directly whether imagination adds information to the best simple model.

Exploratory addition (2026-12-23, AFTER seeing the main result): trees with extra inputs describing the next 600 m of the route (vehicle count, speed, standing time, parked-in-lane count per 50 m). Purpose: to see whether events are foreseeable at all when the 80 m sensor limit is removed. Not part of the pass rule.
