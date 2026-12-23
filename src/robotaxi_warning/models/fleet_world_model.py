"""World model for test 2: predicts the taxi's progress and what the fleet will see.

It works in 5 s steps. After 40 s of context it is trained on open-loop rollouts of 120 s, so
the training loss directly measures the quality of its imagined futures. Progress per step is a
categorical variable, which lets the model represent "keeps moving or stands still".
"""

import time

import numpy as np
import torch
from torch import nn
from torch.nn.functional import cross_entropy, softplus

from ..config import EGO_DIM, FLEET_COLUMNS, FLEET_DIM, HISTORY, N_SEGMENTS, OWN_DIM
from ..workspace import Split
from .latent import Gaussian, kl_divergence, mlp, stack_gaussians, trip_starts

STEP = 5  # seconds per model step
N_CONTEXT = HISTORY // STEP
N_FUTURE = 24
N_FUTURES = 16  # imagined futures per moment
INPUT_DIM = OWN_DIM + EGO_DIM + FLEET_DIM

# Progress per step in metres: bin edges, and the value each bin stands for.
PROGRESS_EDGES = torch.tensor([0.25, 1, 2.5, 5, 8, 12, 16, 20, 25, 30, 35, 40, 45, 50, 60.0])
PROGRESS_VALUES = torch.tensor(
    [0, 0.6, 1.7, 3.7, 6.5, 10, 14, 18, 22.5, 27.5, 32.5, 37.5, 42.5, 47.5, 55, 65.0]
)
N_BINS = len(PROGRESS_VALUES)
# count, speed, standstill, age, seen: brought to a similar range
FLEET_SCALE = np.tile(np.array([1 / 3, 1 / 3, 0.5, 0.2, 1], np.float32), N_SEGMENTS)


class FleetWorldModel(nn.Module):
    """Recurrent latent model with an autoregressive progress token.

    In each step the recurrent state is updated from the last latent and progress token, a new
    latent is drawn (from the prior, or from the posterior when an observation is available), and
    progress and observation are predicted from both.
    """

    n_hidden, n_latent, n_token = 256, 32, 32

    def __init__(self):
        super().__init__()
        h, z, k = self.n_hidden, self.n_latent, self.n_token
        self.encoder = nn.Sequential(nn.Linear(INPUT_DIM, 384), nn.SiLU(), nn.Linear(384, 192), nn.SiLU())
        self.token = nn.Embedding(N_BINS, k)
        self.cell = nn.GRUCell(z + k, h)
        self.prior_net = mlp(h, 128, 2 * z)
        self.posterior_net = mlp(h + 192, 128, 2 * z)
        self.progress = mlp(h + z, 192, N_BINS)
        self.decoder = mlp(h + z + k, 256, INPUT_DIM)

    @staticmethod
    def _gaussian(x: torch.Tensor) -> Gaussian:
        # A bounded mean and a floor on the spread keep the posterior close to the prior.
        mean, spread = x.chunk(2, -1)
        return Gaussian(3 * torch.tanh(mean / 3), 0.3 + softplus(spread))

    def step(self, h, z, token, encoded=None, sample=True):
        h = self.cell(torch.cat([z, self.token(token)], -1), h)
        prior = self._gaussian(self.prior_net(h))
        posterior = prior
        if encoded is not None:
            posterior = self._gaussian(self.posterior_net(torch.cat([h, encoded], -1)))
        z = posterior.sample() if sample else posterior.mean
        return h, z, prior, posterior

    def observe(self, x, tokens, sample=False):
        """Filter the context. Returns states (batch, step, h + z), priors and posteriors."""
        encoded = self.encoder(x)
        h = x.new_zeros(len(x), self.n_hidden)
        z = x.new_zeros(len(x), self.n_latent)
        token = torch.zeros_like(tokens[:, 0])
        states, priors, posteriors = [], [], []
        for t in range(x.shape[1]):
            h, z, prior, posterior = self.step(h, z, token, encoded[:, t], sample)
            token = tokens[:, t]
            states.append(torch.cat([h, z], -1))
            priors.append(prior)
            posteriors.append(posterior)
        return torch.stack(states, 1), stack_gaussians(priors), stack_gaussians(posteriors)

    def roll_forward(self, state, last_token, true_tokens):
        """Open-loop states, given the true progress of each past step but no observations."""
        h, z = state.split([self.n_hidden, self.n_latent], -1)
        token, states = last_token, []
        for t in range(true_tokens.shape[1]):
            h, z, _, _ = self.step(h, z, token)
            states.append(torch.cat([h, z], -1))
            token = true_tokens[:, t]
        return torch.stack(states, 1)

    def imagine(self, state, token, n_steps):
        """Sample futures, feeding back the model's own progress. Returns metres per step."""
        h, z = state.split([self.n_hidden, self.n_latent], -1)
        tokens = []
        for _ in range(n_steps):
            h, z, _, _ = self.step(h, z, token)
            probabilities = self.progress(torch.cat([h, z], -1)).softmax(-1)
            token = torch.multinomial(probabilities, 1)[:, 0]
            tokens.append(token)
        return PROGRESS_VALUES[torch.stack(tokens, 1)]


def model_inputs(split: Split, rows: np.ndarray) -> np.ndarray:
    """Own sensors, ego state averaged over the last step, and the scaled fleet view."""
    lags = [np.asarray(split.own[np.maximum(rows - lag, 0)], np.float32) for lag in range(STEP)]
    ego_mean = np.mean([x[..., :EGO_DIM] for x in lags], axis=0)
    fleet = np.asarray(split.look_ahead[rows][..., FLEET_COLUMNS], np.float32) * FLEET_SCALE
    # Half precision keeps results identical to the published run.
    return np.concatenate([lags[0], ego_mean.astype(np.float16), fleet.astype(np.float16)], -1)


def sequences(split: Split, rows: np.ndarray, n_future: int, trip_ends: np.ndarray | None = None):
    """Context up to ``rows`` and ``n_future`` steps after it: inputs, progress tokens and mask.

    Steps beyond the end of a trip repeat the last context step and are masked out.
    """
    steps = rows[:, None] + STEP * np.arange(-N_CONTEXT + 1, n_future + 1)
    valid = np.ones(steps.shape, bool) if trip_ends is None else steps < trip_ends[:, None]
    steps = np.where(valid, steps, rows[:, None])
    x = model_inputs(split, steps.ravel()).reshape(*steps.shape, -1)
    progress = split.distance[steps] - split.distance[np.maximum(steps - STEP, 0)]
    tokens = torch.bucketize(torch.from_numpy(progress).float().clamp(min=0), PROGRESS_EDGES)
    return torch.from_numpy(x), tokens, torch.from_numpy(valid)


@torch.no_grad()
def open_loop_loss(model: FleetWorldModel, split: Split) -> float:
    """Negative log-likelihood of true progress over the next 120 s, on a sample of moments."""
    # This also resets the global random state during training. It is kept because the published
    # models were trained this way.
    torch.manual_seed(0)
    x, tokens, _ = sequences(split, split.moments.row[::97], N_FUTURE)
    context, future = tokens.split([N_CONTEXT, N_FUTURE], 1)
    states, _, _ = model.observe(x[:, :N_CONTEXT], context)
    rollout = model.roll_forward(states[:, -1], context[:, -1], future)
    return cross_entropy(model.progress(rollout).flatten(0, 1), future.flatten()).item()


def train_fleet_world_model(
    train: Split, val: Split, seed: int, steps: int, batch: int = 96
) -> FleetWorldModel:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = FleetWorldModel()
    lengths = train.trip_lengths
    usable = lengths > 110
    starts, lengths = trip_starts(lengths)[usable], lengths[usable]
    spare = lengths - 60.0
    optimiser = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 1.5e-3, steps)
    weights = torch.ones(INPUT_DIM)
    weights[:EGO_DIM] = 4
    weights[OWN_DIM : OWN_DIM + EGO_DIM] = 4
    weights[OWN_DIM + EGO_DIM :] = 2

    def progress_loss(states, tokens):
        logits = model.progress(states).flatten(0, 1)
        return cross_entropy(logits, tokens.flatten(), reduction="none").view(tokens.shape)

    def reconstruction_loss(states, tokens, x):
        predicted = model.decoder(torch.cat([states, model.token(tokens)], -1))
        return ((predicted - x) ** 2 * weights).sum(-1)

    began = time.time()
    for step in range(steps):
        trip = rng.choice(len(starts), batch, p=spare / spare.sum())
        rows = starts[trip] + HISTORY + (rng.random(batch) * spare[trip]).astype(int)
        x, tokens, valid = sequences(train, rows, N_FUTURE, (starts + lengths)[trip])
        x_context, x_future = x.split([N_CONTEXT, N_FUTURE], 1)
        context, future = tokens.split([N_CONTEXT, N_FUTURE], 1)
        mask = valid[:, N_CONTEXT:].float()

        states, prior, posterior = model.observe(x_context, context, sample=True)
        kl = 0.8 * kl_divergence(posterior.detach(), prior) + 0.2 * kl_divergence(posterior, prior.detach())
        filtering = progress_loss(states, context) + 0.1 * reconstruction_loss(states, context, x_context)
        context_loss = (filtering + 0.2 * kl)[:, 1:].mean()

        rollout = model.roll_forward(states[:, -1], context[:, -1], future)
        future_progress = (progress_loss(rollout, future) * mask).sum() / mask.sum()
        future_scene = (reconstruction_loss(rollout, future, x_future) * mask).sum() / mask.sum()

        loss = context_loss + 4 * future_progress + 0.05 * future_scene
        optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimiser.step()
        schedule.step()
        if step % 500 == 0 or step == steps - 1:
            print(
                f"fleet world model, seed {seed}, step {step}: open-loop progress loss "
                f"{future_progress.item():.4f} (validation {open_loop_loss(model, val):.4f}), "
                f"{time.time() - began:.0f} s",
                flush=True,
            )
    return model


# Positions of two statistics returned by ``imagine_futures``.
LATE_STANDSTILL = 0  # share of futures with under 10 m of progress from 30 to 70 s ahead
ANY_STUCK_EVENT = 19  # share of futures with under 10 m in some 90 s window starting 10 to 30 s ahead


@torch.no_grad()
def imagine_futures(model: FleetWorldModel, split: Split, rows: np.ndarray, batch: int = 512):
    """Latent state and statistics of the imagined futures at each moment."""
    latents, statistics = [], []
    for start in range(0, len(rows), batch):
        x, tokens, _ = sequences(split, rows[start : start + batch], 0)
        states, _, _ = model.observe(x, tokens)
        latents.append(states[:, -1].numpy())
        progress = model.imagine(
            states[:, -1].repeat_interleave(N_FUTURES, 0),
            tokens[:, -1].repeat_interleave(N_FUTURES, 0),
            N_FUTURE,
        ).view(len(x), N_FUTURES, N_FUTURE)
        total = progress.cumsum(-1)
        position = torch.cat([torch.zeros(len(x), N_FUTURES, 1), total], -1)

        late = position[..., 14] - position[..., 6]
        values = [(late < 10).float().mean(1)]
        for t in range(2, 13, 2):  # progress over 40 s windows
            window = position[..., t + 8] - position[..., t]
            values += [(window < 10).float().mean(1), window.mean(1), window.min(1).values]
        stuck_window = position[..., 18:] - position[..., :-18]  # 90 s
        values.append((stuck_window[..., 2:].min(-1).values < 10).float().mean(1))
        for t in (1, 3, 5, 7, 9, 11, 13, 17, 23):
            values += [
                progress[..., t].mean(1),
                (progress[..., t] < 1).float().mean(1),
                total[..., t].mean(1),
                total[..., t].std(1),
            ]
        statistics.append(torch.stack(values, 1).numpy())
    return np.concatenate(latents), np.concatenate(statistics)


def standstill_calibration(split: Split, statistics: np.ndarray) -> tuple[float, float]:
    """Predicted and true share of moments with a standstill 30 to 70 s ahead."""
    rows = split.moments.row
    true = split.distance[rows + 70] - split.distance[rows + 30] < 10
    return float(statistics[:, LATE_STANDSTILL].mean()), float(true.mean())
