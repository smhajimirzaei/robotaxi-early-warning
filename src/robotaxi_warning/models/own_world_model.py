"""World model for test 1: predicts what one taxi will sense, second by second.

A recurrent state-space model. It is trained without labels to reconstruct the taxi's own
sensors, then rolled forward 70 s many times to imagine what happens next.
"""

import time

import numpy as np
import torch
from torch import nn

from ..config import EGO_DIM, OWN_DIM
from ..features import history
from ..workspace import Split
from .latent import Gaussian, kl_divergence, mlp, stack_gaussians, trip_starts

SEQUENCE = 72  # seconds per training sequence
BURN_IN = 3  # first seconds of a sequence that carry no loss
HORIZON = 70  # seconds imagined
N_FUTURES = 16


class OwnWorldModel(nn.Module):
    n_hidden, n_latent = 192, 24

    def __init__(self):
        super().__init__()
        h, z = self.n_hidden, self.n_latent
        self.encoder = nn.Sequential(nn.Linear(OWN_DIM, 256), nn.SiLU(), nn.Linear(256, 128), nn.SiLU())
        self.cell = nn.GRUCell(z, h)
        self.prior_net = mlp(h, 128, 2 * z)
        self.posterior_net = mlp(h + 128, 128, 2 * z)
        self.decoder = mlp(h + z, 256, OWN_DIM)
        self.motion = mlp(h + z, 128, 2)  # own speed and standstill time

    @staticmethod
    def _gaussian(x: torch.Tensor) -> Gaussian:
        mean, spread = x.chunk(2, -1)
        return Gaussian(mean, 0.1 + nn.functional.softplus(spread))

    def observe(self, x: torch.Tensor, sample: bool = True):
        """Filter a sequence. Returns states (batch, time, h + z), priors and posteriors."""
        encoded = self.encoder(x)
        h = x.new_zeros(len(x), self.n_hidden)
        z = x.new_zeros(len(x), self.n_latent)
        states, priors, posteriors = [], [], []
        for t in range(x.shape[1]):
            h = self.cell(z, h)
            prior = self._gaussian(self.prior_net(h))
            posterior = self._gaussian(self.posterior_net(torch.cat([h, encoded[:, t]], -1)))
            z = posterior.sample() if sample else posterior.mean
            states.append(torch.cat([h, z], -1))
            priors.append(prior)
            posteriors.append(posterior)
        return torch.stack(states, 1), stack_gaussians(priors), stack_gaussians(posteriors)

    def imagine(self, state: torch.Tensor, seconds: int) -> torch.Tensor:
        """Roll forward without observations. Returns motion, shape (batch, seconds, 2)."""
        h, z = state.split([self.n_hidden, self.n_latent], -1)
        motion = []
        for _ in range(seconds):
            h = self.cell(z, h)
            z = self._gaussian(self.prior_net(h)).sample()
            motion.append(self.motion(torch.cat([h, z], -1)))
        return torch.stack(motion, 1)


def _window(split: Split, last_rows: np.ndarray, length: int) -> torch.Tensor:
    rows = last_rows[:, None] + np.arange(-length + 1, 1)
    return torch.from_numpy(np.asarray(split.own[rows], np.float32))


def train_own_world_model(train: Split, seed: int, steps: int, batch: int = 96) -> OwnWorldModel:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = OwnWorldModel()
    lengths = train.trip_lengths
    usable = lengths > SEQUENCE
    starts, spare = trip_starts(lengths)[usable], lengths[usable] - SEQUENCE
    optimiser = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 2e-3, steps)
    weights = torch.ones(OWN_DIM)
    weights[:EGO_DIM] = 6.0

    began = time.time()
    for step in range(steps):
        trip = rng.choice(len(starts), batch, p=spare / spare.sum())
        first = starts[trip] + (rng.random(batch) * spare[trip]).astype(int)
        x = _window(train, first + SEQUENCE - 1, SEQUENCE)
        states, prior, posterior = model.observe(x)
        reconstruction = ((model.decoder(states) - x) ** 2 * weights).sum(-1)
        motion = ((model.motion(states) - x[..., :2]) ** 2).sum(-1) * 6
        # KL balancing with free bits: mostly train the prior towards the posterior.
        prior_loss = kl_divergence(posterior.detach(), prior).clamp(min=1.0)
        posterior_loss = kl_divergence(posterior, prior.detach()).clamp(min=1.0)
        kl = 0.8 * prior_loss + 0.2 * posterior_loss
        loss = 2 * (reconstruction + motion)[:, BURN_IN:].mean() + kl[:, BURN_IN:].mean()
        optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimiser.step()
        schedule.step()
        if step % 500 == 0 or step == steps - 1:
            print(
                f"own world model, seed {seed}, step {step}: reconstruction "
                f"{reconstruction.mean().item():.3f}, KL {prior_loss.mean().item():.3f}, "
                f"{time.time() - began:.0f} s",
                flush=True,
            )
    return model


@torch.no_grad()
def imagine_futures(model: OwnWorldModel, split: Split, rows: np.ndarray, batch: int = 512):
    """Latent state and statistics of the imagined futures at each moment.

    The first statistic is the share of futures that end in a standstill (less than 10 m of
    progress between 30 and 70 s ahead); the third is the mean progress over that period.
    """
    latents, statistics = [], []
    for start in range(0, len(rows), batch):
        x = torch.from_numpy(history(split, rows[start : start + batch]))
        states, _, _ = model.observe(x, sample=False)
        latents.append(states[:, -1].numpy())
        motion = model.imagine(states[:, -1].repeat_interleave(N_FUTURES, 0), HORIZON)
        motion = motion.view(len(x), N_FUTURES, HORIZON, 2)
        speed = motion[..., 0].clamp(min=0) * 10
        still = motion[..., 1].clamp(0, 4) * 30
        progress = speed.cumsum(-1)
        late_progress = progress[..., -1] - progress[..., 29]
        values = [
            (late_progress < 10).float().mean(1),
            (late_progress < 3).float().mean(1),
            late_progress.mean(1),
            late_progress.min(1).values,
            late_progress.median(1).values,
            (still[..., -1] > 30).float().mean(1),
            (still[..., -1] > 50).float().mean(1),
        ]
        for t in range(9, HORIZON, 10):
            values += [
                speed[..., t].mean(1),
                speed[..., t].std(1),
                still[..., t].mean(1),
                still[..., t].max(1).values,
                (speed[..., t] < 0.5).float().mean(1),
                progress[..., t].mean(1),
                progress[..., t].std(1),
            ]
        statistics.append(torch.stack(values, 1).numpy())
    return np.concatenate(latents), np.concatenate(statistics)
