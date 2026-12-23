"""Pieces shared by the two world models."""

from typing import NamedTuple

import torch
from torch import nn


class Gaussian(NamedTuple):
    """Diagonal Gaussian over the stochastic latent state."""

    mean: torch.Tensor
    std: torch.Tensor

    def sample(self) -> torch.Tensor:
        return self.mean + self.std * torch.randn_like(self.std)

    def detach(self) -> "Gaussian":
        return Gaussian(self.mean.detach(), self.std.detach())


def stack_gaussians(steps: list[Gaussian]) -> Gaussian:
    """Combine one Gaussian per time step into one with a time axis."""
    return Gaussian(*(torch.stack(part, 1) for part in zip(*steps)))


def kl_divergence(q: Gaussian, p: Gaussian) -> torch.Tensor:
    ratio = (q.std**2 + (q.mean - p.mean) ** 2) / (2 * p.std**2)
    return (torch.log(p.std / q.std) + ratio - 0.5).sum(-1)


def mlp(n_in: int, n_hidden: int, n_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, n_hidden), nn.SiLU(), nn.Linear(n_hidden, n_out))


def trip_starts(lengths):
    """First row of each trip in the concatenated per-second arrays."""
    return lengths.cumsum() - lengths
