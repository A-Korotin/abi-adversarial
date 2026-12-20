"""Minimize a vector loss using mirrored evolution strategies or exact gradients."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
from scipy.stats import rankdata

SEED_STOP = 2**31 - 1
ADAM_EPSILON = 1e-8


@dataclass(frozen=True)
class SearchConfig:
    """ES steps, even batch size, common replicates, perturbation std and learning rate."""

    iterations: int = 25
    population: int = 12
    train_replicates: int = 3
    sigma: float = 0.3
    lr: float = 0.08

    def __post_init__(self):
        for count in (self.iterations, self.population, self.train_replicates):
            if not isinstance(count, (int, np.integer)) or count < 1:
                raise ValueError("Search counts must be positive integers")
        if self.population % 2:
            raise ValueError("Mirrored sampling requires an even population")
        if (
            not np.isfinite([self.sigma, self.lr]).all()
            or min(self.sigma, self.lr) <= 0
        ):
            raise ValueError("sigma and lr must be finite and positive")


class AdamState(NamedTuple):
    """First and second moments of the gradient, same shape as parameters."""

    first: Any
    second: Any


def adam_step(
    theta, gradient, state: AdamState, step: int, lr: float, xp=np
) -> tuple[Any, AdamState]:
    """Functional Adam update with fixed original decay rates and one-based step."""
    first = 0.9 * state.first + 0.1 * gradient
    second = 0.999 * state.second + 0.001 * gradient * gradient
    update = (
        lr
        * (first / (1 - 0.9**step))
        / (xp.sqrt(second / (1 - 0.999**step)) + ADAM_EPSILON)
    )
    return theta - update, AdamState(first, second)


def mirrored_noise(
    rng: np.random.Generator, population: int, dimension: int
) -> np.ndarray:
    """Draw half a batch of normals, then append their negatives."""
    if population < 2 or population % 2:
        raise ValueError("Expected an even population >= 2")
    noise = rng.standard_normal((population // 2, dimension))
    return np.concatenate([noise, -noise])


def centered_ranks(losses: np.ndarray) -> np.ndarray:
    """Map losses to [-0.5, 0.5], averaging tied ranks."""
    if losses.ndim != 1 or losses.size < 2 or not np.isfinite(losses).all():
        raise ValueError("Expected at least two finite scalar losses")
    return (rankdata(losses) - 1) / (len(losses) - 1) - 0.5


def estimate_gradient(
    noise: np.ndarray, losses: np.ndarray, sigma: float
) -> np.ndarray:
    """Average rank-weighted perturbations across candidates."""
    return (centered_ranks(losses)[:, None] * noise).mean(0) / sigma


def replicate_stream(seed: int, *, validation: bool = False) -> np.random.Generator:
    """Use separate deterministic streams for training and held-out comparisons."""
    return np.random.default_rng([seed, 2 if validation else 1])


def minimize_es(
    loss: Callable[[np.ndarray, np.ndarray], float],
    initial: np.ndarray,
    config: SearchConfig,
    seed: int = 0,
) -> tuple[np.ndarray, list[float]]:
    """Minimize loss(candidate, common_seeds). History records raw batch means."""
    rng = np.random.default_rng(seed)
    training = replicate_stream(seed)
    theta = np.array(initial, dtype=float, copy=True)
    state = AdamState(np.zeros_like(theta), np.zeros_like(theta))
    history = []
    for step in range(1, config.iterations + 1):
        seeds = training.integers(0, SEED_STOP, config.train_replicates)
        noise = mirrored_noise(rng, config.population, len(theta))
        losses = np.array(
            [loss(theta + config.sigma * direction, seeds) for direction in noise]
        )
        gradient = estimate_gradient(noise, losses, config.sigma)
        theta, state = adam_step(theta, gradient, state, step, config.lr)
        history.append(float(losses.mean()))
    return theta, history


def minimize_gradient(
    gradient: Callable, initial: Any, steps: int, lr: float, xp=np
) -> Any:
    """Apply Adam to a supplied gradient, retaining arrays on the chosen backend."""
    if (
        not isinstance(steps, (int, np.integer))
        or steps < 1
        or not np.isfinite(lr)
        or lr <= 0
    ):
        raise ValueError("Expected positive steps and finite positive lr")
    theta = xp.asarray(initial)
    state = AdamState(xp.zeros_like(theta), xp.zeros_like(theta))
    for step in range(1, steps + 1):
        theta, state = adam_step(theta, gradient(theta), state, step, lr, xp)
    return theta
