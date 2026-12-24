"""A velocity read on a clock that is ahead of the run's."""

from __future__ import annotations

import equinox as eqx
from jax.typing import ArrayLike
from jaxtyping import Array, Float

from tracerax._src._validate import as_floating
from tracerax._src.velocity.uniform import Velocity
from tracerax._typing import ScalarLike
from tracerax.exceptions import ValidationError


__all__ = [
    "time_shifted",
]


class _TimeShifted(eqx.Module):
    """uₛ(t, x) = u(t₀ + t, x)."""

    velocity: Velocity
    offset: Float[Array, ""]

    def __call__(
        self,
        t: ScalarLike | Float[ArrayLike, "*#particle"],
        position: Float[Array, "particle axis"],
    ) -> Float[Array, "particle axis"]:
        # t₀ + t, the time on the velocity's own clock
        time = self.offset + t
        return self.velocity(time, position)


def time_shifted(velocity: Velocity, offset: ScalarLike) -> Velocity:
    """A velocity read on a clock that is ``offset`` ahead of the run's.

    uₛ(t, x) = u(t₀ + t, x)

    A run can then start at 0 while its wind keeps its own clock, such as the
    seconds of a met file; the particles' release times are on the run's clock.
    `tracerax.advect.integrate` refuses a start time that the positions' dtype
    cannot resolve; the shift removes that refusal, not the rounding of t₀ + t.
    In float32 a velocity on Unix-epoch seconds is still read to about 128 s, so
    give it a clock near the run.

    Args:
        velocity: u(t, x) [m s⁻¹], on its own clock.
        offset: t₀, the time on the velocity's clock at which the run's clock
            reads 0 [s]. It is an array leaf of the result, so it may be traced
            and a gradient reaches it.

    Returns:
        The velocity on the run's clock.

    Raises:
        ValidationError: If the offset is not a scalar.

    Examples:
        >>> import jax.numpy as jnp
        >>> from tracerax.velocity import time_shifted, uniform_in_space
        >>> gust = uniform_in_space(lambda t: jnp.array([2.0 + 0.1 * t, 0.0]))
        >>> position = jnp.zeros((3, 2))
        >>> time_shifted(gust, 10.0)(20.0, position)[:, 0].tolist()
        [5.0, 5.0, 5.0]
    """
    start = as_floating(offset)
    if start.shape != ():
        raise ValidationError(f"'offset' must be a scalar, got shape {start.shape}")
    return _TimeShifted(velocity, start)
