"""Made-up populations. Each is ``(key, N, m) -> f32[N, m]``: what each option is worth to each
voter, every voter scaled to mean 0 and standard deviation 1 over the options, so that adding up
values across people is one person, one unit (a convention, and it matters: see PROPERTIES.md)."""
from __future__ import annotations

import jax
import jax.numpy as jnp


def standardise(v):
    v = v - v.mean(1, keepdims=True)
    return v / jnp.maximum(v.std(1, keepdims=True), 1e-6)


def impartial(key, N, m):
    """Nobody has anything in common with anybody (impartial culture). The hardest case for majorities."""
    return standardise(jax.random.normal(key, (N, m)))


def spatial(key, N, m):
    """Voters and options are points in a plane; nearer is better."""
    a, b = jax.random.split(key)
    x, y = jax.random.normal(a, (N, 1, 2)), jax.random.normal(b, (1, m, 2))
    return standardise(-jnp.sqrt(((x - y) ** 2).sum(-1)))


def polarised(key, N, m, minority=0.35):
    """Two camps, each with its own tastes and a little variety inside."""
    a, b, c = jax.random.split(key, 3)
    camp = (jax.random.permutation(a, N) < jnp.round(minority * N)).astype(jnp.int32)
    return standardise(jax.random.normal(b, (2, m))[camp] + 0.5 * jax.random.normal(c, (N, m)))


def common(key, N, m, noise=3.0):
    """There is a right answer (option 0 is best by one unit), and everybody sees it through a lot of
    noise of their own. Condorcet's jury."""
    return standardise(jnp.zeros((N, m)).at[:, 0].set(1.0) + noise * jax.random.normal(key, (N, m)))


POPULATIONS = {"impartial": impartial, "spatial": spatial, "polarised": polarised}
