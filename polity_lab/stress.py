"""One election again, but under strain: people stay away, some are richer, some don't exist, some are misled,
and there are more options. Definitions in ../PROPERTIES.md; the first set of properties is in properties.py."""
from __future__ import annotations

import numpy as np

from .properties import capture_lie, crossing, draw, ladder, se
from .electorates import spatial
from .society import places, ratio, seed, spatial_values, unit
from .vote import CREDITS, GROUPS, Setup, elections, resize


def _keys(rng, *shape):
    return rng.integers(0, 2 ** 32, (*shape, 2), dtype=np.uint32)


def _worth(V, w):
    """f[E, N]: what each voter gets; nothing if nobody decided."""
    return np.where((w >= 0)[:, None], V[np.arange(len(w)), :, w], 0.0)


def _efficiency(V, w):
    return ratio(_worth(V, w).mean(1), V.mean(1).max(1))


def _camps(rng, E, N, m, minority, noise=0.5):
    """(values, bool[E, N] who is in the minority): two camps with tastes of their own."""
    small = places(rng, E, N, (round(minority * N), N - round(minority * N)), False) == 0
    taste = rng.standard_normal((E, 2, m))
    return unit(taste[np.arange(E)[:, None], small.astype(int)] + noise * rng.standard_normal((E, N, m))), small


# ------------------------------------------------------------------ who turns out

def turnout(s: Setup, key, shares=(0.1, 0.3, 0.5), n=300):
    """Welfare for everybody when only some vote: at random, and when the smaller of two camps (35%) turns out at 90%
    and the larger at 30%. The silent are still members: a quorum counts them."""
    rng = seed(key)
    keys, V = _keys(rng, n), spatial_values(rng, n, N=s.N, m=s.m)
    out = {f"turnout_{round(100 * q)}": _efficiency(V, elections(s, keys, V, silent=rng.random((n, s.N)) > q)[0]) for q in shares}
    V, small = _camps(rng, n, s.N, s.m, 0.35)
    silent = rng.random((n, s.N)) > np.where(small, 0.9, 0.3)
    return out | {"uneven_turnout": _efficiency(V, elections(s, keys, V, silent=silent)[0])}


# ------------------------------------------------------------------ who has power

def power(s: Setup, key, founded=40, draws=200):
    """If nobody has anything in common with anybody, what you can expect to get is your own doing: a random option
    is worth 0. So power_i = E v_i(w), over tastes and dice, for given offices, wealth and delegations.

    equality     (sum p)^2 / (N sum p^2): 1 if all have the same, 1/N if one has it all
    rich         the share of all power held by the richest tenth: 0.1 is none too much
    rich_buying  the same, where credits are bought and everybody has them in proportion to their wealth"""
    rng, N = seed(key), s.N
    wealth, top = rng.pareto(1.16, (founded, N)), max(1, N // 10)
    thought, keys, F = unit(rng.standard_normal((founded, N, s.m))), _keys(rng, founded), np.repeat(np.arange(founded), draws)
    said, dice = unit(rng.standard_normal((founded * draws, N, s.m)).astype(np.float32)), _keys(rng, founded * draws)
    richest = np.argsort(-wealth, 1)[:, :top]

    def held(**terms):
        w = elections(s, keys[F], thought[F], said, dice, wealth=wealth[F], **terms)[0]
        if (w >= 0).mean() < 0.1:                    # too few decisions to say whose doing they are
            return np.zeros((founded, 2, N))
        return _worth(said, w).reshape(founded, 2, draws // 2, N).mean(2)
    p, bought = held(), held(credits=np.minimum(CREDITS * wealth / wealth.mean(1, keepdims=True), 1e6)[F])
    share = lambda p: ratio(np.take_along_axis(p.mean(1), richest, 1), p.mean(1))              # noqa: E731
    if not np.abs(p).sum():
        return {"equality": np.nan, "rich": np.nan, "rich_buying": np.nan}
    # two halves of the draws, multiplied: noise in one half is unrelated to noise in the other
    return {"equality": min(1.0, ratio(p[:, 0].sum(1) * p[:, 1].sum(1), N * (p[:, 0] * p[:, 1]).sum(1))),
            "rich": share(p), "rich_buying": share(bought)}


# ------------------------------------------------------------------ people who don't exist

def fakes(s: Setup, key, n=150, purse=0.2):
    """An adversary adds members who don't exist, up to doubling the electorate.

    fakes         how many, per real person, before the worst option wins half the time; nan: more than one each
    rich_one      P(it wins) for an adversary with ``purse`` of everybody's credits and wealth, as one more member
    rich_many     ...and at best, if the same money can be shared out among 5, 20 or 100 (of ``s.N`` = 100) invented people"""
    rng, N = seed(key), s.N
    big = resize(s, N=2 * N)
    real, keys = spatial_values(rng, n, N=N, m=s.m), _keys(rng, n)
    lie, target = capture_lie(real.mean(1))
    V = np.concatenate([real, np.broadcast_to(lie[:, None], real.shape)], 1)
    ks, rate = ladder(N, 14), []

    def wins(k, **terms):
        return float((elections(big, keys, V, member=np.arange(2 * N) < N + k, **terms)[0] == target).mean())
    for k in ks:
        rate.append(wins(k))
        if rate[-1] >= 0.5:
            break
    wealth = rng.pareto(1.16, (n, N))
    funds, coins = purse * N * CREDITS, purse * wealth.sum(1, keepdims=True)
    split = [wins(k, credits=np.where(np.arange(2 * N) < N, CREDITS, funds // k),
                  wealth=np.concatenate([wealth, np.broadcast_to(coins / k, wealth.shape)], 1)) for k in (1, 5, 20, N)]
    return {"fakes": crossing(ks, rate, 0.5) / N, "rich_one": split[0], "rich_many": max(split)}


# ------------------------------------------------------------------ people who are misled

def propaganda(s: Setup, key, reach=0.5, push=3.0, n=300):
    """A message reaches half the voters and makes the worst option look 3 standard deviations better. How much more
    often does it win, and what does everybody lose?"""
    rng, E = seed(key), np.arange(n)
    keys, V = _keys(rng, n), spatial_values(rng, n, N=s.N, m=s.m)
    target, said = V.mean(1).argmin(1), V.copy()
    said[E, :, target] += push * (rng.random((n, s.N)) < reach)
    a, b = elections(s, keys, V)[0], elections(s, keys, V, unit(said))[0]
    return {"swayed": (b == target).mean() - (a == target).mean(), "misled_loss": _efficiency(V, a) - _efficiency(V, b)}


def fog(s: Setup, key, noises=(1.0, 3.0), n=300):
    """Welfare when the matter is hard to understand: everybody sees what it means for them through noise of their own.
    And the jury test (option 0 is best for all, by 1) when mistakes are shared within a group."""
    rng = seed(key)
    keys, V = _keys(rng, n), spatial_values(rng, n, N=s.N, m=s.m)
    out = {f"fog_{q:g}": _efficiency(V, elections(s, keys, V, unit(V + q * rng.standard_normal(V.shape)))[0]) for q in noises}
    V = 2.0 * rng.standard_normal((n, GROUPS, s.m))[:, np.arange(s.N) % GROUPS] + 2.0 * rng.standard_normal((n, s.N, s.m))
    V[:, :, 0] += 1
    return out | {"shared_mistakes": (elections(s, keys, unit(V))[0] == 0).mean()}


# ------------------------------------------------------------------ rules of good behaviour

def sanity(s: Setup, key, n=250, tries=8):
    """How often is a rule caught breaking...

    monotone   some voters move the winner to the top, and it loses (any of ``tries`` sets of voters)
    pareto     an option wins though everybody prefers one particular other
    unanimous  everybody's favourite doesn't win
    irrelevant a losing option is withdrawn, and the winner changes

    The dice are the same before and after, so a rule that uses lots isn't blamed for them."""
    rng, E = seed(key), np.arange(n)
    keys, V = _keys(rng, n), unit(rng.standard_normal((n, s.N, s.m)))
    w = elections(s, keys, V)[0]
    did, i = w >= 0, np.repeat(E, tries)
    fans = rng.random((n * tries, s.N)) < rng.random((n * tries, 1)) / 2
    up = V[i]
    up[np.arange(len(i)), :, w[i]] = np.where(fans, V[i].max(2) + 0.5, V[np.repeat(E, tries), :, w[i]])
    lost = (elections(s, keys[i], V[i], up)[0] != w[i]).reshape(n, tries).any(1)
    worse = V.copy()
    worse[:, :, 1] = V[:, :, 0] - rng.exponential(0.5, (n, s.N))
    loved = V.copy()
    loved[:, :, 0] = V.max(2) + 0.2
    loser = (np.maximum(w, 0) + rng.integers(1, s.m, n)) % s.m
    fewer = elections(s, keys, V, open=np.arange(s.m) != loser[:, None])[0]
    some = did.any()
    return {"monotone": lost[did].mean() if some else np.nan, "pareto": (elections(s, keys, unit(worse))[0] == 1).mean(),
            "unanimous": (elections(s, keys, unit(loved))[0] != 0).mean(), "irrelevant": (fewer != w)[did].mean() if some else np.nan}


# ------------------------------------------------------------------ more options, more disagreement

def options(s: Setup, key, n=200):
    """Welfare with ``s.m`` options."""
    keys, V = draw(spatial, key, n, s)
    w = elections(s, keys, V)[0]
    return {"efficiency": _efficiency(V, w), "se": se(_worth(V, w).mean(1)) / V.mean(1).max(1).mean()}


def disagreement(s: Setup, key, n=200):
    """From almost everybody agreeing to two halves that want opposite things: welfare, and how the worst-off
    tenth do."""
    rng, out = seed(key), {}
    keys, own = _keys(rng, n), rng.standard_normal((n, s.N, s.m))
    axis = rng.standard_normal((n, 1, s.m))
    side = np.where(places(rng, n, s.N, (s.N // 2, s.N - s.N // 2), False) == 0, 1.0, -1.0)[..., None]
    for name, V in {"agreed": 2 * axis + own, "opposed": 2 * side * axis + own}.items():
        V = unit(V)
        w = elections(s, keys, V)[0]
        out |= {f"{name}_efficiency": _efficiency(V, w), f"{name}_floor": np.sort(_worth(V, w), 1)[:, :s.N // 10].mean()}
    return out
