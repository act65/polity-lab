"""Properties of a mechanism, each a number (or a few) with a definition: see ../PROPERTIES.md.

All take ``(setup, key, ...)`` and return a dict of arrays, estimated over random electorates.
``setup`` is static, so each distinct one compiles once. Welfare is measured on what voters
really want, whatever they say.
"""
from __future__ import annotations

import functools
import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np

import polity
from polity import Choice, Fund, Polity, Schema, Settings

from .electorates import common, impartial, spatial, standardise
from .vote import CREDITS, GROUPS, STYLE, Setup, elections, resize

LIMIT = 50          # electorates at a time where the lab does its own vmapping


def over(f, key, n):
    """``f(key)`` for n keys, a batch at a time."""
    ks = jax.random.split(key, n)
    parts = [f(ks[i:i + LIMIT]) for i in range(0, n, LIMIT)]
    return jax.tree_util.tree_map(lambda *x: np.concatenate([np.asarray(y) for y in x]), *parts)


def se(x):
    return float(np.std(x) / max(len(x), 1) ** 0.5)


@functools.partial(jax.jit, static_argnums=(0, 2, 3))
def _draw(population, keys, N, m):
    return jax.vmap(lambda k: population(k, N, m))(keys)


def draw(population, key, n, s):
    """(keys for the elections, f32[n, N, m])"""
    a, b = jax.random.split(key)
    return np.asarray(jax.random.split(a, n)), np.asarray(_draw(population, jax.random.split(b, n), s.N, s.m))


# ------------------------------------------------------------------ reference points

def condorcet_winner(V):
    """The option that beats every other head to head, or -1."""
    m = V.shape[1]
    wins = (V[:, :, None] > V[:, None, :]).sum(0)
    beats = (wins > wins.T) | jnp.eye(m, dtype=bool)
    return jnp.where(beats.all(1).any(), jnp.argmax(beats.all(1)), -1)


def veto_core(V):
    """bool[m]: the proportional veto core (Moulin 1981), by trying every set B of options that a
    group T might prefer to c: T blocks c if m |T| > N (m - |B|)."""
    N, m = V.shape
    B = jnp.array(list(itertools.product([False, True], repeat=m)))                    # [2^m, m]
    better = V[:, None, :] > V[:, :, None]                                              # [N, c, b]
    T = (better[:, :, None, :] | ~B[None, None]).all(-1).sum(0)                         # [c, 2^m]
    size = B.sum(1)
    return ~((m * T > N * (m - size)) & (size > 0)).any(1)


@jax.jit
def _reference(V):
    return jax.vmap(condorcet_winner)(V), jax.vmap(veto_core)(V)


# ------------------------------------------------------------------ 1. is the outcome any good?

def quality(s, key, population, n=400):
    keys, V = draw(population, key, n, s)
    w, E = elections(s, keys, V)[0], np.arange(n)
    cw, core = (np.concatenate(x) for x in zip(*(map(np.asarray, _reference(V[i:i + LIMIT])) for i in range(0, n, LIMIT))))
    mine = np.where((w >= 0)[:, None], V[E, :, w], 0.0)          # undecided: as good as a random option
    got, best, did = mine.mean(1), V.mean(1).max(1), w >= 0
    return {"efficiency": got.sum() / best.sum(), "efficiency_se": se(got) / best.mean(),
            "worst_decile": np.sort(mine, 1)[:, :max(1, s.N // 10)].mean(), "decided": did.mean(),
            "condorcet": (w == cw)[cw >= 0].mean() if (cw >= 0).any() else math.nan,
            "core": core[E, w][did].mean() if did.any() else math.nan, "core_size": core.mean()}


def accuracy(s, key, n=400):
    """How often is the right answer found, when there is one?"""
    right = elections(s, *draw(common, key, n, s))[0] == 0
    return {"accuracy": right.mean(), "accuracy_se": se(right)}


# ------------------------------------------------------------------ 2. what does it cost to capture?

def ladder(N, steps=26):
    """Sizes of a conspiracy worth trying: every small one, then evenly spaced on a log scale."""
    return np.unique(np.concatenate([np.arange(0, min(N, 6) + 1), np.round(np.geomspace(1, N, steps))]).astype(int))


def crossing(ks, rate, goal):
    """Where ``rate`` first reaches ``goal``, interpolating between the sizes tried; nan if never. Part
    of a person can't be bribed: it is 0 (no conspiracy needed) or at least 1."""
    if rate[-1] < goal:
        return math.nan
    i = int(np.argmax(np.array(rate) >= goal))
    return float(ks[i] if i == 0 else max(1.0, ks[i - 1] + (goal - rate[i - 1]) / (rate[i] - rate[i - 1]) * (ks[i] - ks[i - 1])))


def capture_lie(U):
    """(what to pretend f[E, m], the option wanted i[E]): the option with the least total welfare ``U`` f[E, m]
    first, and the popular ones buried deepest."""
    target = U.argmin(1)
    lie = -0.75 - 0.02 * U.argsort(1).argsort(1)
    lie[np.arange(len(U)), target] = 3.0
    return np.asarray(standardise(jnp.asarray(lie))), target


def capture(s, key, bribe, n=200, goal=0.5, population=impartial):
    """The smallest conspiracy that at least half the time gets the option that is worst for
    everyone else. ``bribe``: members are picked once offices are filled and votes delegated, by
    weight and then by how little they mind; otherwise they are k people at random."""
    keys, V = draw(population, key, n, s)
    U, E = V.mean(1), np.arange(n)
    (lie, target), leader = capture_lie(U), U.argmax(1)
    lie = lie[:, None, :]
    if bribe:
        weight = elections(s, keys, V)[1]
        order = np.lexsort((-(V[E, :, leader] - V[E, :, target]), -weight))
    else:
        order = np.random.default_rng(0).random((n, s.N)).argsort(1)
    place, ks, rate = order.argsort(1), ladder(s.N), []
    for k in ks:
        said = np.where((place < k)[:, :, None], lie, V)
        rate.append(float((elections(s, keys, V if bribe else said, said)[0] == target).mean()))
        if rate[-1] >= goal:
            break
    need = crossing(ks, rate, goal)
    return {"need": need, "share": need / s.N, "for_free": rate[0]}


# ------------------------------------------------------------------ 3. can you game it?

def gaming(s, key, n=400, draws=16, eps=0.02):
    """What one voter can gain, on average over the mechanism's dice, by voting as if they held any
    other order of their own values, and by staying at home."""
    keys, V = draw(spatial, key, n, s)
    dice = np.asarray(jax.vmap(lambda k: jax.random.split(k, draws))(keys))            # the same for truth and lies
    orders = np.array(list(itertools.permutations(range(s.m))))                         # the first is the truth
    A = len(orders) + 1

    def tile(x):
        return np.broadcast_to(x[:, None, None], (n, A, draws, *x.shape[1:])).reshape(-1, *x.shape[1:]).copy()
    said, here = tile(V), np.ones((n, A, draws, s.N), bool)
    said.reshape(n, A, draws, s.N, s.m)[:, :-1, :, 0] = V[:, 0][:, orders][:, :, None]
    here[:, -1, :, 0] = False
    w = elections(s, np.broadcast_to(dice[:, None], (n, A, *dice.shape[1:])).reshape(-1, dice.shape[-1]), said, said,
                  present=here.reshape(-1, s.N))[0].reshape(n, A, draws)
    worth = np.where(w >= 0, V[np.arange(n)[:, None, None], 0, w], 0.0).mean(2)
    lie, stay = worth[:, :-1].max(1) - worth[:, 0], worth[:, -1] - worth[:, 0]
    return {"manipulable": (lie > eps).mean(), "lie_gain": lie.mean(), "no_show": (stay > eps).mean()}


def shares(s, keys, V, draws):
    """f[E, m + 1]: how often each option wins over the mechanism's own dice; last, nobody decides."""
    dice = np.asarray(jax.vmap(lambda k: jax.random.split(k, draws))(keys)).reshape(-1, keys.shape[-1])
    w = elections(s, dice, np.repeat(V, draws, 0))[0].reshape(len(keys), draws)
    return np.stack([(w == i).mean(1) for i in (*range(s.m), -1)], 1)


def clones(s, key, n=200, draws=32):
    """How far does a copy of one option move the result, copies counted together? The drift
    between two tries at the same election is taken off."""
    keys, V = draw(spatial, key, n, s)
    rng, E = np.random.default_rng(0), np.arange(n)
    twin = rng.integers(0, s.m, n)
    W = np.concatenate([V, (V[E, :, twin] + 1e-3 * rng.standard_normal((n, s.N)))[:, :, None]], 2)
    # fresh dice for both comparisons: reusing them for one alone would make its drift look smaller
    again, third = (np.asarray(jax.random.split(jax.random.fold_in(key, i), n)) for i in (9, 10))
    before, drift = shares(s, keys, V, draws), shares(s, again, V, draws)
    after = shares(resize(s, m=s.m + 1), third, W, draws)
    copy, after = after[:, s.m], np.delete(after, s.m, 1)
    after[E, twin] += copy
    moved = (np.abs(after - before) - np.abs(drift - before)).sum(1) / 2
    return {"moved": moved.mean(), "gain": (after - before)[E, twin].mean(), "moved_se": se(moved)}


# ------------------------------------------------------------------ 4. does everybody get a turn?

ISSUES, ROUNDS = 4, 10


@functools.partial(jax.jit, static_argnums=(0, 1))
@functools.partial(jax.vmap, in_axes=(None, None, 0))
def _turns(s, size, key):
    """Two camps disagree about everything, but don't always care equally. How many of the
    ``ISSUES * ROUNDS`` decisions go the smaller camp's way?"""
    names = tuple(f"i{j}" for j in range(ISSUES))
    p = Polity(Schema(s.N, tuple(Choice(n, 2) for n in names), tuple(i % GROUPS for i in range(s.N))), s.mechanism,
               Settings(parties=2, attention=ISSUES, jury_size=s.jury_size))
    a, b, c, d, e = jax.random.split(key, 5)
    small = jax.random.permutation(a, s.N) < size
    side = jnp.stack([~small, small], 1) * 2.0 - 1.0                                # [N, 2]
    state = p.init(b, platforms={n: jnp.eye(2, dtype=jnp.int32) for n in names})
    if s.mechanism.weight == "liquid":
        friend = jax.random.randint(c, (s.N,), 0, s.N)
        ok = (small[friend] == small) & (friend != jnp.arange(s.N)) & jax.random.bernoulli(d, 0.5, (s.N,))
        state = state._replace(delegate=jnp.where(ok, friend, -1).astype(jnp.int32))
    wealth = jax.random.pareto(d, 1.16, (s.N,))

    def one_round(state, t):
        k = jax.random.split(jax.random.fold_in(e, t), 6)
        camp = jnp.exp(jax.random.normal(k[0], (2, ISSUES)))[small.astype(jnp.int32)]       # shared strength of feeling
        care = camp * jnp.exp(0.5 * jax.random.normal(k[1], (s.N, ISSUES)))
        values = {n: side * care[:, j:j + 1] for j, n in enumerate(names)}
        ctx = p.context(turn=t, credits=jnp.full(s.N, CREDITS), wealth=wealth)
        ballot = polity.sincere(k[2], p, state, ctx, values, style=STYLE)
        state, out, r = p.decide(k[3], state, ballot, ctx)
        won = {n: p.pick(jax.random.fold_in(k[4], j), n, out, ctx) for j, n in enumerate(names)}
        state, _ = p.close(k[5], state, r.ballot, ctx._replace(turn=ctx.turn + 1), chosen=won)
        w = jnp.stack([won[n] for n in names])
        got = jnp.stack([jnp.where(won[n] >= 0, values[n][:, won[n]], 0.0).sum() for n in names]).sum()
        best = jnp.stack([jnp.abs(values[n].sum(0)[0]) for n in names]).sum()
        return state, ((w == 1).sum(), (w >= 0).sum(), got, best)
    _, (n1, nd, got, best) = jax.lax.scan(one_round, state, jnp.arange(ROUNDS))
    return {"minority": n1.sum() / jnp.maximum(nd.sum(), 1), "decided": nd.sum() / (ISSUES * ROUNDS),
            "got": got.sum(), "best": best.sum()}


def turns(s, key, share=0.3, n=200):
    r = over(lambda k: _turns(s, round(share * s.N), k), key, n)
    has = r["decided"] > 0
    return {"minority_wins": r["minority"][has].mean() if has.any() else math.nan,
            "per_head": r["minority"][has].mean() / (round(share * s.N) / s.N) if has.any() else math.nan,
            "intensity_efficiency": r["got"].sum() / r["best"].sum()}


# ------------------------------------------------------------------ 5. how fast, and how much work?

def rounds_to_fund(s, key, share, limit=40, n=20):
    """Rounds until one project (a tenth of the budget) passes, if a share of the voters want it and
    the rest would rather not. inf: not within ``limit``. The median over the dice."""
    passed = np.asarray(_funded(s, limit, jax.random.split(key, n), round(share * s.N)))
    return float(np.median(np.where(passed.any(1), passed.argmax(1) + 1.0, np.inf)))


@functools.partial(jax.jit, static_argnums=(0, 1))
def _funded(s, limit, keys, fans):
    p = Polity(Schema(s.N, (Fund("x", 1, cost=1.0),), tuple(i % GROUPS for i in range(s.N))), s.mechanism,
               Settings(parties=2, jury_size=s.jury_size))

    def go(key):
        a, b, c = jax.random.split(key, 3)
        want = jax.random.permutation(a, s.N) < fans
        V = jnp.where(want, 1.0, -1.0)[:, None]
        state = p.init(b, platforms={"x": jnp.array([[1], [0]], jnp.int32)})

        def body(state, t):
            k = jax.random.split(jax.random.fold_in(c, t), 3)
            ctx = p.context(turn=t, credits=jnp.full(s.N, CREDITS), wealth=jnp.zeros(s.N), budget={"x": jnp.float32(10.0)})
            ballot = polity.sincere(k[0], p, state, ctx, {"x": V}, style=STYLE)
            state, out, r = p.decide(k[1], state, ballot, ctx)
            state, _ = p.close(k[2], state, r.ballot, ctx._replace(turn=ctx.turn + 1))
            return state, out.support["x"][0] > 0
        return jax.lax.scan(body, state, jnp.arange(limit))[1]
    return jax.vmap(go)(keys)


def ballot_bits(s: Setup) -> float:
    """What one ballot on one choice can say, in bits."""
    m, g = s.m, s.mechanism
    if g.voters == "parties" or g.ballot == "single":
        return math.log2(m)
    if g.ballot == "ranked":
        return math.log2(math.factorial(m))
    levels = {"approval": 2, "score": 6, "market": 2 * polity.Settings().max_shares + 1, "standing": 2,
              "signed": 2 * int(CREDITS ** 0.5) + 1 if g.cost == "quadratic" else 2 * CREDITS + 1 if g.priced else 3}
    return m * math.log2(levels[g.ballot])


def work(s, key, n=50):
    """Voters who have to make up their minds, and the bits they send in."""
    asked = elections(s, *draw(impartial, key, n, s))[2].mean()
    return {"asked": asked, "bits": asked * ballot_bits(s) if asked else 0.0}
