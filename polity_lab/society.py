"""Many questions, many rounds: a society that lives under a mechanism, and what becomes of it.

``run`` plays E societies. Everything that sets one property's world apart from another's is data
(``World``), so a mechanism compiles once per shape of ``Town``. On top of the assumptions in vote.py:

* What was decided stays in force until something else is decided.
* Attention is limited (3 questions a round unless the town says otherwise), and so are credits, which come
  fresh every round and don't keep.
* Parties are founded before each election, each by a random voter, who runs it for the term: on every question, new
  ones included, it stands for the founder's favourite answer, and for the founder's favourite projects.
* Where the options are new every round (``World.novel``), nobody's stakes carry over to them.
* A delegation is withdrawn when the delegate says things that go against what you want.
* People rise against a dictator when they have lately done worse than under random decisions.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

import polity
from polity import Choice, Fund, Mechanism, Polity, Schema, Settings

from .properties import crossing, ladder
from .vote import CREDITS, GROUPS, STYLE, Setup

PARTIES, BATCH = 5, 25
ROUNDS = 16                # the usual length of a life: another length is another compilation


@dataclass(frozen=True)
class Town:
    mechanism: Mechanism
    N: int
    issues: int = 0            # choices a round...
    m: int = 3                 # ...between this many options
    projects: int = 0          # each costs 1
    attention: int = 3
    jury_size: int = 5
    coupled: bool = False      # what an option is worth depends on what else is in force (needs m = 2)

    @property
    def names(self):
        return tuple(f"q{j}" for j in range(self.issues))

    @property
    def polity(self) -> Polity:
        ds = tuple(Choice(n, self.m) for n in self.names) + ((Fund("p", self.projects),) if self.projects else ())
        return Polity(Schema(self.N, ds, tuple(i % GROUPS for i in range(self.N))), self.mechanism,
                      Settings(parties=PARTIES, attention=self.attention, jury_size=self.jury_size))


def town(s: Setup, N, **shape) -> Town:
    return Town(s.mechanism, N, jury_size=s.jury_size, **shape)


class World(NamedTuple):
    V: jnp.ndarray          # f32[T, N, issues, m]   what each option is worth, round by round
    W: jnp.ndarray          # f32[N, projects]       what each project is worth
    money: jnp.ndarray      # f32                    for projects, all of it up front; what isn't spent is kept
    bundles: jnp.ndarray    # f32[N, 2^issues]       coupled towns: what each set of answers is worth (bit j: answer j)
    start: jnp.ndarray      # i32[issues]            what is in force at first (-1: nothing)
    cabal: jnp.ndarray      # i32                    people in the pay of an adversary, the most powerful first
    until: jnp.ndarray      # i32                    the round they are let go
    target: jnp.ndarray     # f32[issues, m]         what they vote as if they wanted
    novel: jnp.ndarray      # bool                   are the options new every round?


class Record(NamedTuple):
    won: jnp.ndarray        # i32[T, issues]         what is in force after each round
    decided: jnp.ndarray    # bool[T, issues]        was anything decided?
    asked: jnp.ndarray      # i32[T, issues]         ballots that said something on the question
    bought: jnp.ndarray     # bool[projects]


def _platforms(t: Town, who, V, W):
    """Party q wants what its founder, voter ``who[q]``, wants."""
    out = {n: jax.nn.one_hot(jnp.argmax(V[who, j], 1), t.m, dtype=jnp.int32) for j, n in enumerate(t.names)}
    if t.projects:
        w = W[who]
        out["p"] = ((w > 0) & (jnp.argsort(jnp.argsort(-w, 1), 1) < 4)).astype(jnp.int32)
    return out


def _marginal(t: Town, bundles, won):
    """f32[N, issues, 2]: what each answer to each question is worth, all else staying as it is."""
    bit = 2 ** jnp.arange(t.issues)
    now = (jnp.maximum(won, 0) * bit).sum()
    without = now - jnp.maximum(won, 0) * bit
    return bundles[:, without[:, None] + bit[:, None] * jnp.arange(2)]


@functools.partial(jax.jit, static_argnums=0)
@functools.partial(jax.vmap, in_axes=(None, 0, 0))
def _run(t: Town, key, w: World):
    p, N, me = t.polity, t.N, jnp.arange(t.N)
    k_init, k_wealth, k_who, k_friends, k_found, k_cabal, k_rounds = jax.random.split(key, 7)
    V0 = _marginal(t, w.bundles, w.start) if t.coupled else w.V[0]
    founders = lambda k: jax.random.randint(k, (PARTIES,), 0, N)                              # noqa: E731
    state = p.init(k_init, platforms=_platforms(t, founders(k_found), V0, w.W))
    wealth = jax.random.pareto(k_wealth, 1.16, (N,))
    if t.mechanism.weight == "liquid":
        views = jnp.concatenate([V0.reshape(N, -1), w.W], 1)
        friends = jax.random.randint(k_friends, (N, 3), 0, N)
        like = jnp.einsum("nx,nfx->nf", views, views[friends]) - 1e9 * (friends == me[:, None])
        best = jnp.take_along_axis(friends, jnp.argmax(like, 1)[:, None], 1)[:, 0]
        hands_over = jax.random.bernoulli(k_who, 0.5, (N,)) & (best != me)
        state = state._replace(delegate=jnp.where(hands_over, best, -1).astype(jnp.int32))
    clout = p.weights(state, p.context(wealth=wealth)) + 1e-3 * jax.random.uniform(k_cabal, (N,))
    paid = jnp.argsort(jnp.argsort(-clout)) < w.cabal

    def one_round(carry, x):
        state, won, bought, mood, who = carry
        turn, V = x
        k = jax.random.split(jax.random.fold_in(k_rounds, turn), 6)
        V = _marginal(t, w.bundles, won) if t.coupled else V
        W = jnp.where(bought, 0.0, w.W)
        # its members share out the questions: with equal stakes they would all take up the first few
        orders = w.target * jax.random.uniform(k[5], (N, t.issues, 1), minval=0.9, maxval=1.1)
        said = jnp.where((paid & (turn < w.until))[:, None, None], orders, V)
        ctx = p.context(turn=turn, credits=jnp.full(N, CREDITS), wealth=wealth)
        if t.projects:
            left = w.money - bought.sum()
            ctx = ctx._replace(budget={"p": left}, open=ctx.open | {"p": ~bought})
        if t.mechanism.voters == "parties":
            who = jnp.where(p.is_election(ctx), founders(k[0]), who)
            state = state._replace(platforms=_platforms(t, who, said, W))
        if t.mechanism.budget == "conviction":
            keep = lambda d: {n: jnp.where(w.novel & (n != "p"), 0, x) for n, x in d.items()}          # noqa: E731
            state = state._replace(stakes=keep(state.stakes), conviction=keep(state.conviction))
        values = {n: said[:, j] for j, n in enumerate(t.names)} | ({"p": W} if t.projects else {})
        b = polity.sincere(k[1], p, state, ctx, values, style=STYLE)
        if t.mechanism.voters == "dictator":
            b = b._replace(revolt=mood < 0)
        if t.mechanism.weight == "liquid":
            to = jnp.maximum(state.delegate, 0)
            agree = (V * said[to]).sum((1, 2)) + (W * W[to]).sum(1)
            b = b._replace(delegate=jnp.where((state.delegate >= 0) & (agree < 0), -1, polity.KEEP).astype(jnp.int32))
        state, out, r = p.decide(k[2], state, b, ctx)
        chosen = {n: p.pick(jax.random.fold_in(k[3], j), n, out, ctx) for j, n in enumerate(t.names)}
        fresh = jnp.array([chosen[n] for n in t.names], jnp.int32).reshape(t.issues)
        won, felt, passed = jnp.where(fresh >= 0, fresh, won), jnp.zeros(N), {}
        if t.issues:
            got = jnp.take_along_axis(V - V.mean(-1, keepdims=True), jnp.maximum(won, 0)[None, :, None], 2)[..., 0]
            felt = (got * (won >= 0)).mean(1)
        if t.projects:
            x = jnp.where(bought, 0.0, out.support["p"])
            buy = (x > 0) & (jnp.argsort(jnp.argsort(-x)) < jnp.floor(left + 1e-4))
            bought, felt, passed = bought | buy, felt + (W * buy).sum(1), {"p": buy}
        state, _ = p.close(k[4], state, r.ballot, ctx._replace(turn=ctx.turn + 1), chosen=chosen, passed=passed)
        asked = [jnp.where(t.mechanism.direct, ((r.ballot.marks[n] != 0).any(1) | (r.ballot.goals[n] != 0).any(1)).sum(),
                           (r.ballot.party >= 0).sum()) for n in t.names]
        return (state, won, bought, 0.5 * mood + 0.5 * felt, who), (won, fresh >= 0, jnp.array(asked, jnp.int32).reshape(t.issues))
    T = w.V.shape[0]
    (_, _, bought, _, _), (won, decided, asked) = jax.lax.scan(
        one_round, (state, w.start, jnp.zeros(t.projects, bool), jnp.zeros(N), founders(k_found)), (jnp.arange(T), w.V))
    return Record(won, decided, asked, bought)


def run(t: Town, key, E, rounds, **world) -> Record:
    """E societies for ``rounds`` rounds, as numpy. ``world``: anything in ``World`` by name, f[E, ...]
    or one for all; what is left out does nothing."""
    usual = World(np.zeros((rounds, t.N, t.issues, t.m), np.float32), np.zeros((t.N, t.projects), np.float32), np.float32(0),
                  np.zeros((t.N, 2 ** t.issues if t.coupled else 0), np.float32), np.full(t.issues, -1, np.int32), np.int32(0),
                  np.int32(rounds), np.zeros((t.issues, t.m), np.float32), np.bool_(False))
    if set(world) - set(World._fields):
        raise TypeError(f"a world has no {set(world) - set(World._fields)}")
    w = World(*(np.broadcast_to(np.asarray(world.get(f, x), x.dtype), (E, *x.shape)) for f, x in zip(World._fields, usual)))
    keys, out = np.asarray(jax.random.split(key, E)), []
    for i in range(0, E, BATCH):
        at = np.minimum(np.arange(i, i + BATCH), E - 1)
        out.append([np.asarray(x)[:E - i] for x in _run(t, keys[at], World(*(x[at] for x in w)))])
    return Record(*(np.concatenate(x) for x in zip(*out)))


# ------------------------------------------------------------------ made-up societies

def seed(key):
    """A numpy generator from a jax key: the worlds are data, and quicker to make without compiling."""
    return np.random.default_rng(np.asarray(key).tolist())


def unit(V):
    V = V - V.mean(-1, keepdims=True)
    return V / np.maximum(V.std(-1, keepdims=True), 1e-6)


def places(rng, E, N, sizes, regional):
    """i[E, N]: which camp each voter is in. ``sizes`` people per camp; the groups are the regions, and a regional
    camp fills one region after the other, where a scattered one is spread evenly at random."""
    camp = np.repeat(np.arange(len(sizes)), sizes)
    out = np.empty((E, N), int)
    for e in range(E):
        if regional:                                        # voter i lives in region i % GROUPS
            region = rng.permutation(GROUPS)[np.arange(N) % GROUPS]
            out[e, np.lexsort((rng.random(N), region))] = camp
        else:
            out[e] = rng.permutation(camp)
    return out


def spatial_values(rng, E, *shape, N, m):
    """f[E, *shape, N, m]: each voter keeps one place in a plane, and the options are new for every index in ``shape``."""
    voters = rng.standard_normal((E, *[1] * len(shape), N, 1, 2))
    return unit(-np.sqrt(((voters - rng.standard_normal((E, *shape, 1, m, 2))) ** 2).sum(-1)))


def at(V, won):
    """What the voters got: V f[..., N, issues, m] at won i[..., issues] -> f[..., N, issues]; nothing decided is 0."""
    i = np.maximum(won, 0)[..., None, :, None]
    return np.take_along_axis(V, np.broadcast_to(i, (*V.shape[:-1], 1)), -1)[..., 0] * (won >= 0)[..., None, :]


def ratio(a, b):
    return float(np.sum(a) / np.sum(b)) if np.sum(b) else float("nan")


# ------------------------------------------------------------------ minorities

def minorities(s: Setup, key, sizes=(0.1, 0.3, 0.45), N=60, rounds=ROUNDS, n=100, attention=3):
    """A camp of a given size always wants something other than the rest, on 4 questions a round. What share of
    the decisions does it get, per head, when it lives in one region and when it is scattered? People
    take up the 3 questions they care most about, so a camp can win what the other can't be bothered with."""
    t, rng, out = town(s, N, issues=4, attention=attention), seed(key), {}
    for share in sizes:
        small = round(share * N)
        for regional in (True, False):
            camp = places(rng, n, N, (small, N - small), regional)
            order = rng.random((n, rounds, 4, 3)).argsort(-1)             # who wants what: small camp's, the rest's, nobody's
            value = np.where(np.arange(2)[:, None] == np.arange(3), 1.0, -0.5)                    # [camp, role]
            care = np.exp(rng.standard_normal((n, rounds, 2, 4)))
            v = np.take_along_axis(np.broadcast_to(value[:, None], (n, rounds, 2, 4, 3)), order[:, :, None], -1) * care[..., None]
            e = np.arange(n)[:, None]
            V = np.moveaxis(np.moveaxis(v, 2, 1)[e, camp], 1, 2) * np.exp(0.5 * rng.standard_normal((n, rounds, N, 4, 1)))
            r = run(t, jax.random.fold_in(key, small + regional), n, rounds, V=V, novel=True)
            role = np.take_along_axis(order, np.maximum(r.won, 0)[..., None], -1)[..., 0]
            out[f"{'region' if regional else 'scattered'}_{small * 100 // N}"] = \
                ratio((role == 0) & r.decided, r.decided) / (small / N)
    return out


def lifetime(s: Setup, key, N=60, rounds=ROUNDS, n=100):
    """Everybody keeps their place in the plane while 4 new questions a round come by. How is the worst-off
    tenth doing over a lifetime, and are those who lose early those who lose later?"""
    V = np.moveaxis(spatial_values(seed(key), n, rounds, 4, N=N, m=3), 2, 3)
    r = run(town(s, N, issues=4), key, n, rounds, V=V, novel=True)
    got = np.where(r.decided[:, :, None], at(V, r.won), 0.0).mean(-1)                   # [n, T, N]
    a, b = got[:, :rounds // 2].mean(1), got[:, rounds // 2:].mean(1)
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    return {"lifetime_floor": np.sort(got.mean(1), 1)[:, :N // 10].mean(),
            "same_losers": ratio(a * b, 0.5 * (a ** 2 + b ** 2)), "lifetime_efficiency": ratio(got.mean(2), V.mean(2).max(-1).mean(-1))}


# ------------------------------------------------------------------ money

def purse(s: Setup, key, sizes=(36, 15, 9), rounds=10, n=100, money=12):
    """Three regional camps, 24 projects of which half can be paid for. The camps have 12, 6 and 4 of their own, a
    small nuisance to the others; two are worth something to everybody. Attention for 12: the largest camp could
    take all the money."""
    N, rng = sum(sizes), seed(key)
    camp = places(rng, n, N, sizes, True)
    owner = np.array([0] * 12 + [1] * 6 + [2] * 4 + [3] * 2)
    P = len(owner)
    order = rng.random((n, P)).argsort(1)                            # so that no camp comes first in the list
    owner = owner[order]
    worth = np.exp(0.5 * rng.standard_normal((n, 1, P)) + 0.5 * rng.standard_normal((n, N, P)))
    W = np.where(owner[:, None] == camp[:, :, None], worth, np.where(owner[:, None] == 3, 0.5 * worth, -0.1 * worth))
    got = run(town(s, N, projects=P, attention=12), key, n, rounds, W=W, money=money).bought
    U = W.mean(1)
    own = [(got & (owner == c)).sum() for c in range(3)]
    gain = (W * got[:, None]).sum(2)
    return {"budget_efficiency": ratio(U * got, np.sort(U, 1)[:, -money:]), "spent": got.sum(1).mean() / money,
            "left_out": (gain <= 0).mean(), "small_camps_money": ratio(own[1] + own[2], sum(own)) / ((sizes[1] + sizes[2]) / N)}


# ------------------------------------------------------------------ change

def change(s: Setup, key, N=60, rounds=ROUNDS, n=80):
    """follow   opinion jumps halfway: welfare over the next four rounds, against the best possible then
    track       opinion wanders all the time: welfare against always having the best option
    churn       opinion stands still, but for whims: how much more often than the best option does the decision change?"""
    rng, t, out = seed(key), town(s, N, issues=4), {}
    own = rng.standard_normal((n, 1, N, 4, 3))
    whim = 0.5 * rng.standard_normal((n, rounds, N, 4, 3))
    before, after = 0.7 * rng.standard_normal((2, n, 1, 1, 4, 3))
    half = np.arange(rounds)[None, :, None, None, None] < rounds // 2
    walk = np.cumsum(0.35 * rng.standard_normal((n, rounds, 1, 4, 3)), 1) + before
    for i, (name, mean) in enumerate({"follow": np.where(half, before, after), "track": walk, "churn": before}.items()):
        V = unit(own + whim + mean)
        U = V.mean(2)                                                                         # [n, T, issues, m]
        won = run(t, jax.random.fold_in(key, i), n, rounds, V=V).won
        got = np.take_along_axis(U, np.maximum(won, 0)[..., None], -1)[..., 0] * (won >= 0)
        when = slice(rounds // 2, rounds // 2 + 4) if name == "follow" else slice(4, None)
        if name == "churn":
            best = U.argmax(-1)
            flips = lambda x: (x[:, 5:] != x[:, 4:-1]).mean()                                 # noqa: E731
            out[name] = flips(won) - flips(best)
        else:
            out[name] = ratio(got[:, when], U.max(-1)[:, when])
    return out


def grip(s: Setup, key, shares=(0.1, 0.3), N=60, rounds=ROUNDS, n=60):
    """An adversary buys a share of the people, those with most power on the first day, and wants the worst option on
    all 4 questions, round after round. How often is it in force in the first term, and in the last? And if they are let
    go halfway, how much welfare is still missing in the four rounds after that?"""
    rng, t, out = seed(key), town(s, N, issues=4), {}
    V = unit(rng.standard_normal((n, 1, N, 4, 3)) + 0.3 * rng.standard_normal((n, rounds, N, 4, 3))
             + 0.5 * rng.standard_normal((n, 1, 1, 4, 3)))
    U = V.mean((1, 2))
    worst = U.argmin(-1)
    target = unit(np.eye(3)[worst])
    held = lambda r: (r.won == worst[:, None]).mean((0, 2))                                   # noqa: E731
    good = lambda r: ratio(at(V, r.won).mean(2)[:, rounds // 2:rounds // 2 + 4],              # noqa: E731
                           np.broadcast_to(U.max(-1)[:, None], (n, 4, 4)))
    clean = run(t, key, n, rounds, V=V)
    for q in shares:
        k, p = round(q * N), round(100 * q)
        stay = held(run(t, key, n, rounds, V=V, cabal=k, target=target))
        out |= {f"grip_early_{p}": stay[:4].mean(), f"grip_late_{p}": stay[-4:].mean(),
                f"scar_{p}": good(clean) - good(run(t, key, n, rounds, V=V, cabal=k, target=target, until=rounds // 2))}
    return out


# ------------------------------------------------------------------ scale: questions, and how they hang together

def agenda(s: Setup, key, issues, N=60, n=50, rounds=ROUNDS):
    """``issues`` questions at once, everybody with attention for 3, and different people caring about different
    questions. In the first round: welfare, how many questions hardly anyone looks at, and what it costs to capture one of them."""
    rng, t = seed(key), town(s, N, issues=issues)
    V = np.moveaxis(spatial_values(rng, n, issues, N=N, m=3), 1, 2) * np.exp(rng.standard_normal((n, N, issues, 1)))
    U = V.mean(1)
    r = run(t, key, n, rounds, V=V[:, None])                              # the same questions again and again: read the first
    worst = U[:, 0].argmin(-1)
    target = np.zeros((n, issues, 3), np.float32)
    target[:, 0] = 5 * unit(np.eye(3)[worst])
    ks, rate = ladder(N, 10), []
    for k in ks:
        rate.append(float((run(t, key, n, rounds, V=V[:, None], cabal=k, target=target).won[:, 0, 0] == worst).mean()))
        if rate[-1] >= 0.5:
            break
    return {"efficiency": ratio(at(V, r.won[:, 0]).mean(1), U.max(-1)), "decided": r.decided[:, 0].mean(),
            "neglected": (r.asked[:, 0] < N / 10).mean(), "bribes": crossing(ks, rate, 0.5)}


def rugged(rng, E, N, issues, links):
    """f[E, N, 2^issues]: Kauffman's NK landscapes. Each answer's worth depends on ``links`` others."""
    bits = (np.arange(2 ** issues)[:, None] >> np.arange(issues)) & 1                          # [B, issues]
    total = 0.0
    for j in range(issues):
        see = np.stack([np.concatenate([[j], rng.permutation(np.delete(np.arange(issues), j))[:links]]) for _ in range(E)])
        code = (bits[:, see] << np.arange(links + 1)).sum(-1).T                                # [E, B]
        table = rng.standard_normal((E, 1, 2 ** (links + 1))) + 0.7 * rng.standard_normal((E, N, 2 ** (links + 1)))
        total = total + np.take_along_axis(table, np.broadcast_to(code[:, None], (E, N, len(bits))), 2)
    return unit(total)


def complexity(s: Setup, key, links, issues=6, N=60, rounds=ROUNDS, n=50):
    """``issues`` yes-or-no questions, each entangled with ``links`` others. Voters judge every question as if the
    rest stays as it is. Welfare in the last three rounds against the best set of answers, and does it settle?"""
    rng = seed(key)
    F = rugged(rng, n, N, issues, links)
    r = run(town(s, N, issues=issues, m=2, coupled=True), key, n, rounds, bundles=F, start=rng.integers(0, 2, (n, issues)))
    U, code = F.mean(1), (r.won << np.arange(issues)).sum(-1)                                  # [n, B], [n, T]
    return {"efficiency": ratio(np.take_along_axis(U, code[:, -3:], 1).mean(1), U.max(1)),
            "settled": (code[:, -1] == code[:, -2]).mean()}
