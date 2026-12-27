"""One choice between m options under any mechanism: values in, winner out.

Every mechanism gets the same treatment, stated here because each line of it is a modelling choice:

* Voters are sincere (``polity.sincere``) unless a property says otherwise, and all turn out.
* Priced votes: everyone has ``CREDITS`` and spends them all on this one question.
* Parties: one per option, standing for just that option.
* Liquid: half the voters delegate, each to the most like-minded of three people drawn at random.
* Wealth, where it counts, follows a Pareto law (tail exponent 1.16, "80/20").
* Groups: ``GROUPS`` equal ones, unrelated to tastes.
"""
from __future__ import annotations

import dataclasses
import functools
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

import polity
from polity import Choice, Mechanism, Polity, Schema, Settings, Style

CREDITS, GROUPS = 100, 5
STYLE = Style(spend=1.0, threshold=0.0, object=0.1, against=1.0, strike=0.5, stake=3, bet=0.4)
MECHANISMS = polity.NAMED | polity.EXTRA


@dataclass(frozen=True)
class Setup:
    mechanism: Mechanism
    N: int
    m: int
    jury_size: int = 5

    @property
    def polity(self) -> Polity:
        st = Settings(parties=max(self.m, 2), jury_size=self.jury_size)
        return Polity(Schema(self.N, (Choice("x", self.m),), tuple(i % GROUPS for i in range(self.N))),
                      self.mechanism, st)


def setup(name: str, N: int, m: int) -> Setup:
    """A named mechanism, or ``sortition_sqrt``: a jury that grows with the square root of N."""
    if name == "sortition_sqrt":
        return Setup(MECHANISMS["sortition"], N, m, jury_size=max(3, round(N ** 0.5) // 2 * 2 + 1))
    return Setup(MECHANISMS[name], N, m)


NAMES = tuple(MECHANISMS) + ("sortition_sqrt",)


class Terms(NamedTuple):
    """What may differ from the assumptions above, per election. ``elections`` fills in the rest."""
    present: jnp.ndarray       # bool[N]   who is there on the day: the absent don't count towards a quorum
    silent: jnp.ndarray        # bool[N]   who stays silent: they do
    member: jnp.ndarray        # bool[N]   who exists at all, when offices are filled and votes delegated
    credits: jnp.ndarray       # i32[N]
    wealth: jnp.ndarray        # f32[N]    negative: draw it from the Pareto law
    open: jnp.ndarray          # bool[m]   which options are on the ballot


def found(s: Setup, key, V, terms: Terms):
    """(state, context): the institutions, before anybody votes. ``V`` is what people think now;
    it decides who delegates to whom."""
    p = s.polity
    k_init, k_wealth, k_who, k_friends = jax.random.split(key, 4)
    plat = {"x": jnp.eye(p.settings.parties, s.m, dtype=jnp.int32)}
    state = p.init(k_init, present=terms.member, platforms=plat)
    wealth = jnp.where(terms.wealth < 0, jax.random.pareto(k_wealth, 1.16, (s.N,)), terms.wealth)
    if s.mechanism.weight == "liquid":
        friends = jax.random.randint(k_friends, (s.N, 3), 0, s.N)
        like = jnp.einsum("nm,nfm->nf", V, V[friends]) - 1e9 * ((friends == jnp.arange(s.N)[:, None]) | ~terms.member[friends])
        best = jnp.take_along_axis(friends, jnp.argmax(like, 1)[:, None], 1)[:, 0]
        hands_over = jax.random.bernoulli(k_who, 0.5, (s.N,)) & (best != jnp.arange(s.N)) & terms.member[best]
        state = state._replace(delegate=jnp.where(hands_over, best, -1).astype(jnp.int32))
    return state, p.context(credits=terms.credits, wealth=wealth, open={"x": terms.open})


def hush(b: polity.Ballot, silent) -> polity.Ballot:
    """Those who stay silent hand in an empty ballot."""
    wipe = lambda x: x * ~silent[:, None]                                            # noqa: E731
    return b._replace(marks={k: wipe(x) for k, x in b.marks.items()}, goals={k: wipe(x) for k, x in b.goals.items()},
                      party=jnp.where(silent, -1, b.party), local=jnp.where(silent, -1, b.local))


def poll(s: Setup, key, state, ctx, V, terms: Terms):
    """(winner, or -1 if nobody decided; the ballots as counted)."""
    p, ctx = s.polity, ctx._replace(present=terms.present & terms.member)
    k_vote, k_count, k_tie = jax.random.split(key, 3)
    b = polity.sincere(k_vote, p, state, ctx, {"x": jnp.where(terms.open, V, -jnp.inf)}, style=STYLE)
    _, out, receipt = p.decide(k_count, state, hush(b, terms.silent), ctx)
    return p.pick(k_tie, "x", out, ctx), receipt


@functools.partial(jax.jit, static_argnums=0)
@functools.partial(jax.vmap, in_axes=(None, 0, 0, 0, 0, 0))
def _trials(s, key, dice, thought, said, terms):
    state, ctx = found(s, key, thought, terms)
    winner, receipt = poll(s, dice, state, ctx, said, terms)
    b = receipt.ballot
    x = jnp.concatenate([b.marks["x"], b.goals["x"], b.party[:, None] + 1], 1)
    mark = x @ jax.random.randint(jax.random.PRNGKey(0), (x.shape[1],), 1, 2 ** 20)
    return winner, s.polity.weights(state, ctx), (x != 0).any(1).sum(), mark


@jax.jit
def split(keys):
    """(what fills the offices, what rolls the dice) for each election."""
    return tuple(jnp.moveaxis(jax.vmap(jax.random.split)(keys), 1, 0))


def elections(s: Setup, keys, V, said=None, dice=None, **terms):
    """Hold E elections: numpy (winner i[E], weights f[E, N], ballots cast i[E], fingerprints i[E, N]).

    V        f32[E, N, m]   what people think when offices are filled and votes delegated
    said     f32[E, N, m]   what they vote as if they thought (by default, the truth)
    dice     keys [E]       another roll of the dice for the same institutions
    terms    [E, ...]       anything in ``Terms``, by name: who turns up, what they can spend, ...

    The same key gives the same institutions and the same dice. Two ballots with the same
    fingerprint are the same ballot. Every property goes through here, in batches of one size, so
    that a mechanism compiles once per (N, m): compiling is nearly all of the running time."""
    E, V = len(keys), np.asarray(V, np.float32)
    said = V if said is None else np.asarray(said, np.float32)
    usual = {"present": np.ones(s.N, bool), "silent": np.zeros(s.N, bool), "member": np.ones(s.N, bool),
             "credits": np.full(s.N, CREDITS, np.int32), "wealth": np.full(s.N, -1, np.float32), "open": np.ones(s.m, bool)}
    if set(terms) - set(usual):
        raise TypeError(f"no such terms: {set(terms) - set(usual)}")
    terms = {k: np.broadcast_to(np.asarray(terms.get(k, x), x.dtype), (E, len(x))) for k, x in usual.items()}
    offices, rolls = (np.asarray(x) for x in split(jnp.asarray(keys)))
    rolls = rolls if dice is None else np.asarray(dice)
    B, out = max(50, 20000 // s.N), []
    for i in range(0, E, B):
        at = np.minimum(np.arange(i, i + B), E - 1)                 # pad the last batch
        got = _trials(s, offices[at], rolls[at], V[at], said[at], Terms(**{k: x[at] for k, x in terms.items()}))
        out.append([np.asarray(x)[:E - i] for x in got])
    return tuple(np.concatenate(x) for x in zip(*out))


def resize(s: Setup, **changes) -> Setup:
    return dataclasses.replace(s, **changes)
