"""Famous paradoxes and thought experiments, as worked examples.

A ``Case`` is a small population facing a choice (or several), and what people have said about it.
``wants`` is one stated ideal ("the Condorcet winner should win"), not the truth: the ideals
contradict each other, so no mechanism should get everything, and a full row would mean a bug.

Values are used as they are, not standardised: strength of feeling is the point of several.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

import polity
from polity import Choice, Fund, Polity, Schema, Settings, Style

from .vote import CREDITS, MECHANISMS, STYLE


@dataclass(frozen=True)
class Case:
    name: str
    story: str
    options: tuple
    blocs: tuple            # ((how many, (value of each option)), ...)
    wants: tuple            # the options that satisfy...
    ideal: str              # ...this ideal
    source: str

    @property
    def V(self):
        return jnp.array(np.repeat([v for _, v in self.blocs], [n for n, _ in self.blocs], axis=0), jnp.float32)


def ranks(order, options):
    """Evenly spaced values, 1 down to 0, from an order such as "bca"; what isn't named is worth 0."""
    return tuple(1 - order.index(o) / max(len(options) - 1, 1) if o in order else 0.0 for o in options)


def _scaled(counts, total):
    """Shares as whole voters, largest remainders first."""
    x = np.array(counts) * total / sum(counts)
    n = np.floor(x).astype(int)
    n[np.argsort(n - x)[:total - n.sum()]] += 1
    return n


# first letters: Kiss, Montroll, Wright
_BURLINGTON = {"MKW": 1332, "MWK": 767, "M": 455, "KMW": 2043, "KWM": 371, "K": 568, "WMK": 1513, "WKM": 495, "W": 1289}

CASES = (
    Case("tennessee", "Four cities vote on the capital; each prefers whatever is nearest.",
         ("Memphis", "Nashville", "Chattanooga", "Knoxville"),
         ((42, (1.0, .5, .2, 0.)), (26, (0., 1.0, .7, .4)), (15, (0., .5, 1.0, .8)), (17, (0., .4, .8, 1.0))),
         ("Nashville",), "the Condorcet winner should win", "the standard textbook example"),
    Case("burlington", "Mayor of Burlington, Vermont, 2009, at one voter in 40. Montroll would have beaten either rival alone.",
         ("Kiss", "Montroll", "Wright"),
         tuple((int(n), ranks(o, "KMW")) for o, n in zip(_BURLINGTON, _scaled(list(_BURLINGTON.values()), 221))),
         ("Montroll",), "the Condorcet winner should win", "https://pi.math.cornell.edu/~bhwang/1340/math1340_02.pdf"),
    Case("spoiler", "55 of 100 want a park and are split between two much alike; 45 want a road.",
         ("park A", "park B", "road"), ((28, (1.0, .9, 0.)), (27, (.9, 1.0, 0.)), (45, (0., .05, 1.0))),
         ("park A", "park B"), "similar options shouldn't hurt each other", "vote splitting; Tideman 1987"),
    Case("compromise", "Two camps, 51 to 49, want opposite things; both could live with the middle.",
         ("left", "middle", "right"), ((51, (1.0, .7, 0.)), (49, (0., .7, 1.0))),
         ("middle",), "most total welfare, and nobody miserable", "govern-mechanisms, notes/benchmarks.md 1.5"),
    Case("tyranny", "60 mildly prefer a plan that would ruin the other 40.",
         ("plan", "status quo"), ((60, (.2, 0.)), (40, (0., 5.0))),
         ("status quo",), "a majority shouldn't ruin a minority for a trifle", "Madison; Mill; notes/benchmarks.md 1.7"),
    Case("gladiators", "98 spectators would enjoy the games a little; 2 would die in them.",
         ("games", "no games"), ((98, (1.0, 0.)), (2, (0., 40.0))),
         ("no games",), "nobody is sacrificed, though the total says yes", "notes/benchmarks.md 1.1"),
    Case("veto core", "a is the first choice of two in three, and the last of everybody else.",
         ("a", "b", "c", "d"), ((20, ranks("abcd", "abcd")), (10, ranks("bcda", "abcd"))),
         ("b",), "a third may rule out a quarter of the options", "Ianovski & Kondratev 2021, Prop. 10"),
    Case("weak centrist", "Two strong camps, and a centrist whom hardly anyone puts first.",
         ("left", "centre", "right"), ((48, (1.0, .1, 0.)), (47, (0., .1, 1.0)), (5, (0., 1.0, .1))),
         ("left", "right"), "winning needs real support, not just few enemies", "an argument against Condorcet methods"),
)


def _tally(mechanism, schema, values, key, draws, settings, style=STYLE, credits=CREDITS, platforms=None, rounds=1,
           read=None, budget=None):
    """``read(winners, supports)`` averaged over the mechanism's dice, playing ``rounds`` in a row."""
    p = Polity(schema, mechanism, settings)

    def play(key):
        k0, k1 = jax.random.split(key)
        state = p.init(k0, platforms=platforms)

        def one(state, t):
            k = jax.random.split(jax.random.fold_in(k1, t), 4)
            ctx = p.context(turn=t, credits=jnp.full(p.N, credits), wealth=jnp.zeros(p.N), budget=budget)
            b = polity.sincere(k[0], p, state, ctx, values, style=style)
            state, out, r = p.decide(k[1], state, b, ctx)
            won = {d.name: p.pick(jax.random.fold_in(k[2], i), d.name, out, ctx)
                   for i, d in enumerate(schema.of(Choice))}
            state, _ = p.close(k[3], state, r.ballot, ctx._replace(turn=ctx.turn + 1), chosen=won)
            return state, (won, out.support)
        return read(*jax.lax.scan(one, state, jnp.arange(rounds))[1])
    return np.asarray(jax.jit(jax.vmap(play))(jax.random.split(key, draws))).mean(0)


def run_case(case: Case, mechanism, key, draws=200):
    """{option: how often it wins}, and None for how often nobody decides."""
    V, m = case.V, len(case.options)
    # voters are shuffled over the groups, so that no camp owns a group
    # ...and those who like two options equally toss a coin: ``polity.sincere`` would favour the first listed
    rng = np.random.default_rng(0)
    V = V[rng.permutation(len(V))] + jnp.array(1e-4 * rng.standard_normal(V.shape), jnp.float32)
    N = len(V)
    schema = Schema(N, (Choice("x", m),), tuple(i % 5 for i in range(N)))
    x = _tally(mechanism, schema, {"x": V}, key, draws, Settings(parties=m), platforms={"x": jnp.eye(m, dtype=jnp.int32)},
               read=lambda won, _: jax.nn.one_hot(jnp.where(won["x"][0] < 0, m, won["x"][0]), m + 1))
    return dict(zip((*case.options, None), x.tolist()))


# ------------------------------------------------------------------ several decisions at once

_YES = jnp.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [1, 1, 1]])
_AXES = Settings(parties=2, attention=12)


def _issues(yes, mechanism, key, draws, read, rounds=1):
    """Yes-or-no issues; ``yes`` i32[N, issues]. Two parties: yes to everything, and no to everything."""
    N, n = yes.shape
    names = tuple(f"i{j}" for j in range(n))
    values = {s: jnp.stack([yes[:, j], 1 - yes[:, j]], 1) * 1.0 for j, s in enumerate(names)}
    schema = Schema(N, tuple(Choice(s, 2) for s in names), tuple(i % min(N, 5) for i in range(N)))
    return _tally(mechanism, schema, values, key, draws, _AXES, rounds=rounds,
                  platforms={s: jnp.eye(2, dtype=jnp.int32) for s in names},
                  read=lambda won, _: read(jnp.stack([won[s] for s in names], -1)))      # 0: yes, 1: no, -1: undecided


def anscombe(mechanism, key, draws=200):
    """Five voters, three issues. Every issue has a majority for yes, yet three of the five
    disagree with that on two issues out of three (Anscombe 1976). Voting for a party instead,
    those three elect the party of no, against the majority on every issue (Ostrogorski).
    Returns (share of issues that go to their majority, share of voters who lose most issues)."""
    def read(w):
        lost = ((w[0] != 1 - _YES) & (w[0] >= 0)).sum(1)
        return jnp.stack([(w[0] == 0).mean(), (lost >= 2).mean()])
    return _issues(_YES, mechanism, key, draws, read)


def discursive(mechanism, key, draws=200):
    """Three judges: did she sign (p), was it valid (q), is she liable (p and q)? Majorities say
    yes, yes and no. Returns how often the group's answers make sense together."""
    yes = jnp.array([[1, 1, 1], [1, 0, 0], [0, 1, 0]])
    return _issues(yes, mechanism, key, draws,
                   lambda w: ((w[0] >= 0).all() & ((w[0, 2] == 0) == ((w[0, 0] == 0) & (w[0, 1] == 0)))) * 1.0)


def film_night(mechanism, key, draws=200, nights=12):
    """Three friends, two of one mind, choose a film every week for 12 weeks. Returns the share of
    nights that go to the odd one out: a third would be proportional."""
    return _issues(jnp.array([[1], [1], [0]]), mechanism, key, draws,
                   lambda w: (w[:, 0] == 1).mean(), rounds=nights)


def districts(mechanism, key, draws=100):
    """A budget for 5 projects. District A (60 people) has five of its own and so has district B
    (40). Whoever carries out the result buys down the list of support. Returns how many of B's
    get built: two would be proportional."""
    N, A = 100, jnp.arange(100) < 60
    V = jnp.concatenate([jnp.where(A[:, None], 1.0, -.1).repeat(5, 1), jnp.where(A[:, None], -.1, 1.0).repeat(5, 1)], 1)
    home = jnp.array([[1] * 5 + [0] * 5, [0] * 5 + [1] * 5], jnp.int32)

    def read(_, support):
        x = support["p"][0]
        bought = (jnp.argsort(jnp.argsort(-x)) < 5) & (x > 0)
        return bought[5:].sum() * 1.0
    return _tally(mechanism, Schema(N, (Fund("p", 10, cost=1.0),), tuple(i % 5 for i in range(N))), {"p": V}, key, draws,
                  Settings(parties=2, attention=12), platforms={"p": home}, read=read, budget={"p": jnp.float32(5.0)})


def olson(mechanism, key, draws=100):
    """Ten villages of ten. A flood wall is worth 1 to all hundred; each village also has a statue
    worth 2 to its own ten and nothing to the rest. The fund can buy three things and everyone has
    time for one question. Returns how often the wall gets built (Olson 1965)."""
    village = jnp.arange(100) // 10
    V = jnp.concatenate([jnp.ones((100, 1)), 2.0 * jax.nn.one_hot(village, 10)], 1)
    plat = jnp.eye(11, dtype=jnp.int32)

    def read(_, support):
        x = support["p"][0]
        return ((x > 0) & (jnp.argsort(jnp.argsort(-x)) < 3))[0] * 1.0
    return _tally(mechanism, Schema(100, (Fund("p", 11, cost=1.0),), tuple(np.arange(100) // 10)), {"p": V}, key, draws,
                  Settings(parties=11, attention=1), platforms={"p": plat}, read=read, budget={"p": jnp.float32(3.0)},
                  style=Style(spend=1.0, threshold=0.0))


def flooding(mechanism, copies, key, draws=100):
    """60 people like a, and 40 loathe it. Then the 60 table more copies of it. Returns how often
    some version of a wins: proportional veto gives power over a share of the *list*, so padding
    the list weakens the 40 (govern-mechanisms, code/ballot/pvc.py)."""
    n = 1 + copies
    V = jnp.concatenate([jnp.where((jnp.arange(100) < 60)[:, None], 1.0, 0.0) + 1e-3 * jax.random.normal(key, (100, n)),
                         jnp.where(jnp.arange(100) < 60, .5, .8)[:, None], jnp.where(jnp.arange(100) < 60, 0., 1.0)[:, None]], 1)
    m = n + 2
    schema = Schema(100, (Choice("x", m),), tuple(i % 5 for i in range(100)))
    return _tally(mechanism, schema, {"x": V}, key, draws, Settings(parties=m), platforms={"x": jnp.eye(m, dtype=jnp.int32)},
                  read=lambda won, _: ((won["x"][0] >= 0) & (won["x"][0] < n)) * 1.0)


def run_all(name, key, draws=200):
    """Every worked example under one named mechanism: a flat, JSON-able dict."""
    g = MECHANISMS[name]
    out = {}
    for c in CASES:
        won = run_case(c, g, key, draws)
        out[c.name] = {"wins": {str(k): v for k, v in won.items()}, "ideal": sum(won[o] for o in c.wants)}
    issues, losers = anscombe(g, key, draws).tolist()
    return out | {"anscombe": {"issues_to_majority": issues, "voters_losing_most": losers},
                  "discursive": float(discursive(g, key, draws)), "film_night": float(film_night(g, key, draws)),
                  "districts": float(districts(g, key)), "olson": float(olson(g, key)),
                  "flooding": [float(flooding(g, c, key)) for c in (0, 1, 2, 4)]}
