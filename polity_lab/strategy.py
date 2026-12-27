"""Voters and attackers who think about what everybody else will do.

A strategy is a choice of which values to pretend to have: ``polity.sincere`` turns any values into
a legal ballot, so one menu of lies serves every mechanism, and ``vote.elections(..., said=)`` counts it.

respond   the public: a call goes out to a group of like-minded people, who look at a poll and
          agree on the vote that does best for them; then to another group, and so on
attack    one adversary with k people, who searches over what they say and whom to pick
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from .electorates import spatial
from .properties import condorcet_winner, crossing, draw, ladder, se
from .vote import Setup, elections

CHUNK = 2000          # elections described at a time, so that big searches fit in memory


def _keys(rng, *shape):
    return rng.integers(0, 2 ** 32, (*shape, 2), dtype=np.uint32)


def _unit(V):
    V = V - V.mean(-1, keepdims=True)
    return V / np.maximum(V.std(-1, keepdims=True), 1e-6)


# ------------------------------------------------------------------ 1. the public

def menu(V):
    """f[..., A, m]: everything a voter with values ``V`` f[..., m] may pretend. First the truth; then
    only a will do; anything but b; and a first, b last, the rest as they are."""
    V, m = _unit(np.asarray(V, np.float32)), V.shape[-1]
    out = [V]
    for a in range(m):
        out.append(0.01 * V)
        out[-1][..., a] = 3.0
    for b in range(m):
        out.append(0.01 * V)
        out[-1][..., b] = -3.0
    for a, b in itertools.permutations(range(m), 2):
        out.append(V.copy())
        out[-1][..., a], out[-1][..., b] = 3.0, -3.0
    return np.stack(out, -2)


def respond(s: Setup, V, group, seed=0, sweeps=3, draws=8, confirm=32, noise=0.3, eps=0.01, sure=2.0, snapshots=4):
    """Let the public play, starting from the truth. ``V`` f[E, N, m]. Returns
    (what they say at each of the last ``snapshots`` moments f[S, E, N, m], how often a call in the last
    sweep changed anything f[E]).

    Each step, in every electorate, one voter at random and the ``group - 1`` most like-minded consider
    everything on the menu, all saying the same. They know how everybody would vote now, but think each other
    voter has a chance ``noise`` of voting like somebody else instead, and they don't know the lots
    (offices, dice), so they average over ``draws`` of both. The best of many plans is partly luck, so it is
    tried again on ``confirm`` fresh draws. They adopt it if it still gains them more than ``eps`` on average, by at
    least ``sure`` standard errors, over what they say now and over the truth, and nobody in the group
    expects to lose. Otherwise they tell the truth, unless that is worse than what they say now, as surely."""
    rng, V = np.random.default_rng(seed), np.asarray(V, np.float32)
    (E, N, m), T = V.shape, math.ceil(sweeps * V.shape[1] / group)
    unit, e, lies = _unit(V), np.arange(E), menu(V)                                 # lies: [E, N, A, m]
    said, last, moves, kept = unit.copy(), math.ceil(N / group), np.zeros(E), []

    def try_out(who, plans, D):
        """f[E, g, D, A]: what each member gets from each plan f[E, g, A, m], in D possible elections, the
        same ones for every plan."""
        A = plans.shape[2]
        astray, whom = rng.random((E, D, N)) < noise, rng.integers(0, N, (E, D, N))
        polls = np.where(astray[..., None], said[e[:, None, None], whom], said[:, None])          # [E, D, N, m]
        keys, won = _keys(rng, E, D), np.empty(E * D * A, int)
        for i in range(0, len(won), CHUNK):
            c, d, a = np.unravel_index(np.arange(i, min(i + CHUNK, len(won))), (E, D, A))
            x = polls[c, d]
            x[np.arange(len(c))[:, None], who[c]] = plans[c, :, a]
            won[i:i + CHUNK] = elections(s, keys[c, d], V[c], x)[0]
        won = won.reshape(E, 1, D, A)
        mine = unit[e[:, None], who]                                                # [E, g, m]
        return np.where(won >= 0, mine[e[:, None, None, None], np.arange(group)[:, None, None], won], 0.0)

    def surely(x):
        """x f[E, g, D], a gain: is it one, on average over the group?"""
        x = x.mean(1)
        return x.mean(1) > np.maximum(eps, sure * x.std(1) / x.shape[1] ** 0.5)

    for t in range(T):
        far = ((V - V[e, rng.integers(0, N, E)][:, None]) ** 2).sum(2) + 1e-6 * rng.random((E, N))
        who = np.argsort(far, 1)[:, :group]                                         # [E, g]
        now = said[e[:, None], who]
        plans = np.concatenate([now[:, :, None], lies[e[:, None], who]], 2)         # 0: as now, 1: the truth
        gain = try_out(who, plans, draws).mean(2)
        gain = gain - gain[:, :, :1]
        best = np.where((gain >= -1e-6).all(1), gain.mean(1), -np.inf).argmax(1)
        three = np.stack([now, plans[:, :, 1], plans[e, :, best]], 2)
        got = try_out(who, three, confirm)
        up = got[..., 2:] - got[..., :2]                                            # the plan over now, and over the truth
        adopt = surely(up[..., 0]) & surely(up[..., 1]) & (up.mean(2) >= -1e-6).all((1, 2))
        keep = surely(got[..., 0] - got[..., 1])
        new = three[e, :, np.where(adopt, 2, np.where(keep, 0, 1))]
        said[e[:, None], who] = new
        moves += (np.abs(new - now).max((1, 2)) > 1e-4) * (t >= T - last)
        if t in np.linspace(T - last, T - 1, snapshots).round().astype(int):
            kept.append(said.copy())
    return np.stack(kept), moves / last


def strategic(s: Setup, key, group, population=spatial, n=60, starts=2, dice=8, V=None, **how):
    """What changes when the public plays to win. Everything is compared with honest voting in the same
    electorates with the same dice; ``starts`` replays each electorate with other calls and other polls."""
    if V is None:
        V = draw(population, key, n, s)[1]
    n, seed = len(V), int(np.asarray(key)[-1])
    rng = np.random.default_rng(seed + 1)
    keys, unit, e = _keys(rng, n, dice), _unit(V), np.arange(n)
    W = np.repeat(V, dice, 0)

    def hold(said):
        w, _, cast, mark = elections(s, keys.reshape(-1, 2), W, np.repeat(said, dice, 0))
        return w.reshape(n, dice), cast.reshape(n, dice), mark.reshape(n, dice, -1)
    w0, cast, mark0 = hold(unit)
    said, moves = respond(s, np.concatenate([V] * starts), group, seed, **how)
    said = said.reshape(len(said), starts, n, *V.shape[1:])
    plays = [[hold(x) for x in y] for y in said]
    w = np.array([[p[0] for p in y] for y in plays])                                # [S, starts, n, dice]
    lying = np.array([[(p[2] != mark0).sum() for p in y] for y in plays]).mean() / max(cast.sum(), 1)

    def worth(w):                                                                   # [..., n, dice] -> [..., n, dice, N]
        return np.where(w[..., None] >= 0, np.moveaxis(unit, 2, 1)[e[:, None], w], 0.0)
    before, after = worth(w0), worth(w)
    U, cw = unit.mean(1).max(1), np.array([int(condorcet_winner(v)) for v in V])
    floor = lambda x: np.sort(x, -1)[..., :max(1, s.N // 10)].mean()                 # noqa: E731
    change = after.mean((0, 1, 3, 4)) - before.mean((1, 2))
    has = cw >= 0
    pairs = [(w[:, a] != w[:, b]).mean() for a, b in itertools.combinations(range(starts), 2)]
    person = after.mean((0, 1, 3)) - before.mean(1)                                 # [n, N]
    return {"honest": before.mean() / U.mean(), "strategic": after.mean() / U.mean(),
            "change": change.mean() / U.mean(), "change_se": se(change) / U.mean(),
            "moved": (w != w0).mean(), "lying": lying, "restless": moves.mean(), "forks": float(np.mean(pairs)) if pairs else math.nan,
            "condorcet_honest": (w0 == cw[:, None])[has].mean() if has.any() else math.nan,
            "condorcet_strategic": (w == cw[:, None])[:, :, has].mean() if has.any() else math.nan,
            "floor_honest": floor(before), "floor_strategic": floor(after),
            "better_off": (person > 1e-6).mean(), "worse_off": (person < -1e-6).mean(),
            "decided": (w >= 0).mean()}


# ------------------------------------------------------------------ 2. one adversary

def scripts(m):
    """f[L, m]: what a conspirator may pretend. Column 0 is the target, column i its i-th most popular
    rival. The target first and the rivals in every order; only the target; the lie that
    ``properties.capture`` uses; and decoys, a rival first and then the target."""
    grade = np.linspace(1.0, -1.0, m)
    out = [np.r_[grade[0], grade[1:][list(o)]] for o in itertools.permutations(range(m - 1))]
    out.append(np.r_[3.0, -0.75 + 1e-3 * np.arange(m - 1)])
    out.append(np.r_[3.0, -0.75 - 0.02 * np.arange(m - 1, 0, -1)])
    for i in range(1, m):
        x = np.r_[grade[1], np.linspace(-0.9, -0.2, m - 1)]
        x[i] = 1.5
        out.append(x)
    return _unit(np.array(out))


def plans(m, N, rng, mixtures=24):
    """i[Q, N]: which script the j-th conspirator follows. All the same; the last places shared out
    evenly over the rivals; and random mixtures of two or three scripts."""
    L = scripts(m)
    top = np.flatnonzero(L.argmax(1) == 0)
    out = [np.full(N, i) for i in range(len(L))]
    last = [next(i for i in top if L[i].argmin() == b) for b in range(1, m)]
    for few in range(2, m):
        out.append(np.array(last)[np.arange(N) % few])
    for _ in range(mixtures):
        few = rng.choice(len(L), rng.integers(2, 4), replace=False)
        out.append(rng.choice(few, N, p=rng.dirichlet(np.ones(len(few)))))
    return np.array(out)


def whom(V, target, leader, weight, rng):
    """i[O, E, N]: orders in which to approach people. The heaviest first; among equals those who mind
    least (as ``properties.capture`` does), the leader's keenest, the target's worst enemies, or one at a time from
    whichever rival has the most first choices left."""
    e, (E, N, m) = np.arange(len(V)), V.shape
    lead = V[e, :, leader] - V[e, :, target]
    first = V.argmax(2)
    level = np.empty((E, N))
    for x in range(E):
        for o in range(m):
            at = np.flatnonzero(first[x] == o)
            at = at[np.argsort(lead[x, at])]                                        # those who mind least first
            level[x, at] = np.arange(len(at), 0, -1) if o != target[x] else 0
    return np.stack([np.lexsort((k, -weight)) for k in (lead, -lead, V[e, :, target], -level + 1e-6 * rng.random((E, N)))])


def attack(s: Setup, key, bribe, n=100, goal=0.5, population=spatial, shortlist=8, dice=8, V=None,
           sizes=None):
    """``properties.capture`` with a cleverer adversary: the smallest k with which it gets the option worst
    for everyone else at least half the time. It knows how everybody else will vote (and, if ``bribe``, who
    holds office), tries every plan with every way to pick people, keeps the ``shortlist`` best, tries those
    on ``dice`` more rolls, and is judged on rolls it hasn't seen. ``sizes``: try exactly these k."""
    keys = None
    if V is None:
        keys, V = draw(population, key, n, s)
    seed = int(np.asarray(key)[-1])
    rng, (E, N, m) = np.random.default_rng(seed), V.shape
    keys = _keys(rng, E) if keys is None else keys
    U, e = V.mean(1), np.arange(E)
    target, leader = U.argmin(1), U.argmax(1)
    cols = np.concatenate([target[:, None], np.argsort(-U, 1)[:, :-1]], 1)          # relative -> real options
    cols[:, 1:] = np.array([[o for o in np.argsort(-u) if o != t] for u, t in zip(U, target)])
    L = scripts(m)
    real = np.empty((E, len(L), m), np.float32)
    real[e[:, None, None], np.arange(len(L))[:, None], cols[:, None]] = L
    Q = plans(m, N, rng)
    if bribe:
        orders = whom(V, target, leader, elections(s, keys, V)[1], rng)
    else:
        orders = np.random.default_rng(0).random((E, N)).argsort(1)[None]
    place, unit = orders.argsort(2), _unit(V)
    C = len(orders) * len(Q)

    def wins(k, who, plan, rolls):
        """bool[len(who)]: does ``plan`` with k people work in electorate ``who``?"""
        out = np.empty(len(who), bool)
        for i in range(0, len(who), CHUNK):
            c, (o, q) = who[i:i + CHUNK], np.unravel_index(plan[i:i + CHUNK], (len(orders), len(Q)))
            at = place[o, c]                                                        # [b, N]
            say = real[c[:, None], np.take_along_axis(Q[q], at, 1)]
            say = np.where((at < k)[..., None], say, unit[c])
            out[i:i + CHUNK] = elections(s, keys[c], V[c] if bribe else say, say, dice=rolls[i:i + CHUNK])[0] == target[c]
        return out

    def rate(k):
        if k == 0:
            who = np.repeat(e, dice)
            return wins(0, who, np.zeros(len(who), int), _keys(rng, len(who))).mean()
        roll = _keys(rng, E)
        score = wins(k, np.repeat(e, C), np.tile(np.arange(C), E), np.repeat(roll, C, 0)).reshape(E, C) * 1.0
        best = np.argsort(-score - 0.5 * rng.random((E, C)), 1)[:, :shortlist]
        roll = _keys(rng, E, dice)
        again = wins(k, np.repeat(e, shortlist * dice), np.repeat(best.ravel(), dice),
                     np.repeat(roll[:, None], shortlist, 1).reshape(-1, 2)).reshape(E, shortlist, dice).mean(2)
        pick = best[e, again.argmax(1)]
        return wins(k, np.repeat(e, dice), np.repeat(pick, dice), _keys(rng, E * dice)).mean()

    if sizes is not None:
        return {"rates": {k: float(rate(k)) for k in sizes}}
    ks, seen = ladder(N), {}
    lo, hi = 0, len(ks) - 1          # more people never hurt: bisect
    seen[lo], seen[hi] = rate(ks[lo]), rate(ks[hi])
    if seen[lo] < goal <= seen[hi]:
        while hi - lo > 1:
            mid = (lo + hi) // 2
            seen[mid] = rate(ks[mid])
            lo, hi = (lo, mid) if seen[mid] >= goal else (mid, hi)
        need = crossing([ks[lo], ks[hi]], [seen[lo], seen[hi]], goal)
    else:
        need = math.nan if seen[hi] < goal else 0.0
    return {"need": need, "share": need / N, "for_free": seen[0], "rates": {int(ks[i]): float(r) for i, r in sorted(seen.items())}}
