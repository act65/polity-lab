"""Strategic voters and attackers, where theory or brute force says what they should do."""
import itertools

import jax
import numpy as np
import pytest

from polity_lab import properties as P
from polity_lab import strategy as T
from polity_lab.electorates import spatial
from polity_lab.scenarios import CASES
from polity_lab.vote import elections, setup

KEY = jax.random.PRNGKey(3)


def crowd(name, copies):
    """A worked example, several times over; those who are indifferent toss a coin."""
    V = np.asarray(next(c for c in CASES if c.name == name).V)
    return (V + 1e-4 * np.random.default_rng(0).standard_normal((copies, *V.shape))).astype(np.float32)


@pytest.mark.parametrize("name, m", [("direct_majority", 2), ("condorcet", 2), ("lottery", 4)])
def test_nobody_lies_where_the_truth_is_best(name, m):
    r = T.strategic(setup(name, 41, m), KEY, 5, n=10, sweeps=1)
    assert r["lying"] == r["moved"] == 0 and r["change"] == pytest.approx(0, abs=1e-6)


def test_the_split_majority_unites():
    r = T.strategic(setup("direct_majority", 100, 3), KEY, 20, V=crowd("spoiler", 8))
    assert r["honest"] < -1 and r["strategic"] > 0.5 and r["moved"] > 0.9          # road, then a park
    assert 0.2 < r["lying"] < 0.35                                                  # one half of the 55 gives way


def test_parties_too_small_to_matter_stay_honest():
    assert T.strategic(setup("direct_majority", 100, 3), KEY, 2, V=crowd("compromise", 2), sweeps=1)["lying"] == 0


def test_borda_voters_bury_a_rival():
    V = crowd("tennessee", 4)
    said, _ = T.respond(setup("borda", 100, 4), V, 15)
    honest_last, says_last = V.argmin(2), said[-1].argmin(2)
    lied = np.abs(said[-1] - T._unit(V)).max(2) > 1e-4
    assert lied.mean() > 0.1 and (honest_last != says_last)[lied].mean() > 0.5


def test_every_script_and_plan_is_what_it_says():
    L = T.scripts(4)
    assert len(L) == 6 + 2 + 3 and (L[:8].argmax(1) == 0).all() and (L[8:].argmax(1) == [1, 2, 3]).all()
    assert (T.plans(4, 50, np.random.default_rng(0)) < len(L)).all()
    m = T.menu(np.array([0.3, 0.1, -0.4]))
    assert len(m) == 1 + 3 + 3 + 6 and m[0].argmax() == 0 and m[2].argmax() == 1 and m[5].argmin() == 1


def test_buying_a_plurality_costs_what_it_must():
    n, s = 60, setup("direct_majority", 101, 5)
    need = []
    for v in P.draw(spatial, KEY, n, s)[1]:
        t, c, k = v.mean(0).argmin(), np.bincount(v.argmax(1), minlength=5), 0
        while c[t] <= np.delete(c, t).max():                                        # turn a voter of whoever leads
            c[np.where(np.arange(5) == t, -1, c).argmax()] -= 1
            c[t] += 1
            k += 1
        need.append(k)
    smart, fixed = T.attack(s, KEY, True, n)["need"], P.capture(s, KEY, True, n, population=spatial)["need"]
    assert np.median(need) - 2.5 <= smart <= np.median(need) + 1 and smart < fixed - 2          # a tie is half a win


def brute(s, V, k, dice=4):
    """The best that any k voters can do for the worst option, saying anything: the mean chance of success."""
    (E, N, m), e, best = V.shape, np.arange(len(V)), np.zeros(len(V))
    keys, rng = np.random.default_rng(0).integers(0, 2 ** 32, (E, 2), dtype=np.uint32), np.random.default_rng(1)
    target, orders = V.mean(1).argmin(1), T._unit(np.array(list(itertools.permutations(range(m))), float))
    teams, words = list(itertools.combinations(range(N), k)), list(itertools.product(range(len(orders)), repeat=k))
    pairs = [(a, b) for a in teams for b in words]
    for x in e:
        say = np.repeat(T._unit(V[x])[None], len(pairs), 0)
        for i, (a, b) in enumerate(pairs):
            say[i, list(a)] = orders[list(b)]
        say = np.repeat(say, dice, 0)
        won = elections(s, np.repeat(keys[x:x + 1], len(say), 0), np.repeat(V[x:x + 1], len(say), 0), say,
                        dice=rng.integers(0, 2 ** 32, (len(say), 2), dtype=np.uint32))[0]
        best[x] = (won == target[x]).reshape(-1, dice).mean(1).max()
    return best.mean()


@pytest.mark.parametrize("name", ["borda", "veto", "hare", "condorcet"])
def test_the_search_finds_nearly_everything_brute_force_does(name):
    s = setup(name, 7, 3)
    V = P.draw(spatial, KEY, 24, s)[1]
    rates = T.attack(s, KEY, True, V=V, sizes=(0, 1, 2))["rates"]
    for k in (1, 2):
        assert rates[k] > brute(s, V, k) - 0.12                                     # brute force also keeps its lucky rolls
