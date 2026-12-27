"""Do the measuring instruments measure? Each is checked where the answer is known without it."""
import itertools
import math

import jax
import numpy as np
import pytest

from polity_lab import properties as P
from polity_lab import scenarios as S
from polity_lab.electorates import POPULATIONS, impartial, polarised
from polity_lab.vote import MECHANISMS, elections, setup

KEY = jax.random.PRNGKey(0)


def test_reference_points_match_brute_force():
    rng, some = np.random.default_rng(0), 0
    for _ in range(60):
        n, m = int(rng.integers(2, 9)), int(rng.integers(2, 5))
        V = rng.permuted(np.tile(np.arange(m) * 1.0, (n, 1)), axis=1)
        cw = [a for a in range(m) if all((V[:, a] > V[:, b]).sum() * 2 > n for b in range(m) if b != a)]
        assert int(P.condorcet_winner(V)) == (cw[0] if cw else -1)
        core = {c for c in range(m) if not any(                       # every coalition, every set it likes better
            math.ceil(m * len(T) / n) - 1 >= m - sum(all(V[i, b] > V[i, c] for i in T) for b in range(m))
            for k in range(1, n + 1) for T in itertools.combinations(range(n), k))}
        assert set(np.flatnonzero(np.asarray(P.veto_core(V)))) == core
        some += len(core) < m
    assert some > 20


def test_controls_do_as_badly_as_they_should():
    q = P.quality(setup("autocracy", 31, 5), KEY, impartial, 100)
    assert q["decided"] == 0 and q["efficiency"] == 0                 # nobody votes, nothing is decided
    r = P.accuracy(setup("dictator", 101, 5), KEY, 400)
    assert 0.2 < r["accuracy"] < 0.45                                 # one noisy voter: better than a guess, not by much


def test_veto_never_leaves_the_core_and_condorcet_never_misses():
    assert P.quality(setup("veto", 31, 5), KEY, polarised, 200)["core"] == 1
    assert P.quality(setup("condorcet", 31, 5), KEY, impartial, 200)["condorcet"] == 1
    assert P.quality(setup("split_cycle", 31, 5), KEY, impartial, 200)["condorcet"] == 1
    assert P.quality(setup("score", 31, 5), KEY, POPULATIONS["spatial"], 200)["efficiency"] > 0.95


def test_the_price_of_a_two_way_majority_is_half_its_margin():
    n, s = 200, setup("direct_majority", 101, 2)
    _, V = P.draw(impartial, KEY, n, s)
    lead = np.abs((V[:, :, 0] > V[:, :, 1]).sum(1) * 2 - 101)
    got = P.capture(s, KEY, True, n)
    assert got["for_free"] == 0 and got["need"] == pytest.approx(np.median((lead + 1) / 2), abs=1.5)


def test_a_lottery_is_captured_in_proportion_and_a_dictator_at_once():
    assert P.capture(setup("lottery", 101, 5), KEY, False, 400)["share"] == pytest.approx(0.4, abs=0.09)   # +1/8 by luck
    assert P.capture(setup("dictator", 101, 5), KEY, True, 100)["need"] == 1


@pytest.mark.parametrize("name, low, high", [("lottery", 0, 0), ("borda", 0.05, 1)])
def test_a_lottery_is_strategyproof_and_borda_is_not(name, low, high):
    assert low <= P.gaming(setup(name, 11, 4), KEY, 100)["manipulable"] <= high


@pytest.mark.parametrize("name, low, high", [
    ("direct_majority", -1, -0.03), ("borda", 0.03, 1),               # a twin splits the vote; a twin helps
    ("split_cycle", -0.03, 0.03), ("lottery", -0.03, 0.03)])          # no difference
def test_clones(name, low, high):
    r = P.clones(setup(name, 21, 4), KEY, 150)
    assert low < r["gain"] < high
    if name in ("split_cycle", "lottery"):
        assert abs(r["moved"]) < 0.03


def test_turns_and_speed():
    assert P.turns(setup("direct_majority", 60, 2), KEY, n=50)["minority_wins"] == 0
    assert P.turns(setup("lottery", 60, 2), KEY, n=50)["per_head"] == pytest.approx(1, abs=0.08)
    assert P.rounds_to_fund(setup("autocracy", 100, 2), KEY, 1.0) == math.inf
    assert P.rounds_to_fund(setup("direct_majority", 100, 2), KEY, 0.02) == 1


def test_a_padded_batch_changes_nothing():
    s = setup("direct_majority", 11, 3)
    keys, V = P.draw(impartial, KEY, 30, s)
    assert (elections(s, keys, V)[0][:7] == elections(s, keys[:7], V[:7])[0]).all()


# ------------------------------------------------------------------ the worked examples

def wins(case, name):
    won = S.run_case(next(c for c in S.CASES if c.name == case), MECHANISMS[name], KEY, 40)
    return max(won, key=won.get)


@pytest.mark.parametrize("case, name, winner", [
    ("tennessee", "direct_majority", "Memphis"), ("tennessee", "hare", "Knoxville"), ("tennessee", "condorcet", "Nashville"),
    ("tennessee", "borda", "Nashville"), ("burlington", "direct_majority", "Wright"), ("burlington", "hare", "Kiss"),
    ("burlington", "condorcet", "Montroll"), ("veto core", "veto", "b"), ("veto core", "condorcet", "a"),
    ("spoiler", "direct_majority", "road"), ("weak centrist", "condorcet", "centre")])
def test_textbook_results(case, name, winner):
    assert wins(case, name) == winner


def test_paradoxes_of_many_issues():
    issues, losers = S.anscombe(MECHANISMS["direct_majority"], KEY, 20)
    assert issues == 1 and losers == pytest.approx(0.6)               # every issue right, most people wrong
    assert S.anscombe(MECHANISMS["mmp"], KEY, 20)[0] == 0             # Ostrogorski: the party of no
    assert S.discursive(MECHANISMS["direct_majority"], KEY, 20) == 0
    assert S.film_night(MECHANISMS["direct_majority"], KEY, 5) == 0
    assert S.film_night(MECHANISMS["perpetual"], KEY, 5) == pytest.approx(1 / 3, abs=0.01)
    assert S.districts(MECHANISMS["approval"], KEY, 5) == 0 and S.districts(MECHANISMS["equal_shares"], KEY, 5) == 2


def test_padding_the_list_defeats_a_proportional_veto():
    f = [float(S.flooding(MECHANISMS["veto"], c, KEY, 10)) for c in (0, 4)]
    assert f == [0, 1]
