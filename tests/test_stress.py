"""The strains and the societies, checked where the answer is known without them."""
import jax
import numpy as np
import pytest

from polity import Mechanism
from polity_lab import society as Y
from polity_lab import stress as X
from polity_lab.vote import Setup, elections, setup

KEY = jax.random.PRNGKey(0)
QUORUM = Mechanism(check="quorum")


def test_a_quorum_counts_the_silent_but_not_the_absent():
    s, rng = Setup(QUORUM, 101, 3), np.random.default_rng(0)
    keys, V = X._keys(rng, 40), X.unit(rng.standard_normal((40, 101, 3)))
    ten = np.arange(101) < 10
    assert (elections(s, keys, V, silent=~ten)[0] == -1).all()                      # 10% is short of 20%
    assert (elections(s, keys, V, present=ten)[0] >= 0).all()
    assert X.turnout(s, KEY, n=60)["turnout_10"] < 0.1 < X.turnout(setup("direct_majority", 101, 3), KEY, n=60)["turnout_10"]


@pytest.mark.parametrize("name", ["direct_majority", "borda", "direct_qv"])
def test_people_who_do_not_exist_change_nothing(name):
    rng = np.random.default_rng(0)
    keys, V = X._keys(rng, 60), X.unit(rng.standard_normal((60, 41, 3)))
    alone = elections(setup(name, 21, 3), keys, V[:, :21])[0]
    assert (elections(setup(name, 41, 3), keys, V, member=np.arange(41) < 21)[0] == alone).mean() > 0.95     # ties go by lot


def test_a_closed_option_never_wins():
    rng = np.random.default_rng(0)
    keys, V = X._keys(rng, 50), X.unit(rng.standard_normal((50, 15, 3)))
    for name in ("direct_majority", "hare", "veto", "futarchy", "direct_qv", "mmp", "conviction"):
        assert 1 not in elections(setup(name, 15, 3), keys, V, open=np.array([True, False, True]))[0]


def test_power_is_equal_or_it_is_not():
    p = {k: X.power(setup(k, 31, 4), KEY) for k in ("direct_majority", "dictator", "sortition", "plutocracy", "cumulative", "direct_qv")}
    assert p["direct_majority"]["equality"] == pytest.approx(1, abs=0.03)
    assert p["dictator"]["equality"] == pytest.approx(1 / 31, abs=0.01)
    assert p["sortition"]["equality"] == pytest.approx(5 / 31, abs=0.03)
    assert p["plutocracy"]["rich"] > 0.2 > p["direct_majority"]["rich"]
    buy = [p[k]["rich_buying"] for k in ("direct_majority", "direct_qv", "cumulative")]
    assert buy[0] == pytest.approx(3 / 31, abs=0.02) and buy[0] < buy[1] < buy[2]   # n votes for n² buys less than n for n


def test_invented_people():
    f = X.fakes(setup("lottery", 100, 5), KEY, n=300)
    assert f["fakes"] == pytest.approx(0.75, abs=0.25)                             # half the ballots, less some luck
    many = {k: X.fakes(setup(k, 100, 3), KEY, n=100) for k in ("cumulative", "direct_majority", "direct_qv")}
    assert many["cumulative"]["rich_many"] - many["cumulative"]["rich_one"] < 0.1   # n for n: splitting gains nothing
    assert many["direct_qv"]["rich_many"] > many["direct_qv"]["rich_one"]           # n for n²: it does
    assert many["direct_majority"]["rich_many"] > 0.9 > 0.1 > many["direct_majority"]["rich_one"]


def test_the_textbook_on_good_behaviour():
    r = {k: X.sanity(setup(k, 31, 4), KEY, 150) for k in ("hare", "direct_majority", "condorcet", "borda", "dictator")}
    assert r["hare"]["monotone"] > 0.02
    assert all(r[k]["monotone"] == 0 for k in r if k != "hare")
    assert all(r[k]["pareto"] == r[k]["unanimous"] == 0 for k in r)
    assert r["dictator"]["irrelevant"] == 0 < r["condorcet"]["irrelevant"] < r["borda"]["irrelevant"]
    lost = X.sanity(Setup(Mechanism(voters="nobody"), 31, 4), KEY, 20)
    assert lost["unanimous"] == 1 and np.isnan(lost["monotone"])


def test_misled_and_opposed():
    r = X.propaganda(setup("direct_majority", 101, 5), KEY)
    assert r["swayed"] > 0.2 and r["misled_loss"] > 0.1
    f = X.fog(setup("score", 101, 5), KEY)
    assert f["fog_1"] > f["fog_3"] > 0.5
    d = X.disagreement(setup("score", 101, 5), KEY)
    assert d["agreed_efficiency"] > 0.99 and d["agreed_floor"] > 0 > d["opposed_floor"]


# ------------------------------------------------------------------ societies

def test_camps_are_where_they_should_be():
    rng = np.random.default_rng(0)
    for regional in (True, False):
        camp = Y.places(rng, 20, 60, (12, 48), regional)
        assert (camp == 0).sum(1).tolist() == [12] * 20
        full = [(np.bincount(np.arange(60) % 5, c == 0, 5) == 12).any() for c in camp]
        assert all(full) if regional else not any(full)


def test_minorities():
    s = {k: Y.minorities(setup(k, 60, 3), KEY, sizes=(0.3,), attention=4) for k in ("condorcet", "lottery")}
    assert set(s["condorcet"].values()) == {0.0}
    assert list(s["lottery"].values()) == pytest.approx([1, 1], abs=0.1)
    # with less attention than there are questions, it wins some that the majority doesn't care about
    assert min(Y.minorities(setup("condorcet", 60, 3), KEY, sizes=(0.3,)).values()) > 0.2


def test_the_purse():
    r = {k: Y.purse(setup(k, 60, 3), KEY) for k in ("approval", "equal_shares", "autocracy")}
    assert r["approval"]["small_camps_money"] < 0.3 and 0.6 < r["equal_shares"]["small_camps_money"] < 1.3
    assert r["approval"]["left_out"] > r["equal_shares"]["left_out"]
    assert r["autocracy"]["spent"] == 0 and r["autocracy"]["left_out"] == 1


def test_losing_all_your_life():
    r = {k: Y.lifetime(setup(k, 60, 3), KEY) for k in ("approval", "lottery", "perpetual")}
    assert r["approval"]["same_losers"] > 0.4
    assert r["lottery"]["same_losers"] < r["approval"]["same_losers"]


def test_rules_with_a_memory_are_not_blamed_for_new_questions():
    r = {k: Y.lifetime(setup(k, 60, 3), KEY)["lifetime_efficiency"] for k in ("mmp", "conviction", "lottery")}
    assert min(r["mmp"], r["conviction"]) > r["lottery"] + 0.1


def test_change_and_grip():
    good, bad = (Y.change(setup(k, 60, 3), KEY) for k in ("score", "dictator"))
    assert good["follow"] > 0.95 and good["track"] > 0.95 and abs(good["churn"]) < 0.1
    assert bad["follow"] < 0.8 and bad["churn"] > good["churn"]
    jury, tyrant = (Y.grip(setup(k, 60, 3), KEY) for k in ("sortition", "dictator"))
    assert jury["grip_early_10"] > 0.9 and jury["grip_late_10"] < 0.4               # all five are bought; then their term ends
    assert tyrant["grip_early_10"] > 0.5 > tyrant["grip_late_10"]                   # ...and people rise
    assert Y.grip(setup("score", 60, 3), KEY, shares=(0.6,))["grip_late_60"] > 0.9


def test_scale_of_the_agenda():
    one, many = (Y.agenda(setup("direct_majority", 60, 3), KEY, q) for q in (1, 16))
    assert many["bribes"] < one["bribes"] / 2 and many["efficiency"] < one["efficiency"]
    assert Y.agenda(setup("dictator", 60, 3), KEY, 16)["decided"] == 0.75           # attention for 12


def test_entangled_questions():
    easy, hard = (Y.complexity(setup("score", 60, 2), KEY, k) for k in (0, 5))
    assert easy["efficiency"] > 0.97 and easy["settled"] == 1
    assert hard["efficiency"] < 0.8
    F = Y.rugged(np.random.default_rng(0), 2, 5, 4, 0)                             # no links: worth adds up
    assert F[:, :, 0b0101] - F[:, :, 0b0100] == pytest.approx(F[:, :, 0b0011] - F[:, :, 0b0010], abs=1e-4)


def test_what_is_in_force_stays_in_force():
    t = Y.town(Setup(Mechanism(voters="nobody"), 60, 3), 60, issues=4)
    r = Y.run(t, KEY, 3, Y.ROUNDS, V=np.ones((60, 4, 3)), start=[0, 1, 2, -1])
    assert (r.won == [0, 1, 2, -1]).all() and not r.decided.any()
