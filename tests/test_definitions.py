"""The site's definitions: every property has one, and the arithmetic in its examples is right."""
import importlib.util
import json
from pathlib import Path

import jax
import jax.numpy as jnp

import polity
from polity_lab import vote
from polity_lab.properties import veto_core
from polity_lab.scenarios import _BURLINGTON, Case, run_case

SITE = Path(__file__).parents[1] / "explorer"
TOWN = ((4, (0., -1., 1.)), (3, (0., 1., -1.)), (3, (1., 0., -1.)))                       # pool, park, road


def winner(case, name):
    won = run_case(case, vote.MECHANISMS[name], jax.random.PRNGKey(0), draws=20)
    return max(won, key=won.get)


def test_every_property_is_defined_once():
    keys = [k for d in json.loads((SITE / "definitions.json").read_text()) for k in d["keys"]]
    assert sorted(keys) == sorted(p["key"] for p in json.loads((SITE / "properties.json").read_text()))


def test_the_town():
    town = Case("town", "", ("pool", "park", "road"), TOWN, ("pool",), "", "")
    assert [winner(town, n) for n in ("direct_majority", "borda", "condorcet", "score")] == ["road", "pool", "pool", "pool"]
    assert veto_core(town.V).tolist() == [True, False, False]


def test_every_answer_is_explained_once():
    slots = {d["slot"]: tuple(d["options"]) for d in json.loads((SITE / "slots.json").read_text())}
    assert {k: set(v) for k, v in slots.items()} == {k: set(polity.counts() if k == "count" else v) for k, v in polity.OPTIONS.items()}


def test_the_traces_are_what_polity_does():
    spec = importlib.util.spec_from_file_location("trace", SITE.parent / "experiments/trace/run.py")
    trace = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trace)
    T = json.loads((SITE / "traces.json").read_text())
    assert {kind: set(T[kind]) for kind in ("choice", "fund")} == {kind: {k for q, k, _ in trace.jobs() if q == kind} for kind in ("choice", "fund")}
    won = lambda name, kind: T[kind][trace.key_of(kind, [getattr(vote.MECHANISMS[name], s) for s in trace.SLOTS])][0]["won"]     # noqa: E731
    assert [won(n, "choice") for n in ("direct_majority", "borda", "condorcet", "score", "plutocracy", "liquid")] == [2, 0, 0, 0, 1, 1]
    assert [won(n, "fund") for n in ("direct_majority", "direct_qv", "equal_shares")] == [[0, 1, 2, 3], [0, 1, 4, 5], [0, 4, 5]]
    for name in ("perpetual", "bicameral", "conviction", "double_majority"):
        for kind in ("choice", "fund"):
            m = vote.MECHANISMS[name]
            rounds = [trace.tidy(kind, m, r) for r in trace.follow(kind, m)]
            said = T[kind][trace.key_of(kind, [getattr(m, s) for s in trace.SLOTS])]
            for t, r in enumerate(rounds):
                last = said[t] or last
                assert r == last | {"x": T["x"][last["x"]]}, (name, kind, t)


def borda(groups):
    r = jnp.concatenate([jnp.tile(jnp.array(o), (n, 1)) for n, o in groups])
    return (r - 1).sum(0).tolist()


def test_bribes_fakes_and_copies_under_borda():
    town = [(4, (2, 1, 3)), (3, (2, 3, 1)), (3, (3, 2, 1))]                              # ranks: 3 is best
    assert borda(town) == [13, 9, 8]
    assert [borda(town[:2] + [(3 - k, (3, 2, 1)), (k, (1, 2, 3))])[::2] for k in (1, 2)] == [[11, 10], [9, 12]]
    assert [borda(town + [(k, (1, 2, 3))])[::2] for k in (2, 3)] == [[13, 12], [13, 14]]
    assert borda([(60, (2, 1)), (40, (1, 2))]) == [60, 40]
    assert borda([(60, (3, 2, 1)), (40, (1, 3, 2))]) == [120, 140, 40]


def test_burlington_support_can_hurt():
    def runoff(b):
        alive = {"K", "M", "W"}
        while len(alive) > 1:
            firsts = {a: sum(n for o, n in b.items() if next((x for x in o if x in alive), None) == a) for a in alive}
            alive.remove(min(firsts, key=firsts.get))
        return alive.pop()
    b = dict(_BURLINGTON)
    assert runoff(b) == "K" and b["WKM"] == 495
    b["KWM"] += b.pop("WKM")
    b["W"] -= 255
    b["KW"] = 255
    assert runoff(b) == "M"


def test_the_numbers_quoted_from_the_sweep():
    keys = [p["key"] for p in json.loads((SITE / "properties.json").read_text())]
    x = {m["name"]: dict(zip(keys, m["v"])) for m in json.loads((SITE / "mechanisms.json").read_text()) if m["name"]}
    for name, key, said in (
            ("consensus", "spatial.decided", .97), ("consensus", "impartial.efficiency", 0), ("sortition", "grip.grip_early_10", 1),
            ("sortition", "grip.grip_late_10", .21), ("plutocracy", "grip.grip_early_10", .84), ("plutocracy", "grip.grip_late_10", .83),
            ("direct_majority", "propaganda.swayed", .97), ("veto", "propaganda.swayed", .02), ("hare", "gaming.no_show", 1 / 60),
            ("sortition", "speed.fund_0.02", 29), ("sortition", "speed.fund_0.1", 4), ("conviction", "speed.fund_0.1", 2),
            ("conviction", "speed.fund_0.02", 40), ("direct_majority", "change.churn", .03), ("lottery", "change.churn", .46),
            ("plutocracy", "power.rich", .52), ("direct_qv", "power.rich", .1), ("direct_qv", "power.rich_buying", .34),
            ("approval", "turnout.turnout_10", .86)):
        assert abs(x[name][key] - said) <= (.5 if said > 1 else .0051), (name, key, x[name][key])
    assert set(polity.NAMED) <= set(x)
