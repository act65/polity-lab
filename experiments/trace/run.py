"""Ten people, one question and one budget, followed through every rule of the sweep -> explorer/traces.json, for explorer/mechanisms.html.

    uv run python experiments/trace/run.py --workers 20

Everything shown on that page is what ``polity`` did, not a second implementation. The question and the budget are put to the
same people in separate meetings, five rounds of each. Same dice for every rule.

{"town": {...}, "x": [ballots, each a matrix], "choice" | "fund": {"the answers that matter, joined by -": [round, ...]}}
round   {"w": weight per person, "x": index into "x", "raw": support before the check, "s": after it, "won": option, or [projects] carried out,
         and with parties "party": each person's vote, "seats"}; null: the same as the round before
"""
import argparse
import dataclasses
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import polity
from polity import Choice, Fund, Mechanism, Polity, Schema, Settings
from polity_lab.suite import SLOTS
from polity_lab.vote import CREDITS, STYLE

SITE = Path(__file__).parents[2] / "explorer"
ROUNDS, SEED = 5, 3
OPTIONS, PROJECTS, MONEY = ("Pool", "Park", "Road"), ("Lights", "Benches", "Kiosk", "Clock", "Trees", "Swings"), 4
AREAS = ("Hill", "Quay", "Mill")
# name, neighbourhood, coins, whom they trust with their vote, what each option is worth, what each project is worth
PEOPLE = (
    ("Ana", 0, 0, None, (.1, -1.1, 1.0), (1.0, .8, .6, .5, -.2, -.2)),
    ("Ben", 0, 1, None, (-.1, -.9, 1.0), (.7, 1.0, .6, .5, -.2, -.3)),
    ("Cleo", 0, 0, "Ana", (.2, -1.2, 1.0), (1.0, .7, .8, .4, -.1, -.2)),
    ("Dev", 1, 1, "Eli", (.3, -.8, .5), (.9, .6, .5, .7, -.2, -.2)),
    ("Eli", 1, 0, None, (.1, .9, -1.0), (-.2, -.2, -.2, -.1, 1.0, -.2)),
    ("Fay", 1, 2, None, (-.1, 1.1, -1.0), (-.2, -.1, -.3, -.2, 1.0, -.1)),
    ("Gus", 1, 9, None, (.2, .8, -1.0), (-.1, -.2, -.2, -.3, 1.0, -.2)),
    ("Hana", 2, 0, None, (1.1, -.1, -1.0), (-.2, -.2, -.1, -.2, -.2, 1.0)),
    ("Ivo", 2, 1, "Hana", (.9, .1, -1.0), (-.2, -.3, -.2, -.2, -.1, 1.0)),
    ("Jun", 2, 0, None, (1.0, 0., -1.0), (-.1, -.2, -.2, -.2, -.2, 1.0)))
NAMES = [p[0] for p in PEOPLE]
V, W = (np.array([p[i] for p in PEOPLE], np.float32) for i in (4, 5))
# three parties: for the road and the first four projects, for the park and trees, for the pool and swings
STANDS = {"choice": np.eye(3, dtype=np.int32)[[2, 1, 0]], "fund": np.array([[1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]], np.int32)}
SETTINGS = Settings(parties=3, attention=6, cv_weight=0.02)      # conviction takes a round or two to build, so that it can be seen


def key_of(kind, slots):
    """The answers that this kind of decision depends on."""
    v, w, c, b, n, g, k = slots
    # a budget doesn't look at how a choice is voted on or counted, and debts to losers are only paid in choices
    return "-".join((v, w, c, b, n, k) if kind == "choice" else (v, "one" if w == "owed" else w, c, g, k))


def follow(kind, mechanism):
    """[round, ...] as numpy."""
    d, values = (Choice("d", 3), V) if kind == "choice" else (Fund("d", len(PROJECTS), cost=1.0), W)
    schema = Schema(len(PEOPLE), (d,), tuple(p[1] for p in PEOPLE))
    p = Polity(schema, mechanism, SETTINGS)
    plain = Polity(schema, dataclasses.replace(mechanism, check="none"), SETTINGS)
    wealth, values = jnp.array([p[2] for p in PEOPLE], jnp.float32), jnp.array(values)
    k_init, k_rounds = jax.random.split(jax.random.PRNGKey(SEED))

    def one(state, t):
        k = jax.random.split(jax.random.fold_in(k_rounds, t), 4)
        ctx = p.context(turn=t, credits=jnp.full(p.N, CREDITS), wealth=wealth, budget={"d": jnp.float32(MONEY)} if kind == "fund" else None)
        ballot = polity.sincere(k[0], p, state, ctx, {"d": values}, style=STYLE)
        weight = p.weights(state, ctx) * (jnp.maximum(state.owed, 0) if mechanism.weight == "owed" and kind == "choice" else 1)
        state, out, r = p.decide(k[1], state, ballot, ctx)
        raw = plain.tally(jax.random.split(k[1])[1], state, r.ballot, ctx).support["d"]
        s = out.support["d"]
        if kind == "choice":
            won = p.pick(k[2], "d", out, ctx)
            done, marks = {"chosen": {"d": won}}, r.ballot.marks["d"] + r.ballot.goals["d"]
        else:
            won = (s > 0) & (jnp.argsort(jnp.argsort(-s)) < MONEY)
            done, marks = {"passed": {"d": won}}, r.ballot.marks["d"]
        if mechanism.budget == "conviction":
            marks = state.stakes["d"]                            # what is standing, not only what is new
        seats = state.seats
        state, _ = p.close(k[3], state, r.ballot, ctx._replace(turn=ctx.turn + 1), **done)
        return state, {"w": weight, "x": marks, "raw": raw, "s": s, "won": won, "party": r.ballot.party, "seats": seats}
    platforms = {"d": jnp.array(STANDS[kind])}
    state = p.init(k_init, platforms=platforms)
    if mechanism.weight == "liquid":
        state = state._replace(delegate=jnp.array([NAMES.index(p[3]) if p[3] else -1 for p in PEOPLE], jnp.int32))
    rounds = jax.device_get(jax.jit(lambda s: jax.lax.scan(one, s, jnp.arange(ROUNDS))[1])(state))
    return [{k: v[t] for k, v in rounds.items()} for t in range(ROUNDS)]


def tidy(kind, mechanism, r):
    num = lambda x: [round(float(v), 2) + 0.0 for v in x]                                     # noqa: E731
    out = {"w": num(r["w"]), "x": r["x"].astype(int).tolist(), "raw": num(r["raw"]), "s": num(r["s"]),
           "won": int(r["won"]) if kind == "choice" else np.nonzero(r["won"])[0].tolist()}
    return out | ({"party": r["party"].tolist(), "seats": r["seats"].tolist()} if mechanism.voters == "parties" else {})


def work(job):
    kind, key, slots = job
    m = Mechanism(**dict(zip(SLOTS, slots)))
    return kind, key, [tidy(kind, m, r) for r in follow(kind, m)]


def jobs():
    found = {}
    for m in json.loads((SITE / "mechanisms.json").read_text()):
        for kind in ("choice", "fund"):
            found.setdefault((kind, key_of(kind, m["slots"])), m["slots"])
    return [(kind, key, slots) for (kind, key), slots in found.items()]


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--workers", type=int, default=4)
    todo, pool, out = jobs(), {}, {"choice": {}, "fund": {}}
    with ProcessPoolExecutor(a.parse_args().workers) as ex:
        for i, (kind, key, rounds) in enumerate(ex.map(work, todo, chunksize=8)):
            for r in rounds:
                r["x"] = pool.setdefault(json.dumps(r["x"], separators=(",", ":")), len(pool))
            out[kind][key] = [r if t == 0 or r != rounds[t - 1] else None for t, r in enumerate(rounds)]
            if i % 200 == 0:
                print(i, "of", len(todo), flush=True)
    town = {"people": [dict(zip(("name", "area", "coins", "trusts", "choice", "fund"), p)) for p in PEOPLE], "areas": AREAS,
            "choice": OPTIONS, "fund": PROJECTS, "money": MONEY, "rounds": ROUNDS, "stands": {k: v.tolist() for k, v in STANDS.items()}}
    text = json.dumps({"town": town, "x": [json.loads(x) for x in pool], **out}, separators=(",", ":"))
    (SITE / "traces.json").write_text(text + "\n")
    print(len(todo), "traces,", len(pool), "ballots,", len(text) // 1000, "kB")
