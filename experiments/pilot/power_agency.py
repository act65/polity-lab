"""A first look at two candidate properties, on the named mechanisms: is either worth adding to the sweep?

power per vote   After act65/kingmakers. Three blocs of 47, 44 and 9 in 100 want one of two things, independently. A bloc's power is how much more often
                 it gets A when it wants A than when it wants B, all else (and the dice) equal. Divide by its share of the people. 1: power in proportion.
agency           After the draft "Collective agency" (act65.github.io). Over 64 questions, p_i = how often person i gets their favourite of three.
                 The score is the geometric mean of the p_i, which orders rules as the product does, for one population.

    uv run python experiments/pilot/power_agency.py
"""
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import jax
import numpy as np

from polity_lab import society as Y
from polity_lab.vote import MECHANISMS, elections, setup

BLOCS, HERE = (47, 44, 9), Path(__file__).parent


def blocs(name, n=100):
    s, rng = setup(name, 100, 2), np.random.default_rng(0)
    camp = np.stack([rng.permutation(np.repeat(np.arange(3), BLOCS)) for _ in range(n)])
    care = np.exp(0.3 * rng.standard_normal((n, 100)))
    keys, dice = (rng.integers(0, 2 ** 32, (n, 2), dtype=np.uint32) for _ in range(2))
    got = {}
    for want in itertools.product((0, 1), repeat=3):
        side = np.where(np.array(want)[camp] == 1, 1.0, -1.0) * care
        w = elections(s, keys, np.stack([-side, side], 2), dice=dice)[0]
        got[want] = np.where(w < 0, 0.5, w).mean()
    flip = lambda w, b, x: (*w[:b], x, *w[b + 1:])                                            # noqa: E731
    power = [np.mean([got[flip(w, b, 1)] - got[flip(w, b, 0)] for w in got]) for b in range(3)]
    success = [np.mean([got[w] if w[b] else 1 - got[w] for w in got]) for b in range(3)]
    return {"power": power, "per_vote": [p / (q / 100) for p, q in zip(power, BLOCS)], "success": success}


def agency(name, camps, N=60, n=60, rounds=16):
    s, rng = setup(name, N, 3), np.random.default_rng(1)
    if camps:                              # 30% always want something else than the rest do; strength of feeling varies
        camp = Y.places(rng, n, N, (18, 42), False)
        order = rng.random((n, rounds, 4, 3)).argsort(-1)
        value = np.array([[1, -.5, -.5], [-.5, 1, -.5]])
        V = np.take_along_axis(value[camp][:, None, :, None, :], order[:, :, None], -1) * np.exp(0.5 * rng.standard_normal((n, rounds, N, 4, 1)))
    else:
        V = np.moveaxis(Y.spatial_values(rng, n, rounds, 4, N=N, m=3), 2, 3)
    r = Y.run(Y.town(s, N, issues=4), jax.random.PRNGKey(2), n, rounds, V=V, novel=True)
    won = np.where(r.decided, r.won, -1)
    p = (V.argmax(-1) == won[:, :, None]).mean((1, 3))                                        # [n, N]
    worth = np.where(r.decided[:, :, None], Y.at(V, r.won), 0)
    return {"agency": np.exp(np.log(np.maximum(p, 1e-12)).mean(1)).mean(), "total": p.mean(), "minimum": p.min(1).mean(),
            "shut_out": (p == 0).mean(), "welfare": Y.ratio(worth.mean(2), V.mean(2).max(-1))}


def look(name):
    return name, {"blocs": blocs(name), "plane": agency(name, False), "camps": agency(name, True)}


if __name__ == "__main__":
    with ProcessPoolExecutor(14) as ex:
        out = dict(ex.map(look, MECHANISMS))
    (HERE / "power_agency.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"{'':16}{'power 47/44/9':>18}{'per vote':>20} |{'agency':>8}{'total':>7}{'min':>6}{'welf':>6} |{'agency':>8}{'total':>7}{'min':>6}{'welf':>6}{'shut':>6}")
    for k, x in sorted(out.items(), key=lambda kv: -kv[1]["camps"]["agency"]):
        b, p, c = x["blocs"], x["plane"], x["camps"]
        print(f"{k:16}" + "".join(f"{v:6.2f}" for v in b["power"]) + "  " + "".join(f"{v:6.2f}" for v in b["per_vote"]) + " |"
              + f"{p['agency']:8.2f}{p['total']:7.2f}{p['minimum']:6.2f}{p['welfare']:6.2f} |{c['agency']:8.2f}{c['total']:7.2f}{c['minimum']:6.2f}{c['welfare']:6.2f}{c['shut_out']:6.2f}")
