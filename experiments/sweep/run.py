"""Every legal mechanism on every property (polity_lab/suite.py), with four sets of electorates.

    python experiments/sweep/run.py --first 330       # enough for separation.py: do the properties tell rules apart?
    python experiments/sweep/run.py                   # all of them

The order: the named mechanisms; then BASES random ones, each with neighbours that differ in one slot; then the rest.
"""
import random

import polity
from polity_lab import runner, suite

BASES = 40


def everything():
    """({slug: mechanism} in order, [(slug, slug, slot) that differ in just that slot])."""
    legal = [m for m in polity.legal(polity.counts()) if m.voters != "nobody"]
    rng, out, pairs = random.Random(0), {suite.slug(m): m for m in (polity.NAMED | polity.EXTRA).values()}, []
    slots = lambda m: [getattr(m, s) for s in suite.SLOTS]                                          # noqa: E731
    for a in rng.sample(legal, BASES):
        out[suite.slug(a)] = a
        for i, slot in enumerate(suite.SLOTS):
            near = [b for b in legal if [j for j, (x, y) in enumerate(zip(slots(a), slots(b))) if x != y] == [i]]
            if near:
                b = rng.choice(near)
                out[suite.slug(b)] = b
                pairs.append((suite.slug(a), suite.slug(b), slot))
    rng.shuffle(legal)
    return out | {suite.slug(m): m for m in legal if suite.slug(m) not in out}, pairs


def measure(name, quick):
    m = polity.Mechanism(*name.split("-"))
    return {str(seed): suite.measure(m, seed) for seed in ((0,) if quick else range(4))}


if __name__ == "__main__":
    tasks, pairs = everything()
    print(len(tasks), "mechanisms,", len({x for p in pairs for x in p[:2]}), "in", len(pairs), "pairs")
    runner.main(__file__, measure, list(tasks))
