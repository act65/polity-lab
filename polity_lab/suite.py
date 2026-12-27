"""Every property of one mechanism, as one flat dict: the instrument for comparing thousands of them.

``profile`` and ``strategy`` look at a few mechanisms closely and at many sizes; this looks at everything once, at one or two
sizes, sharing shapes between properties because compiling is nearly all of the running time."""
from __future__ import annotations

import jax

from . import properties as P
from . import society as Y
from . import stress as X
from .electorates import impartial, polarised, spatial
from .vote import Setup

SLOTS = ("voters", "weight", "cost", "ballot", "count", "budget", "check")


def slug(mechanism) -> str:
    return "-".join(getattr(mechanism, k) for k in SLOTS)


def measure(mechanism, seed=0) -> dict:
    """{"group.property": number}. The same seed gives every mechanism the same electorates."""
    town = lambda m: Setup(mechanism, 60, m)                                              # noqa: E731
    big, small = Setup(mechanism, 101, 5), Setup(mechanism, 31, 4)
    key = jax.random.PRNGKey(seed)
    k = lambda i: jax.random.fold_in(key, i)                                              # noqa: E731
    keep = lambda d, *names: {n: d[n] for n in names}                                     # noqa: E731
    out = {
        "spatial": keep(P.quality(big, k(0), spatial, 300), "efficiency", "worst_decile", "decided"),
        "impartial": keep(P.quality(big, k(1), impartial, 300), "efficiency", "condorcet"),
        "polarised": keep(P.quality(big, k(2), polarised, 300), "efficiency", "worst_decile", "core"),
        "jury": keep(P.accuracy(big, k(3), 300), "accuracy"),
        "capture": {"bribes": P.capture(big, k(4), True, 100, population=spatial)["share"],
                    "recruits": P.capture(big, k(5), False, 100, population=spatial)["share"]},
        "gaming": P.gaming(small, k(6), 60), "clones": keep(P.clones(small, k(7), 100), "moved", "gain"),
        "work": P.work(big, k(8)),
        "turnout": X.turnout(big, k(9)), "power": X.power(small, k(10)), "fakes": X.fakes(Setup(mechanism, 100, 5), k(11)),
        "propaganda": X.propaganda(big, k(12)), "fog": X.fog(big, k(13)), "sanity": X.sanity(small, k(14)),
        "options16": keep(X.options(Setup(mechanism, 101, 16), k(15)), "efficiency"), "disagreement": X.disagreement(big, k(16)),
        "turns": keep(P.turns(town(2), k(26), 0.3, 100), "per_head", "intensity_efficiency"),
        "minority": Y.minorities(town(3), k(17)), "lifetime": Y.lifetime(town(3), k(18)), "purse": Y.purse(town(3), k(19)),
        "change": Y.change(town(3), k(20)), "grip": Y.grip(town(3), k(21)),
        "issues4": Y.agenda(town(3), k(22), 4), "issues16": Y.agenda(town(3), k(23), 16),
        "simple": Y.complexity(town(2), k(24), 0), "complex": Y.complexity(town(2), k(24), 5)}
    out["speed"] = {f"fund_{q:g}": P.rounds_to_fund(Setup(mechanism, 100, 2), k(25), q) for q in (0.02, 0.1, 0.3, 0.6)}
    return {f"{g}.{n}": float(x) for g, d in out.items() for n, x in d.items()}
