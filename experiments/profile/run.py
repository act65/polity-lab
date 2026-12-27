"""Every named mechanism measured on every property, over a range of electorate sizes.

    python experiments/profile/run.py [--workers 8] [--names veto,hare] [--quick]

One process per mechanism (see polity_lab/runner.py). summarise.py turns the results into SUMMARY.md.
"""
from polity_lab import runner

M = 5                                    # options
SIZES = (11, 31, 101, 301, 1001)
MID = 101


def measure(name, quick):
    import jax

    from polity_lab import properties as P
    from polity_lab.electorates import POPULATIONS
    from polity_lab.vote import setup
    sizes, n = SIZES[:3] if quick else SIZES, 50 if quick else 200
    key = jax.random.PRNGKey(0)          # the same electorates for every mechanism
    k = lambda i: jax.random.fold_in(key, i)                                          # noqa: E731
    out = {"quality": {}, "by_size": {}}
    for pop, f in POPULATIONS.items():
        out["quality"][pop] = P.quality(setup(name, MID, M), k(1), f, 2 * n)
    for N in sizes:
        s = setup(name, N, M)
        out["by_size"][N] = {
            "impartial": P.quality(s, k(2), POPULATIONS["impartial"], 2 * n), "jury": P.accuracy(s, k(3), 2 * n),
            "bribe": P.capture(s, k(4), True, n), "recruit": P.capture(s, k(5), False, n), "work": P.work(s, k(6)),
            "bribe_spatial": P.capture(s, k(4), True, n, population=POPULATIONS["spatial"]),
            "recruit_spatial": P.capture(s, k(5), False, n, population=POPULATIONS["spatial"])}
    small = {N: setup(name, N, 4) for N in (11, 41)}
    out["gaming"] = {N: P.gaming(s, k(7), 2 * n) for N, s in small.items()}
    out["clones"] = P.clones(setup(name, 21, 4), k(8), n)
    out["turns"] = P.turns(setup(name, 60, 2), k(9), 0.3, n)
    out["fund_rounds"] = {str(q): P.rounds_to_fund(setup(name, 100, 2), k(10), q) for q in (0.02, 0.1, 0.3, 0.6)}
    return out


if __name__ == "__main__":
    from polity_lab.vote import NAMES
    runner.main(__file__, measure, NAMES)
