"""Every named mechanism against people who play to win: a public that thinks ahead, and a cleverer adversary.

    python experiments/strategy/run.py [--workers 22] [--names veto@public,veto@attack] [--quick]

Two tasks per mechanism (see polity_lab/runner.py). summarise.py turns the results into SUMMARY.md.
"""
from polity_lab import runner

M, N = 5, 101
GROUPS = {"spatial": (5, 20), "polarised": (20,)}         # electorate: sizes of the groups that act together
SIZES = (31, 101, 301, 1001)


def public(name, key, quick):
    from polity_lab.electorates import POPULATIONS
    from polity_lab.strategy import strategic
    from polity_lab.vote import setup
    s, n = setup(name, N, M), 10 if quick else 60
    return {pop: {g: strategic(s, key, g, POPULATIONS[pop], n) for g in (gs[-1:] if quick else gs)} for pop, gs in GROUPS.items()}


def attack(name, key, quick):
    """The adversary of ``properties.capture`` and the cleverer one, on the same electorates."""
    from polity_lab.electorates import spatial
    from polity_lab.properties import capture
    from polity_lab.strategy import attack
    from polity_lab.vote import setup
    n, out = 20 if quick else 100, {}
    for size in SIZES[:2] if quick else SIZES:
        s = setup(name, size, M)
        out[size] = {kind: {"fixed": capture(s, key, bribe, n, population=spatial), "clever": attack(s, key, bribe, n)}
                     for kind, bribe in (("bribe", True), ("recruit", False))}
    return out


def measure(task, quick):
    import jax
    name, part = task.split("@")
    return {"public": public, "attack": attack}[part](name, jax.random.PRNGKey(5), quick)      # the same electorates for all


if __name__ == "__main__":
    from polity_lab.vote import NAMES
    runner.main(__file__, measure, [f"{n}@{part}" for part in ("attack", "public") for n in NAMES])
