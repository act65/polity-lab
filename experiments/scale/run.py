"""How the named mechanisms cope with more: people, questions, options, entanglement.

    python experiments/scale/run.py [--workers 8]
"""
from polity_lab import runner

PEOPLE, ISSUES, OPTIONS, LINKS = (30, 100, 300, 1000), (1, 4, 16), (2, 4, 8, 16), (0, 1, 2, 3, 5)


def measure(name, quick):
    import jax

    from polity_lab import society as Y
    from polity_lab import stress as X
    from polity_lab.vote import setup
    key = jax.random.PRNGKey(0)
    people, issues = (PEOPLE[:2], ISSUES[:2]) if quick else (PEOPLE, ISSUES)
    return {"agenda": {N: {q: Y.agenda(setup(name, N, 3), key, q, N=N, n=50, rounds=1) for q in issues} for N in people},
            "options": {m: X.options(setup(name, 101, m), key, 400) for m in OPTIONS},
            "links": {k: Y.complexity(setup(name, 60, 2), key, k, n=100) for k in LINKS}}


if __name__ == "__main__":
    from polity_lab.vote import NAMES
    runner.main(__file__, measure, NAMES)
