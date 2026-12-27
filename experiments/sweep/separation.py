"""Do the properties tell mechanisms apart? results/ -> SEPARATION.md.

The test of the tests: change one slot of a mechanism, and some property should clearly move, or there should be a reason why
the two rules are the same. Both mechanisms of a pair face the same electorates, twice (two seeds)."""
import collections
import json
import math
from pathlib import Path

import numpy as np
from run import everything

from polity_lab.suite import SLOTS

HERE = Path(__file__).parent
FIRST = {"spatial", "impartial", "polarised", "jury", "capture", "gaming", "clones", "work", "turns", "speed"}     # the first set
SURE = 4.0


def load():
    """(names, properties, f[mechanisms, properties, 4])"""
    R = {f.stem: json.loads(f.read_text()) for f in sorted((HERE / "results").glob("*.json"))}
    codes = {r["code"] for r in R.values()}
    assert len(codes) == 1, f"results come from different versions of the code: {codes}"
    props = sorted(next(iter(R.values()))["result"]["0"])
    num = lambda x: math.nan if x is None else x                                                # noqa: E731
    return list(R), props, np.array([[[num(r["result"][s][p]) for s in "0123"] for p in props] for r in R.values()]), codes.pop()


def judge(X, a, b, seeds):
    """(size, clear) [pairs, properties]: the difference in units of noise, on these two sets of electorates; and is it more than ``SURE``
    with both agreeing on its sign, or does one rule have a number where the other has none, twice? Noise: what the
    two sets disagree by, over all pairs."""
    A, B = X[a][..., seeds], X[b][..., seeds]
    fa, fb = np.isfinite(A), np.isfinite(B)
    d = np.where(fa & fb, np.where(fa, A, 0) - np.where(fb, B, 0), 0.0)
    odd = ((fa != fb) | (np.isinf(A) != np.isinf(B))).all(-1)
    noise = np.maximum(np.sqrt((((d[..., 0] - d[..., 1]) / 2) ** 2).mean(0)), 0.0025)
    size = np.where(odd, 99.0, d.mean(-1) / noise)
    return size, odd | (np.abs(size) > SURE) & (d[..., 0] * d[..., 1] > 0)


def compare(X, a, b, among=None):
    """(told apart bool[pairs], by which property i[pairs]). The property that separates a pair best on the first two sets of
    electorates has to do so again, the same way, on the two others: looking through many numbers for a big one finds noise."""
    (s0, c0), (s1, c1) = judge(X, a, b, [0, 1]), judge(X, a, b, [2, 3])
    j = np.where(c0 if among is None else c0 & among, np.abs(s0), -1).argmax(1)
    i = np.arange(len(a))
    return c0[i, j] & c1[i, j] & (np.sign(s0[i, j]) == np.sign(s1[i, j])) & (True if among is None else among[j]), j


def cover(clear):
    """Properties, best first, that between them separate every pair that any property separates."""
    left, out = clear.any(1), []
    while left.any():
        j = int((clear & left[:, None]).sum(0).argmax())
        out.append((j, int((clear[:, j] & left).sum())))
        left = left & ~clear[:, j]
    return out


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows)])


def main():
    names, props, X, code = load()
    at = {n: i for i, n in enumerate(names)}
    pairs = [p for p in everything()[1] if p[0] in at and p[1] in at]
    a, b = (np.array([at[p[i]] for p in pairs]) for i in (0, 1))
    old = np.array([p.split(".")[0] in FIRST for p in props])
    apart, first = compare(X, a, b)[0], compare(X, a, b, old)[0]
    clear = np.logical_and(*(judge(X, a, b, k)[1] for k in ([0, 1], [2, 3])))
    differ = (np.abs(np.nan_to_num(X[a], nan=-9, posinf=99) - np.nan_to_num(X[b], nan=-9, posinf=99)) > 1e-6).any(-1)
    # a mechanism against itself, in other electorates: nothing to find
    me = np.arange(len(names))
    null = compare(np.concatenate([X, X[..., [1, 0, 3, 2]]]), np.concatenate([a, me]), np.concatenate([b, me + len(names)]))[0][len(a):]
    out = ["# Do the properties tell mechanisms apart?", "", f"Written by `separation.py`; don't edit. Code `{code}`.", "",
           f"{len(pairs)} pairs of mechanisms that differ in one slot; {len(props)} numbers each, on four sets of electorates. A pair is told apart "
           "if the property that separates it best on two of them does so again on the other two.", "",
           table(["slot", "pairs", "told apart by the first properties", "by all", "differ, but not reliably", "identical"],
                 [[s, len(i), first[i].sum(), apart[i].sum(), (~apart[i] & differ[i].any(1)).sum(), (~differ[i].any(1)).sum()]
                  for s in (*SLOTS, "all") for i in [np.array([j for j, p in enumerate(pairs) if s in (p[2], "all")])] if len(i)]), "",
           f"The same test told {null.sum()} of {len(names)} mechanisms apart from themselves.", "",
           "## Not told apart", ""]
    rows = []
    for j in np.flatnonzero(~apart):
        u, v = pairs[j][0].split("-"), pairs[j][1].split("-")
        i = SLOTS.index(pairs[j][2])
        rows.append([pairs[j][2], f"{u[i]} / {v[i]}", " ".join(x for k, x in enumerate(u) if k != i), differ[j].sum()])
    out += [table(["slot", "", "the rest of the mechanism", "numbers that differ at all"], sorted(rows)), "",
            "## Which properties do the work?", "", "The fewest found that keep every clear difference (clear on both halves of the electorates), best first.", "",
            table(["property", "pairs added", "pairs it separates at all"], [[props[j], n, clear[:, j].sum()] for j, n in cover(clear)]), ""]
    M = X.mean(-1)
    use = [j for j in range(len(props)) if np.isfinite(M[:, j]).mean() > 0.9 and np.nanstd(M[np.isfinite(M[:, j]), j]) > 1e-3]
    Z = np.array([np.argsort(np.argsort(np.where(np.isfinite(M[:, j]), M[:, j], np.nanmedian(M[:, j])))) for j in use], float)
    # ties share a rank
    for z, j in zip(Z, use):
        v = np.where(np.isfinite(M[:, j]), M[:, j], np.nanmedian(M[:, j])).round(6)
        for x in np.unique(v):
            z[v == x] = z[v == x].mean()
    C = np.corrcoef(Z)
    ev = np.sort(np.linalg.eigvalsh(C))[::-1]
    count = lambda q: int(np.searchsorted(np.cumsum(ev) / ev.sum(), q) + 1)                     # noqa: E731
    isold = old[use]
    evo = np.sort(np.linalg.eigvalsh(C[np.ix_(isold, isold)]))[::-1]
    out += ["## Redundancy", "", f"Rank correlations over {len(names)} mechanisms. {len(use)} numbers; {count(.8)} independent ones hold 80% of the "
            f"variation, and {count(.9)} hold 90%. For the first properties alone: {isold.sum()} numbers, "
            f"{int(np.searchsorted(np.cumsum(evo) / evo.sum(), .8) + 1)} for 80%, {int(np.searchsorted(np.cumsum(evo) / evo.sum(), .9) + 1)} for 90%.", ""]
    seen, groups = set(), []
    for i in range(len(use)):
        if i not in seen:
            g = [k for k in range(len(use)) if k not in seen and abs(C[i, k]) > 0.95]
            seen |= set(g)
            if len(g) > 1:
                groups.append([props[use[k]] for k in g])
    out += ["Within 0.95 of each other, so one of each will do:", "", *("* " + ", ".join(f"`{x}`" for x in g) for g in groups), ""]
    (HERE / "SEPARATION.md").write_text("\n".join(out))
    sig = collections.defaultdict(list)
    for n, x in zip(names, X):
        sig[np.nan_to_num(x, nan=-9, posinf=99).round(6).tobytes()].append(n)
    print("identical classes:", [v for v in sig.values() if len(v) > 1])


if __name__ == "__main__":
    main()
