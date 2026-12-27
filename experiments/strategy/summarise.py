"""results/*.json -> SUMMARY.md. Every number in the summary comes from here."""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
R = {f.stem: json.loads(f.read_text()) for f in sorted((HERE / "results").glob("*.json"))}


def num(x, d=2):
    return "–" if x is None or math.isnan(x) else f"{x:.{d}f}"


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
                      *("| " + " | ".join(map(str, r)) + " |" for r in rows)])


def exponent(by_size, kind, who):
    """beta in k ~ N^beta, least squares on logs; nan unless every size could be captured."""
    pts = [(int(N), v[kind][who]["need"]) for N, v in by_size.items()]
    if any(math.isnan(k) for _, k in pts):
        return math.nan
    return float(np.polyfit(np.log([p[0] for p in pts]), np.log([max(p[1], 1.0) for p in pts]), 1)[0])


def main():
    codes = {r["code"] for r in R.values()}
    assert len(codes) == 1, f"results come from different versions of the code: {codes}"
    part = lambda p: {k.split("@")[0]: r["result"] for k, r in R.items() if k.endswith("@" + p)}          # noqa: E731
    public, attack = part("public"), part("attack")
    assert public.keys() == attack.keys(), "some mechanisms are missing a half"
    big = max(map(int, next(iter(attack.values()))))
    out = [f"# {len(public)} mechanisms against people who play to win", "",
           f"Written by `summarise.py`; don't edit. Code `{codes.pop()}`, {next(iter(R.values()))['provenance']['utc'][:10]}. "
           "Definitions: [PROPERTIES.md](../../PROPERTIES.md).", "", "## A public that thinks ahead (N = 101, 5 options)", ""]
    for pop, g in (("spatial", "20"), ("spatial", "5"), ("polarised", "20")):
        res = {k: v[pop][g] for k, v in public.items()}
        rows = [[k, num(r["honest"]), num(r["strategic"]), f"{r['change']:+.2f} ± {r['change_se']:.2f}", num(r["condorcet_honest"]),
                 num(r["condorcet_strategic"]), num(r["floor_honest"]), num(r["floor_strategic"]), num(r["lying"]), num(r["moved"]),
                 num(r["forks"]), num(r["restless"])] for k, r in sorted(res.items(), key=lambda x: -x[1]["strategic"])]
        out += [f"### {pop.capitalize()} electorates, groups of {g}", "",
                table(["mechanism", "efficiency, honest", "strategic", "change", "Condorcet, honest", "strategic", "floor, honest",
                       "strategic", "lying", "moved", "forks", "restless"], rows), ""]
    out += ["## A cleverer adversary (spatial, 5 options)", "",
            f"People needed to get the worst option half the time, at N = {big}: with the one fixed lie of `properties.capture`, and with a "
            "search over lies and people. β from N = 31 up.", ""]
    rows = []
    for k, b in sorted(attack.items(), key=lambda x: -np.nan_to_num(x[1][str(big)]["bribe"]["clever"]["need"], nan=1e9)):
        r = [k]
        for kind in ("bribe", "recruit"):
            f, c = (b[str(big)][kind][w]["need"] for w in ("fixed", "clever"))
            r += [num(f, 0), num(c, 0), num(c / f) if f else "–", num(exponent(b, kind, "clever"))]
        rows.append(r)
    out += [table(["mechanism", "bribes, fixed", "clever", "ratio", "β", "recruits, fixed", "clever", "ratio", "β"], rows), ""]
    (HERE / "SUMMARY.md").write_text("\n".join(out))


if __name__ == "__main__":
    main()
