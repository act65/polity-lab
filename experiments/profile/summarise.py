"""results/*.json -> SUMMARY.md. Every number in the summary comes from here."""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
R = {f.stem: json.loads(f.read_text()) for f in sorted((HERE / "results").glob("*.json"))}


def num(x, d=2):
    if x is None or isinstance(x, float) and math.isnan(x):
        return "–"
    return "∞" if math.isinf(x) else f"{x:.{d}f}"


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
                      *("| " + " | ".join(map(str, r)) + " |" for r in rows)])


def exponent(by_size, kind):
    """beta in k ~ N^beta, least squares on logs over N >= 31; nan unless every size could be captured."""
    pts = [(int(N), v[kind]["need"]) for N, v in by_size.items() if int(N) >= 31]
    if any(k is None or math.isnan(k) for _, k in pts):
        return math.nan
    x, y = np.log([p[0] for p in pts]), np.log([max(p[1], 1.0) for p in pts])
    return float(np.polyfit(x, y, 1)[0])


def main():
    codes = {r["code"] for r in R.values()}
    assert len(codes) == 1, f"results come from different versions of the code: {codes}"
    p = next(iter(R.values()))["provenance"]
    res = {k: r["result"] for k, r in R.items()}
    by_eff = sorted(res, key=lambda k: -res[k]["quality"]["spatial"]["efficiency"])
    big = max(map(int, next(iter(res.values()))["by_size"]))
    out = [f"# Profiles of {len(res)} mechanisms", "",
           f"Written by `summarise.py`; don't edit. Code `{codes.pop()}`, {p['utc'][:10]}. Definitions: [PROPERTIES.md](../../PROPERTIES.md).", "",
           "## Quality (N = 101, 5 options)", "",
           "Efficiency in three kinds of electorate; the rest in the polarised one (65% / 35%), except Condorcet (impartial).", ""]
    rows = []
    for k in by_eff:
        q = res[k]["quality"]
        rows.append([k, *(num(q[e]["efficiency"]) for e in ("spatial", "impartial", "polarised")), num(q["polarised"]["worst_decile"]),
                     num(q["impartial"]["condorcet"]), num(q["polarised"]["core"]), num(res[k]["by_size"]["101"]["jury"]["accuracy"])])
    out += [table(["mechanism", "spatial", "impartial", "polarised", "floor", "Condorcet", "veto core", "accuracy"], rows), "",
            f"A random option is in the core {num(next(iter(res.values()))['quality']['polarised']['core_size'])} of the time. "
            f"Standard errors on efficiency are at most {num(max(q['efficiency_se'] for r in res.values() for q in r['quality'].values()))}.", "",
            "## Capture", "", f"People needed to get the worst option half the time, at N = {big}, and the exponent β in *k ∝ N^β* for N from "
            "31 up. In impartial electorates every election is nearly tied, so √N people can swing a majority; in spatial ones "
            "some options are really more popular.", ""]
    rows = []
    kinds = ("bribe", "bribe_spatial", "recruit", "recruit_spatial")
    for k in sorted(res, key=lambda k: -np.nan_to_num(res[k]["by_size"][str(big)]["bribe_spatial"]["need"], nan=1e9)):
        b = res[k]["by_size"]
        rows.append([k, *(x for t in kinds for x in (num(b[str(big)][t]["need"], 0), num(exponent(b, t))))])
    out += [table(["mechanism", *(x for t in ("bribes, impartial", "bribes, spatial", "recruits, impartial", "recruits, spatial")
                                  for x in (t, "β"))], rows), "",
            "## Scaling", "", "Accuracy when there is a right answer, efficiency in impartial electorates, and work in bits, as N grows.", ""]
    Ns = [N for N in next(iter(res.values()))["by_size"]]
    rows = [[k, *(num(res[k]["by_size"][N]["jury"]["accuracy"]) for N in Ns),
             *(num(res[k]["by_size"][N]["impartial"]["efficiency"]) for N in (Ns[0], Ns[-1])),
             *(num(res[k]["by_size"][N]["work"]["bits"], 0) for N in (Ns[0], Ns[-1]))] for k in by_eff]
    out += [table(["mechanism", *(f"accuracy, {N}" for N in Ns), f"efficiency, {Ns[0]}", f"efficiency, {Ns[-1]}",
                   f"bits, {Ns[0]}", f"bits, {Ns[-1]}"], rows), "",
            "## Gaming, plurality and speed", "",
            "Manipulable at N = 11 and 41 (4 options); clones at N = 21; per head and intensity with camps of 70% and 30%; rounds "
            "until a project passes that 2%, 10%, 30% or 60% want.", ""]
    rows = []
    for k in by_eff:
        r = res[k]
        rows.append([k, *(num(r["gaming"][N]["manipulable"]) for N in ("11", "41")), num(r["gaming"]["11"]["no_show"]),
                     num(r["clones"]["moved"]), num(r["clones"]["gain"]), num(r["turns"]["per_head"]),
                     num(r["turns"]["intensity_efficiency"]), " / ".join(num(x, 0) for x in r["fund_rounds"].values())])
    out += [table(["mechanism", "manip., 11", "manip., 41", "no-show", "clone drift", "clone gain", "per head", "intensity eff.",
                   "rounds to fund"], rows), ""]
    (HERE / "SUMMARY.md").write_text("\n".join(out))


if __name__ == "__main__":
    main()
