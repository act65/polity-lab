"""results/*.json -> SUMMARY.md. Every number in the summary comes from here."""
import json
import math
from pathlib import Path

HERE = Path(__file__).parent


def num(x, d=2):
    return "–" if x is None or math.isnan(x) else f"{x:.{d}f}"


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(r) + " |" for r in rows)])


def main():
    R = {f.stem: json.loads(f.read_text()) for f in sorted((HERE / "results").glob("*.json"))}
    codes = {r["code"] for r in R.values()}
    assert len(codes) == 1, f"results come from different versions of the code: {codes}"
    res = {k: r["result"] for k, r in R.items()}
    one = next(iter(res.values()))
    Ns, Qs, ms, ks = (list(x) for x in (one["agenda"], one["agenda"]["30"], one["options"], one["links"]))
    few, many = Qs[0], Qs[-1]
    order = sorted(res, key=lambda k: -res[k]["agenda"]["100"][many]["efficiency"])
    out = [f"# How {len(res)} mechanisms cope with more of everything", "",
           f"Written by `summarise.py`; don't edit. Code `{codes.pop()}`. Definitions: [PROPERTIES.md](../../PROPERTIES.md).", "",
           "## More questions, more people", "",
           f"{few} question or {many} at once; everybody has attention for 3. Welfare, then the people an adversary must pay to capture one "
           "question, in full view of who holds office.", "",
           table(["mechanism", *(f"welfare, {q} q., N = {N}" for q in Qs for N in (Ns[0], Ns[-1])),
                  *(f"bribes, {q} q., N = {N}" for q in (few, many) for N in Ns)],
                 [[k, *(num(res[k]["agenda"][N][q]["efficiency"]) for q in Qs for N in (Ns[0], Ns[-1])),
                   *(num(res[k]["agenda"][N][q]["bribes"], 0) for q in (few, many) for N in Ns)] for k in order]), "",
           "## More options, more entanglement", "",
           "Welfare against the best possible, with more options to choose from (N = 101); and with 6 yes-or-no questions of which each depends on "
           "0 to 5 others (N = 60), then how often that settles down at 5.", "",
           table(["mechanism", *(f"{m} options" for m in ms), *(f"{k} links" for k in ks), "settles"],
                 [[k, *(num(res[k]["options"][m]["efficiency"]) for m in ms), *(num(res[k]["links"][q]["efficiency"]) for q in ks),
                   num(res[k]["links"][ks[-1]]["settled"])] for k in sorted(res, key=lambda k: -res[k]["options"][ms[-1]]["efficiency"])]), ""]
    (HERE / "SUMMARY.md").write_text("\n".join(out))


if __name__ == "__main__":
    main()
