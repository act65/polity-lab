"""results/scenarios.json -> SUMMARY.md. Every number in the summary comes from here."""
import json
import math
from pathlib import Path

from polity_lab.scenarios import CASES

HERE = Path(__file__).parent


def cell(x):
    return "–" if x is None or math.isnan(x) else f"{x:.2f}".rstrip("0").rstrip(".") if x else "0"


def main():
    data = json.loads((HERE / "results/scenarios.json").read_text())
    rows, p = data["rows"], data["provenance"]
    names = sorted(rows, key=lambda k: -sum(rows[k][c.name]["ideal"] for c in CASES))
    out = ["# Worked examples", "", f"Written by `summarise.py`; don't edit. {p['utc'][:10]}.", "",
           "## One choice", "", "How often each mechanism picks what the ideal asks for. The ideals conflict (*veto core* rejects a majority's "
           "favourite; *weak centrist* rejects a Condorcet winner), so the order of the rows is for reading, not a ranking.", ""]
    out += [f"* **{c.name}**: {c.story} *Ideal: {' or '.join(c.wants)}, because {c.ideal}.* ({c.source})" for c in CASES]
    out += ["", "| mechanism | " + " | ".join(c.name for c in CASES) + " |", "|" + "---|" * (len(CASES) + 1)]
    out += [f"| {k} | " + " | ".join(cell(rows[k][c.name]["ideal"]) for c in CASES) + " |" for k in names]
    out += ["", "## Several decisions", "",
            "* **Anscombe**: share of issues that go to their majority, and share of voters who lose most issues.",
            "* **discursive**: how often the group's three answers are consistent.",
            "* **film night**: share of nights that go to one friend in three (a third is proportional).",
            "* **districts**: projects built in the district with 40% of the people, of 5 (2 is proportional).",
            "* **Olson**: how often a wall worth 1 to all 100 is built, against statues worth 2 to ten people each, when everyone has "
            "time for one question.",
            "* **flooding**: how often an option that 40% loathe wins, with 0, 1, 2 and 4 copies of it added.", "",
            "| mechanism | Anscombe: issues | Anscombe: losers | discursive | film night | districts | Olson | flooding |", "|" + "---|" * 8]
    for k in names:
        r = rows[k]
        out.append(f"| {k} | {cell(r['anscombe']['issues_to_majority'])} | {cell(r['anscombe']['voters_losing_most'])} | "
                   f"{cell(r['discursive'])} | {cell(r['film_night'])} | {cell(r['districts'])} | {cell(r['olson'])} | "
                   f"{' / '.join(cell(x) for x in r['flooding'])} |")
    (HERE / "SUMMARY.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
