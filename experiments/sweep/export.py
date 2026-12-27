"""results/ -> explorer/properties.json and explorer/mechanisms.json, for explorer/index.html or anything else that reads JSON.

properties.json   [{key, label, group, text, better: up | down | one | null, noise}]   one: 1 is ideal, both sides are worse
mechanisms.json   [{id, name | null, slots: [7], same: id of the first rule with identical numbers, v: [a number or null per property]}]

Numbers are means over the sets of electorates; ``noise`` is the typical standard error of such a mean. Where an adversary never
succeeds, or a project is never funded, the number is the most that was tried (``CAPS``), so that it can be averaged and ranked. null:
the question makes no sense, mostly because the rule never decides."""
import json
import math
from pathlib import Path

import numpy as np

import polity
from polity_lab.suite import SLOTS, slug

HERE = Path(__file__).parent
OUT = HERE.parents[1] / "explorer"
CAPS = {"capture.bribes": 1, "capture.recruits": 1, "fakes.fakes": 1, "issues4.bribes": 60, "issues16.bribes": 60,
        "speed.fund_0.02": 40, "speed.fund_0.1": 40, "speed.fund_0.3": 40, "speed.fund_0.6": 40}
WELFARE = "1 is the best option for the total, 0 is a random one."
P = [  # key, label, group, better, what it is
    ("spatial.efficiency", "Welfare, ordinary politics", "Good outcomes", "up", "Voters and options are points in a plane. " + WELFARE),
    ("impartial.efficiency", "Welfare, no common ground", "Good outcomes", "up", "Nobody has anything in common with anybody. " + WELFARE),
    ("polarised.efficiency", "Welfare, two camps", "Good outcomes", "up", "Camps of 65% and 35%. " + WELFARE),
    ("spatial.worst_decile", "Worst-off tenth, ordinary politics", "Good outcomes", "up", "What the least happy tenth get, in standard deviations."),
    ("polarised.worst_decile", "Worst-off tenth, two camps", "Good outcomes", "up", "What the least happy tenth get, in standard deviations."),
    ("impartial.condorcet", "Picks the pairwise winner", "Good outcomes", "up", "How often the option that beats every other head to head wins, if there is one."),
    ("polarised.core", "Respects vetoes", "Good outcomes", "up", "How often the winner is one that no group is entitled, by its size, to refuse."),
    ("jury.accuracy", "Finds the right answer", "Good outcomes", "up", "One option is best for everybody, and each sees that through noise of their own."),
    ("spatial.decided", "Decides at all", "Good outcomes", "up", "How often anything is decided."),
    ("capture.bribes", "Bribes needed", "Hard to capture", "up", "Share of the people to pay, choosing whom, before the worst option wins half the time. 1: never."),
    ("capture.recruits", "Recruits needed", "Hard to capture", "up", "The same with random people. 1: never."),
    ("fakes.fakes", "Fake members needed", "Hard to capture", "up", "Invented members per real one before the worst option wins half the time. 1: that or more."),
    ("fakes.rich_one", "Rich adversary, one identity", "Hard to capture", "down", "How often someone with a fifth of all money and credits gets the worst option."),
    ("fakes.rich_many", "Rich adversary, many identities", "Hard to capture", "down", "The same if they can share it out over invented people."),
    ("grip.grip_early_10", "10% bought: at first", "Hard to capture", "down", "The adversary's share of decisions in the first 4 rounds, after buying the 10% with most power."),
    ("grip.grip_late_10", "10% bought: later", "Hard to capture", "down", "Their share in rounds 13 to 16."),
    ("grip.scar_10", "10% bought: scar", "Hard to capture", "down", "Welfare still missing after they are let go."),
    ("grip.grip_early_30", "30% bought: at first", "Hard to capture", "down", "The adversary's share of decisions in the first 4 rounds, after buying the 30% with most power."),
    ("grip.grip_late_30", "30% bought: later", "Hard to capture", "down", "Their share in rounds 13 to 16."),
    ("grip.scar_30", "30% bought: scar", "Hard to capture", "down", "Welfare still missing after they are let go."),
    ("propaganda.swayed", "Swayed by propaganda", "Hard to mislead", "down", "How much more often the worst option wins once a message reaches half the voters."),
    ("propaganda.misled_loss", "Cost of propaganda", "Hard to mislead", "down", "Welfare lost to that message."),
    ("fog.fog_1", "Welfare in light fog", "Hard to mislead", "up", "Everybody sees their own interest through noise as large as the interest itself. " + WELFARE),
    ("fog.fog_3", "Welfare in thick fog", "Hard to mislead", "up", "The same with three times the noise."),
    ("fog.shared_mistakes", "Right answer, shared mistakes", "Hard to mislead", "up", "Finding the right answer when groups err together."),
    ("gaming.manipulable", "Lying pays", "Hard to game", "down", "How often one voter gains by misreporting their order of preference."),
    ("gaming.lie_gain", "Gain from lying", "Hard to game", "down", "What the best lie gains one voter, in standard deviations."),
    ("gaming.no_show", "Staying home pays", "Hard to game", "down", "How often one voter gains by not voting."),
    ("clones.moved", "Moved by copies", "Hard to game", "down", "How far the result shifts when one option gets a near copy."),
    ("clones.gain", "What a copy gains", "Hard to game", None, "Negative: copies split the vote. Positive: copies help each other."),
    ("sanity.monotone", "Support can hurt", "Well behaved", "down", "How often a winner loses because some voters moved it to the top."),
    ("sanity.pareto", "Picks a dominated option", "Well behaved", "down", "How often an option wins though everybody prefers one particular other."),
    ("sanity.unanimous", "Ignores unanimity", "Well behaved", "down", "How often everybody's favourite doesn't win."),
    ("sanity.irrelevant", "Losers matter", "Well behaved", "down", "How often withdrawing a losing option changes the winner."),
    ("power.equality", "Equality of power", "Who has power", "up", "1: everybody has the same influence. 1/N: one person has it all."),
    ("power.rich", "Power of the richest tenth", "Who has power", "down", "Their share of all influence. 0.1 is their due."),
    ("power.rich_buying", "The same, if credits are bought", "Who has power", "down", "...and everybody has credits in proportion to wealth."),
    ("turnout.turnout_10", "Welfare at 10% turnout", "Who turns out", "up", "Welfare for everybody when a random tenth vote. " + WELFARE),
    ("turnout.turnout_30", "Welfare at 30% turnout", "Who turns out", "up", WELFARE),
    ("turnout.turnout_50", "Welfare at 50% turnout", "Who turns out", "up", WELFARE),
    ("turnout.uneven_turnout", "Welfare, uneven turnout", "Who turns out", "up", "90% of the smaller camp votes and 30% of the larger. " + WELFARE),
    ("turns.per_head", "30% camp's share, full attention", "Plural", "one", "Decisions won by a lasting minority, per head: 1 is proportional, 0 is never."),
    ("turns.intensity_efficiency", "Lets those who care more win", "Plural", "up", "Welfare achieved when strength of feeling varies, against the most possible."),
    ("minority.region_10", "10% camp, one region", "Plural", "one", "Decisions won per head by a lasting minority: 1 is proportional. Voters skip the question they care least about."),
    ("minority.region_30", "30% camp, one region", "Plural", "one", "Decisions won per head: 1 is proportional."),
    ("minority.region_45", "45% camp, one region", "Plural", "one", "Decisions won per head: 1 is proportional."),
    ("minority.scattered_10", "10% camp, scattered", "Plural", "one", "Decisions won per head: 1 is proportional."),
    ("minority.scattered_30", "30% camp, scattered", "Plural", "one", "Decisions won per head: 1 is proportional."),
    ("minority.scattered_45", "45% camp, scattered", "Plural", "one", "Decisions won per head: 1 is proportional."),
    ("lifetime.lifetime_floor", "Worst-off tenth over a lifetime", "Plural", "up", "Mean over 64 decisions, in standard deviations."),
    ("lifetime.same_losers", "The same people lose", "Plural", "down", "Do those who lose early in life lose later too? 0: it evens out."),
    ("lifetime.lifetime_efficiency", "Welfare over a lifetime", "Good outcomes", "up", WELFARE),
    ("disagreement.agreed_efficiency", "Welfare when most agree", "Good outcomes", "up", WELFARE),
    ("disagreement.agreed_floor", "Worst-off tenth when most agree", "Good outcomes", "up", "In standard deviations."),
    ("disagreement.opposed_efficiency", "Welfare, two opposed halves", "Good outcomes", "up", WELFARE),
    ("disagreement.opposed_floor", "Worst-off tenth, two opposed halves", "Good outcomes", "up", "In standard deviations."),
    ("purse.budget_efficiency", "Value for money", "Money", "up", "Worth of the projects bought, against the most possible."),
    ("purse.small_camps_money", "Small camps' share of money", "Money", "one", "Per head, for two camps with 40% of the people: 1 is proportional."),
    ("purse.left_out", "Left with nothing", "Money", "down", "Share of voters no better off for all the money spent."),
    ("purse.spent", "Money spent", "Money", None, "Share of the budget used."),
    ("change.follow", "Follows a sudden change", "Change", "up", "Welfare in the four rounds after opinion jumps."),
    ("change.track", "Tracks drifting opinion", "Change", "up", "Welfare while opinion wanders."),
    ("change.churn", "Flip-flops", "Change", "down", "How much more often the decision changes than the best option does."),
    ("options16.efficiency", "Welfare with 16 options", "Scale", "up", WELFARE),
    ("issues4.efficiency", "Welfare with 4 questions at once", "Scale", "up", "Everybody has attention for 3."),
    ("issues16.efficiency", "Welfare with 16 questions at once", "Scale", "up", "Everybody has attention for 3."),
    ("issues4.decided", "Decided, 4 questions", "Scale", "up", "Share of questions decided."),
    ("issues16.decided", "Decided, 16 questions", "Scale", "up", "Share of questions decided."),
    ("issues4.neglected", "Neglected, 4 questions", "Scale", "down", "Share of questions under a tenth of the people look at."),
    ("issues16.neglected", "Neglected, 16 questions", "Scale", "down", "Share of questions under a tenth of the people look at."),
    ("issues4.bribes", "Bribes for one question of 4", "Scale", "up", "People out of 60. 60: never."),
    ("issues16.bribes", "Bribes for one question of 16", "Scale", "up", "People out of 60. 60: never."),
    ("simple.efficiency", "Welfare, separate questions", "Scale", "up", "Six yes-or-no questions that have nothing to do with each other."),
    ("simple.settled", "Settles, separate questions", "Scale", "up", "How often the last round changes nothing."),
    ("complex.efficiency", "Welfare, entangled questions", "Scale", "up", "Six questions, each one's worth depending on all the others."),
    ("complex.settled", "Settles, entangled questions", "Scale", "up", "How often the last round changes nothing."),
    ("work.asked", "People who have to vote", "Speed and effort", "down", "Out of 101."),
    ("work.bits", "Work, in bits", "Speed and effort", "down", "Ballots times what each can say."),
    ("speed.fund_0.02", "Rounds to fund, 2% want it", "Speed and effort", None, "40: not within 40 rounds. Fast isn't always good here."),
    ("speed.fund_0.1", "Rounds to fund, 10% want it", "Speed and effort", None, "40: not within 40 rounds."),
    ("speed.fund_0.3", "Rounds to fund, 30% want it", "Speed and effort", None, "40: not within 40 rounds."),
    ("speed.fund_0.6", "Rounds to fund, 60% want it", "Speed and effort", "down", "40: not within 40 rounds."),
]


def main():
    R = [json.loads(f.read_text()) for f in sorted((HERE / "results").glob("*.json"))]
    codes = {r["code"] for r in R}
    assert len(codes) == 1, f"results come from different versions of the code: {codes}"
    seeds = list(R[0]["result"])
    assert {p[0] for p in P} == set(R[0]["result"][seeds[0]]), "every property needs a line in P, and no others"

    def number(x, key):
        x = math.nan if x is None else x
        return x if math.isfinite(x) else CAPS.get(key, math.nan)
    X = np.array([[[number(r["result"][s][p[0]], p[0]) for s in seeds] for p in P] for r in R])
    ok = np.isfinite(X)
    n = ok.sum(-1)
    mean = np.where(n > 0, np.where(ok, X, 0).sum(-1) / np.maximum(n, 1), np.nan)
    noise = [float(np.sqrt(np.mean(np.var(x[o.all(1)], axis=1, ddof=1) / len(seeds)))) for x, o in zip(X.swapaxes(0, 1), ok.swapaxes(0, 1))]
    names = {slug(m): k for k, m in reversed((polity.NAMED | polity.EXTRA).items())}
    first, rows = {}, []
    order = sorted(range(len(R)), key=lambda i: (R[i]["name"] not in names, R[i]["name"]))          # a class goes by its named member
    for i in order:
        name = R[i]["name"]
        v = [None if math.isnan(x) else float(f"{x:.3g}") for x in mean[i]]
        rows.append({"id": name, "name": names.get(name), "slots": name.split("-"),
                     "same": first.setdefault(np.nan_to_num(X[i], nan=-9).round(6).tobytes(), name), "v": v})
    OUT.mkdir(exist_ok=True)
    lines = lambda xs: "[\n" + ",\n".join(json.dumps(x, separators=(",", ":")) for x in xs) + "\n]\n"                    # noqa: E731
    (OUT / "properties.json").write_text(lines(
        {"key": k, "label": a, "group": g, "better": b, "text": t, "noise": round(s, 4)} for (k, a, g, b, t), s in zip(P, noise)))
    (OUT / "mechanisms.json").write_text(lines(rows))
    print(len(rows), "mechanisms,", len(first), "different;", len(P), "properties; slots:", ", ".join(SLOTS))


if __name__ == "__main__":
    main()
