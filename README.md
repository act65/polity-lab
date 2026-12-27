# polity-lab: what do these mechanisms do?

[`polity`](https://github.com/act65/polity) runs mechanisms for deciding together; this repository asks what they are like. It depends on the library, and
the library knows nothing about it. New mechanisms go there; new ways to measure them, and the results, go here. It uses the copy of polity next to it:

```bash
git clone git@github.com:act65/polity.git ../polity
```

A result is stamped with a hash of the code that made it (the lab's and polity's), so changing either makes results stale, and a rerun replaces them. It also
records both commits. Results from before 2026-12-26 were made when this was the `research/` folder of polity: `moved_from` is the hash they had then. Only the
stamping code has changed since.

| | |
|---|---|
| [`PROPERTIES.md`](PROPERTIES.md) | every property, defined |
| [`TODO.md`](TODO.md) | what to measure next |
| [`polity_lab/`](polity_lab) | the instruments: electorates, elections, properties, strategies, worked examples |
| [`experiments/profile/`](experiments/profile) | every mechanism × every property × N from 11 to 1001 → [`SUMMARY.md`](experiments/profile/SUMMARY.md) |
| [`experiments/strategy/`](experiments/strategy) | every mechanism against a public that plays to win, and a cleverer adversary → [`SUMMARY.md`](experiments/strategy/SUMMARY.md) |
| [`experiments/scale/`](experiments/scale) | every named mechanism with more people, questions, options and entanglement → [`SUMMARY.md`](experiments/scale/SUMMARY.md) |
| [`experiments/sweep/`](experiments/sweep) | every property of every *legal* mechanism, and whether the properties tell them apart → [`SEPARATION.md`](experiments/sweep/SEPARATION.md) |
| [`explorer/`](explorer) | the website, **https://act65.github.io/polity-lab/**: compare and rank the rules, [follow ten people through any of them](https://act65.github.io/polity-lab/mechanisms.html), and [what every property means](https://act65.github.io/polity-lab/properties.html), with examples. To see it locally: `python -m http.server -d explorer`, then open http://localhost:8000 |
| [`experiments/scenarios/`](experiments/scenarios) | every mechanism on famous paradoxes and thought experiments → [`SUMMARY.md`](experiments/scenarios/SUMMARY.md) |

```bash
uv run --extra test pytest -n 8                       # the instruments, against known answers
uv run python experiments/scenarios/run.py  && uv run python experiments/scenarios/summarise.py
uv run python experiments/profile/run.py    && uv run python experiments/profile/summarise.py
uv run python experiments/strategy/run.py   && uv run python experiments/strategy/summarise.py   # 10 minutes on 21 cores
uv run python experiments/scale/run.py      && uv run python experiments/scale/summarise.py
uv run python experiments/sweep/run.py --first 330 && uv run python experiments/sweep/separation.py  # leave out --first for all 3,237
```

Nearly all the running time is compilation. These make a rerun much faster, and stop the workers fighting over cores:

```bash
export JAX_COMPILATION_CACHE_DIR=~/.cache/jax-polity
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
```

**The website** is `explorer/` as it is, put online by [a GitHub action](.github/workflows/pages.yml) on every push to `main` that changes it. `experiments/sweep/export.py`
writes `mechanisms.json` and `properties.json` from the results: run it and commit them. `experiments/trace/run.py` writes `traces.json`, what `polity` does with ten people under every rule (4 minutes on 20 cores). `slots.json` and `definitions.json` are written by hand, and
`tests/test_definitions.py` checks the arithmetic, the numbers quoted, and that no property or answer is missing.

**To add a mechanism**, name it in `polity.EXTRA` (or `polity.register` a count and name that): every experiment picks it up.
**To add a worked example**, add a `Case` to `scenarios.py`. **To add a property**, write
`f(setup, key) -> dict` using `vote.elections` (one election) or `society.run` (many questions, many rounds), add it to `suite.measure`, define it in
`PROPERTIES.md` and `explorer/definitions.json`, and test it where you know the answer. Keep to the shapes that `suite.py` uses already, and it costs next to nothing.

What every mechanism is assumed to be given (sincere voters, equal credits, one party per option, half of the liquid voters delegating
to a like-minded friend, and so on) is listed at the top of [`polity_lab/vote.py`](polity_lab/vote.py) and [`polity_lab/society.py`](polity_lab/society.py). Results depend on these.

## First findings (2026-12-25)

From the profile and scenario summaries; 29 mechanisms, sincere voters, made-up electorates, 200–400 of them per number.
Read them as a map of where to look, not as verdicts.

1. **How capture scales depends on who votes, more than on how votes are counted.** Where people really agree about something
   (spatial electorates), buying the outcome under any rule where everybody votes takes a constant share of them (β ≈ 1). Fixed-size offices
   take a fixed number however big the society: 1 or 2 people for a jury of five, against 187 of 1001 for plurality.
   Letting the jury grow as √N raises that to 10, with β ≈ 0.4.
2. **Lots resist infiltration and not bribery.** With random recruits a jury is as hard to capture as anything (382 of 1001).
   So the case for sortition rests on secrecy, rotation and jury size, and there are no numbers here on the first two.
   Liquid democracy has the same gap: 26 bribes against 251 recruits.
3. **When elections are nearly tied, everything is fragile.** In impartial electorates about √N votes swing every counting rule.
4. **The proportional veto was the hardest counting rule to capture**, among those that still decide (483 bribes of 1001; the next is
   futarchy, 388). It pays in total welfare when tastes are unrelated (efficiency 0.71 against 0.99 for score), and **copies break it**:
   one extra copy of an option that 40% loathe is enough to get it through. Plurality veto isn't moved by copies, but it
   let that option through from the start.
5. **No counting rule is plural.** With a steady 70/30 split, everything that counts one question at a time gives the 30% nothing.
   What helped was linking questions: quadratic votes (0.95 of a proportional share), perpetual voting (1.00) and
   lots (1.00). Quadratic voting did it with the higher welfare (0.87 of the best, against 0.26 for perpetual).
6. **Quadratic voting on a single question is little more than score voting.** With all credits spent on one question, strength of feeling
   cancels out, and it fails *tyranny* and *gladiators* like the rest.
7. **Unanimity stops working early.** With 5 options and unrelated tastes it decided nothing at all by N = 101.

### When people play to win (2026-12-25)

From [`experiments/strategy/SUMMARY.md`](experiments/strategy/SUMMARY.md): 101 voters, 5 options, spatial electorates, like-minded groups
of 20 acting together unless it says otherwise; 60 electorates per number, so differences of a few hundredths between rules mean little.

8. **Strategy narrows the gap between rules.** The rules that do best with honest voters lose most (score 1.00 → 0.93, quadratic 1.00 → 0.94,
   Borda 0.99 → 0.94), and plurality gains (0.83 → 0.91), because its voters stop wasting votes.
9. **The Condorcet rules hardly moved** (0.99 → 0.98): 2% of ballots were lies, and none at all with groups of 5.
10. **The proportional veto pays for its toughness.** Against the cleverer adversary it is still the hardest counting rule to capture (405 bribes of
   1001; the next that reliably decides is futarchy, 313), but a strategic public takes it from 0.98 to 0.89, and from 0.97 to 0.90 in
   polarised electorates, the largest loss there.
11. **The simple adversary was a fair guide.** Searching cut the bribes needed by 0–30% for most rules and left the scaling alone
   (β ≈ 1 where everybody votes). The exception is the senate: `bicameral` falls from 147 to 78. Random recruits gain little by being clever.
12. **Several outcomes are possible.** Replaying an electorate with other calls and polls gave a different winner 25–30% of the time
   under Borda, score and quadratic votes, and 5% under the Condorcet rules.
13. **Consensus is easy to block.** With groups of 5 its efficiency falls from 0.81 to 0.24, as small groups learn to say no.

### Under strain (2026-12-26)

From [`sweep/SEPARATION.md`](experiments/sweep/SEPARATION.md), [`scale/SUMMARY.md`](experiments/scale/SUMMARY.md) and the named mechanisms in `sweep/results`
(means of four sets of electorates).

14. **The first properties could hardly see two of the seven slots.** Changing only the price of votes, or only the budget rule, was noticed in 3 of 40
   pairs each; with the second set it's 33 and 22. Over all slots, 162 → 229 of 267. Of the 38 pairs left, 34 differ in at most 6 of the 82 numbers, mostly
   because so few people hold office that the slot can't matter (a dictator needs no quorum), or because the price only applies to projects.
   The other 4 are small juries whose results are too noisy for this test.
15. **More questions make capture cheap.** With 1000 voters and attention for 3 questions, buying one question of 16 takes 80 people under approval, against
   322 if it is the only one; under quadratic voting 40 against 323, as a paid voter can put all their credits on it.
16. **Equal shares is the budget rule that serves small camps, at a price.** Two camps with 40% of the people get none of the money for their own projects under
   approval, and 0.83 of a proportional share under equal shares; total worth falls from 0.99 to 0.81, and 2% rather than 25% are left with nothing.
17. **Limited attention is itself plural.** Under majority rule a 30% camp wins half its share of decisions once people can't vote on everything, and
   nothing when they can.
18. **Quadratic prices resist invented people only if credits are scarce.** An adversary with a fifth of all credits wins 14% of the time however many identities it
   makes up. If every invented member gets a full allowance, 0.6 of them per real person are enough, as under approval. And if credits can be
   bought, the richest tenth hold a third of the power.
19. **Terms of office undo capture.** Whoever buys a whole jury has every decision for one term, and 20% of them later, no more than under approval.
   Where wealth is weight, capture lasts (0.84 → 0.83).

### Every legal mechanism (2026-12-26)

From all 3,237 in `sweep/results`; look for yourself in [`explorer/`](explorer). 2,463 of them behave differently. Sincere voters, 31 to 101 people, juries of 5.
A *swap* changes one slot and nothing else, averaged over every pair of mechanisms where that is legal.

20. **Who votes matters most.** That slot alone holds 45% of the variation in welfare (ordinary politics), 49% in bribes needed and 59% in equality of power.
   All 483 distinct rules with welfare above 0.9 let everybody vote. The price of votes and the budget rule hold about nothing, except where money is spent.
21. **Few good rules are also proportional, and there are three ways to do it.** Of those 483, 78 give a 30% camp within a fifth of its share of decisions.
   All of them simply add up votes, and get there by weight owed to past losers, a market, or signed votes at quadratic prices. No cleverer count does it.
22. **The proportional veto is nearly free protection, if voters are honest.** Swapped in for adding up, it costs no welfare on average and raises the recruits
   needed by 0.18 and the invented members by 0.21. The only rules with welfare above 0.9 that need bribes for over 40% of the people use it. Finding 10 is the catch.
23. **Requiring every group's consent backfires for small camps.** Adding the `groups` check cuts a 30% camp's share of decisions by 0.18 and small camps' share of money
   by 0.77: it blocks what they want as well as what they fear.
24. **No rule wins everywhere; score ballots counted head to head come closest.** With equal shares or a price on votes to protect small camps' money,
   they are in about the top fifth on all five of the explorer's goals (capture, minorities, outcomes, scale, good behaviour), on either half of the electorates. The goals are our choice of properties, equally weighted, and ranks
   make small differences look large.

### Known weaknesses

* The adversary moves once and nobody defends. In the profile it has one simple strategy; `experiments/strategy` searches, over a menu.
* For rules that use lots, `properties.capture` rolls the dice once per electorate and stops at the first success, so it reads low
  (the lottery: 375, where the search, which rolls more, says 446).
* Strategic voters pick from a menu of orders, believe the poll, and don't expect others to react. They can't choose how much to spend, whom to
  delegate to, or to lose now for influence later, so perpetual voting and conviction look like approval here.
* The jury test in the profile assumes independent errors; *shared mistakes* in the suite doesn't.
* The noise yardstick in `separation.py` is pooled over all pairs, so it is too strict for steady rules and too kind to noisy ones; it told 56 of
  3,237 mechanisms apart from themselves.
* In `society.py` the adversary against a party system pays voters at random; it doesn't think of buying the founders.
* Settings are the library's defaults (a jury of 5, a house of 5 seats). Small houses explain much of `mmp`'s noise.
