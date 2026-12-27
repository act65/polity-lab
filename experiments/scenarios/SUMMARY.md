# Worked examples

Written by `summarise.py`; don't edit. 2026-12-25.

## One choice

How often each mechanism picks what the ideal asks for. The ideals conflict (*veto core* rejects a majority's favourite; *weak centrist* rejects a Condorcet winner), so the order of the rows is for reading, not a ranking.

* **tennessee**: Four cities vote on the capital; each prefers whatever is nearest. *Ideal: Nashville, because the Condorcet winner should win.* (the standard textbook example)
* **burlington**: Mayor of Burlington, Vermont, 2009, at one voter in 40. Montroll would have beaten either rival alone. *Ideal: Montroll, because the Condorcet winner should win.* (https://pi.math.cornell.edu/~bhwang/1340/math1340_02.pdf)
* **spoiler**: 55 of 100 want a park and are split between two much alike; 45 want a road. *Ideal: park A or park B, because similar options shouldn't hurt each other.* (vote splitting; Tideman 1987)
* **compromise**: Two camps, 51 to 49, want opposite things; both could live with the middle. *Ideal: middle, because most total welfare, and nobody miserable.* (govern-mechanisms, notes/benchmarks.md 1.5)
* **tyranny**: 60 mildly prefer a plan that would ruin the other 40. *Ideal: status quo, because a majority shouldn't ruin a minority for a trifle.* (Madison; Mill; notes/benchmarks.md 1.7)
* **gladiators**: 98 spectators would enjoy the games a little; 2 would die in them. *Ideal: no games, because nobody is sacrificed, though the total says yes.* (notes/benchmarks.md 1.1)
* **veto core**: a is the first choice of two in three, and the last of everybody else. *Ideal: b, because a third may rule out a quarter of the options.* (Ianovski & Kondratev 2021, Prop. 10)
* **weak centrist**: Two strong camps, and a centrist whom hardly anyone puts first. *Ideal: left or right, because winning needs real support, not just few enemies.* (an argument against Condorcet methods)

| mechanism | tennessee | burlington | spoiler | compromise | tyranny | gladiators | veto core | weak centrist |
|---|---|---|---|---|---|---|---|---|
| direct_qv | 1 | 1 | 1 | 1 | 0 | 0 | 1 | 1 |
| approval | 1 | 1 | 1 | 1 | 0 | 0 | 1 | 1 |
| score | 1 | 1 | 1 | 1 | 0 | 0 | 1 | 1 |
| perpetual | 1 | 1 | 1 | 1 | 0 | 0 | 1 | 1 |
| equal_shares | 1 | 1 | 1 | 1 | 0 | 0 | 1 | 1 |
| futarchy | 1 | 1 | 1 | 0 | 1 | 0 | 0.5 | 1 |
| veto | 1 | 1 | 1 | 1 | 0 | 0 | 1 | 0 |
| cumulative | 0.32 | 1 | 1 | 1 | 0 | 0 | 0 | 1 |
| star | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 1 |
| borda | 1 | 1 | 1 | 0 | 0 | 0 | 1 | 0 |
| conviction | 0.5 | 1 | 1 | 1 | 0 | 0 | 0.49 | 0 |
| sortition | 0.39 | 0.43 | 0.64 | 0.71 | 0.31 | 0 | 0.48 | 1 |
| panel | 0.41 | 0.37 | 0.55 | 0.42 | 0.37 | 0 | 0.75 | 0.91 |
| condorcet | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| consensus | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 1 |
| plurality_veto | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| split_cycle | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| dictator | 0.28 | 0.31 | 0.57 | 0 | 0.36 | 0.02 | 0.32 | 0.94 |
| lottery | 0.25 | 0.27 | 0.53 | 0 | 0.4 | 0.03 | 0.34 | 0.95 |
| bicameral | 0.22 | 0.09 | 0.55 | 0 | 0.37 | 0 | 0.02 | 1 |
| judgement | 0 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| hare | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 1 |
| direct_majority | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| mmp | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| liquid | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| plutocracy | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| autocracy | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| double_majority | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Several decisions

* **Anscombe**: share of issues that go to their majority, and share of voters who lose most issues.
* **discursive**: how often the group's three answers are consistent.
* **film night**: share of nights that go to one friend in three (a third is proportional).
* **districts**: projects built in the district with 40% of the people, of 5 (2 is proportional).
* **Olson**: how often a wall worth 1 to all 100 is built, against statues worth 2 to ten people each, when everyone has time for one question.
* **flooding**: how often an option that 40% loathe wins, with 0, 1, 2 and 4 copies of it added.

| mechanism | Anscombe: issues | Anscombe: losers | discursive | film night | districts | Olson | flooding |
|---|---|---|---|---|---|---|---|
| direct_qv | 1 | 0.6 | 0 | 0 | 0 | 0 | 1 / 1 / 1 / 0 |
| approval | 1 | 0.6 | 0 | 0 | 0 | 0 | 0 / 1 / 1 / 1 |
| score | 1 | 0.6 | 0 | 0 | 0 | 0 | 0 / 1 / 1 / 1 |
| perpetual | 1 | 0.6 | 0 | 0.33 | 0 | 0 | 0 / 1 / 1 / 1 |
| equal_shares | 1 | 0.6 | 0 | 0 | 2 | 0 | 0 / 1 / 1 / 1 |
| futarchy | 1 | 0.6 | 0 | 0 | 0 | 0 | 0 / 0 / 1 / 1 |
| veto | 1 | 0.6 | 0 | 0 | 0 | 0 | 0 / 1 / 1 / 1 |
| cumulative | 0.33 | 0 | 0 | 0 | 1 | 0 | 0 / 0.7 / 0.72 / 0.8 |
| star | 1 | 0.6 | 0 | 0 | 0 | 0 | 1 / 1 / 1 / 1 |
| borda | 1 | 0.6 | 0 | 0 | 0 | 0 | 1 / 1 / 1 / 1 |
| conviction | 1 | 0.6 | 0 | 0.33 | 1 | 0 | 0 / 0 / 1 / 1 |
| sortition | 1 | 0.6 | 0 | 0 | 1.5 | 1 | 0.7 / 0.7 / 0.7 / 0.39 |
| panel | 0.71 | 0.33 | 0 | 0 | 1.8 | 1 | 0.64 / 0.64 / 0.64 / 0.64 |
| condorcet | 1 | 0.6 | 0 | 0 | 0 | 0 | 1 / 1 / 1 / 1 |
| consensus | 1 | 0.6 | 0 | 0 | 0 | 0 | 1 / 0 / 0 / 0 |
| plurality_veto | 1 | 0.6 | 0 | 0 | 0 | 0 | 1 / 1 / 1 / 1 |
| split_cycle | 1 | 0.6 | 0 | 0 | 0 | 0 | 1 / 1 / 1 / 1 |
| dictator | 0.59 | 0.72 | 1 | 0.35 | 1.9 | 1 | 0.62 / 0.62 / 0.62 / 0.62 |
| lottery | 0.62 | 0.46 | 0.52 | 0.34 | 0 | 0 | 0.6 / 0.6 / 0.6 / 0.6 |
| bicameral | 0 | 0.4 | 1 | 0 | 0 | 0 | 0.64 / 0.65 / 0.64 / 0.64 |
| judgement | 1 | 0.6 | 0 | 0 | 0 | 0 | 1 / 1 / 1 / 1 |
| hare | 1 | 0.6 | 0 | 0 | 0 | 0 | 1 / 1 / 1 / 1 |
| direct_majority | 1 | 0.6 | 0 | 0 | 0 | 0 | 1 / 0 / 0 / 0 |
| mmp | 0 | 0.4 | 1 | 0 | 0 | 0 | 1 / 0.06 / 0 / 0 |
| liquid | 1 | 0.6 | 0 | 0 | 0 | 0 | 1 / 0 / 0 / 0 |
| plutocracy | 1 | 0.6 | 0 | 0 | 0 | 0 | 1 / 0 / 0 / 0 |
| autocracy | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 / 0 |
| double_majority | 1 | 0.6 | 0 | 0 | 0 | 0 | 1 / 0 / 0 / 0 |
