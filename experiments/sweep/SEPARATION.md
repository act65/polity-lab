# Do the properties tell mechanisms apart?

Written by `separation.py`; don't edit. Code `96fbe2b98ab50f46`.

267 pairs of mechanisms that differ in one slot; 82 numbers each, on four sets of electorates. A pair is told apart if the property that separates it best on two of them does so again on the other two.

| slot | pairs | told apart by the first properties | by all | differ, but not reliably | identical |
|---|---|---|---|---|---|
| voters | 37 | 37 | 36 | 1 | 0 |
| weight | 35 | 30 | 35 | 0 | 0 |
| cost | 40 | 3 | 33 | 6 | 1 |
| ballot | 40 | 36 | 39 | 1 | 0 |
| count | 35 | 25 | 28 | 4 | 3 |
| budget | 40 | 3 | 22 | 8 | 10 |
| check | 40 | 28 | 36 | 0 | 4 |
| all | 267 | 162 | 229 | 20 | 18 |

The same test told 56 of 3237 mechanisms apart from themselves.

## Not told apart

| slot |  | the rest of the mechanism | numbers that differ at all |
|---|---|---|---|
| ballot | ranked / approval | jury one free most net quorum | 56 |
| budget | equal_shares / net | all one linear score runoff quorum | 3 |
| budget | equal_shares / net | dictator one free score most none | 0 |
| budget | equal_shares / net | dictator one linear market most none | 0 |
| budget | equal_shares / net | jury owed free single most groups | 3 |
| budget | equal_shares / net | jury owed linear signed most groups | 0 |
| budget | equal_shares / net | panel one free score runoff groups | 0 |
| budget | equal_shares / net | panel one quadratic approval lottery groups | 2 |
| budget | net / equal_shares | dictator one linear approval most quorum | 0 |
| budget | net / equal_shares | dictator one quadratic ranked split_cycle groups | 0 |
| budget | net / equal_shares | dictator one quadratic single lottery none | 3 |
| budget | net / equal_shares | jury coins linear ranked lottery groups | 0 |
| budget | net / equal_shares | jury one free ranked veto groups | 3 |
| budget | net / equal_shares | jury one linear score most groups | 0 |
| budget | net / equal_shares | jury one quadratic signed most groups | 3 |
| budget | net / equal_shares | panel coins linear ranked split_cycle none | 4 |
| budget | net / equal_shares | panel one free score split_cycle groups | 0 |
| budget | net / equal_shares | panel one linear score most groups | 0 |
| budget | net / equal_shares | panel owed linear approval most none | 4 |
| check | none / quorum | dictator one quadratic single lottery net | 0 |
| check | none / quorum | jury owed free signed most net | 0 |
| check | none / quorum | panel owed linear approval most net | 0 |
| check | quorum / none | panel one quadratic market most equal_shares | 0 |
| cost | free / quadratic | all coins approval lottery equal_shares none | 3 |
| cost | free / quadratic | jury coins approval most equal_shares none | 4 |
| cost | free / quadratic | jury one score pairwise equal_shares none | 4 |
| cost | linear / quadratic | all coins ranked split_cycle net groups | 3 |
| cost | quadratic / free | dictator one ranked split_cycle net groups | 0 |
| cost | quadratic / free | jury one single lottery equal_shares none | 4 |
| cost | quadratic / free | panel one market most equal_shares quorum | 4 |
| count | lottery / most | dictator one quadratic single net none | 0 |
| count | lottery / pairwise | jury coins linear ranked net groups | 65 |
| count | most / lottery | dictator one linear approval net quorum | 0 |
| count | most / pairwise | jury one free ranked net quorum | 59 |
| count | most / split_cycle | dictator one free score equal_shares none | 4 |
| count | split_cycle / pairwise | panel coins linear ranked net none | 6 |
| count | split_cycle / plurality_veto | dictator one quadratic ranked net groups | 0 |
| voters | jury / dictator | one free ranked most net quorum | 73 |

## Which properties do the work?

The fewest found that keep every clear difference (clear on both halves of the electorates), best first.

| property | pairs added | pairs it separates at all |
|---|---|---|
| purse.budget_efficiency | 100 | 100 |
| lifetime.lifetime_efficiency | 64 | 99 |
| work.bits | 26 | 80 |
| purse.small_camps_money | 13 | 84 |
| propaganda.swayed | 12 | 76 |
| issues16.decided | 5 | 80 |
| options16.efficiency | 4 | 87 |
| power.rich | 3 | 38 |
| sanity.pareto | 3 | 32 |
| clones.gain | 1 | 48 |
| purse.left_out | 1 | 91 |
| purse.spent | 1 | 83 |

## Redundancy

Rank correlations over 3237 mechanisms. 77 numbers; 7 independent ones hold 80% of the variation, and 13 hold 90%. For the first properties alone: 20 numbers, 4 for 80%, 6 for 90%.

Within 0.95 of each other, so one of each will do:

* `capture.bribes`, `issues4.bribes`
* `change.follow`, `change.track`
* `fog.fog_1`, `fog.fog_3`, `fog.shared_mistakes`, `issues4.efficiency`, `jury.accuracy`, `polarised.efficiency`, `spatial.efficiency`
* `grip.grip_early_10`, `grip.grip_early_30`
* `issues16.neglected`, `issues4.neglected`
* `minority.region_45`, `minority.scattered_30`
* `polarised.worst_decile`, `spatial.worst_decile`
* `propaganda.misled_loss`, `propaganda.swayed`
* `sanity.pareto`, `sanity.unanimous`
* `turnout.turnout_30`, `turnout.turnout_50`
