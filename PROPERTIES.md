# Properties, defined

What each number in the profiles means, and what it doesn't. Code: [`polity_lab/properties.py`](polity_lab/properties.py).

**Notation.** *N* voters, *m* options. *v<sub>i</sub>(x)* is what option *x* is really worth to voter *i*, scaled for each voter
to mean 0 and standard deviation 1. *U(x)* is the mean of *v<sub>i</sub>(x)* over voters. *w* is the winner, random if the mechanism is.
𝔼 is over electorates and the mechanism's dice.

The scaling is an ethical choice: it says that everybody cares equally, about everything. Strength of feeling then
matters between a voter's options but not between voters. Only *intensity efficiency* and the worked examples drop it.

## Is the outcome any good?

| Property | Definition | Read it as |
|---|---|---|
| **Efficiency** | 𝔼 *U(w)* / 𝔼 max<sub>x</sub> *U(x)*, no decision counting 0 | 1 is the best for the total; 0 is a random option; it can go below 0 |
| **Floor** | the mean of *v<sub>i</sub>(w)* over the worst-off tenth of voters | higher is kinder; standard deviations |
| **Condorcet** | P(*w* beats every rival head to head, given that some option does) | majority rule, taken seriously |
| **Veto core** | P(*w* is in the proportional veto core) | 1: no group is made to swallow what its size entitles it to refuse. A group *T* may refuse ⌈m·\|T\|/N⌉ − 1 options; *x* is outside the core if some *T* could refuse everything but options that all of *T* prefer to *x* (Moulin 1981). Compare with *core size*, the score of a random option |
| **Accuracy** | P(*w* is the right answer) when one option is best for all by 1, seen by each through independent noise of 3 | the wisdom of the crowd. Independent errors flatter large *N* |

## What does capture cost?

An adversary wants the option with the lowest *U*. Its people vote for that, burying popular rivals.

| Property | Definition |
|---|---|
| **Recruits** | the smallest *k* such that *k* members, a **random** set fixed in advance, get it with probability ½ |
| **Bribes** | the smallest *k* when members are **chosen** after offices are filled and votes delegated: heaviest votes first, then those who mind least |

*Recruits* models fake identities, infiltration and movements; *bribes* models lobbying. Fitting *k ∝ N^β* gives the **capture
exponent** β: 1 is a constant share of the people, ½ is √N, and 0 is a fixed number of people however big the society.
Both are upper bounds on what an adversary needs, since a cleverer one might manage with fewer. The adversary moves once.

The **clever** version ([`strategy.attack`](polity_lab/strategy.py)) knows how everybody else will vote and searches: over what to say (the
target first and the rivals in every order; the target alone; a decoy first), over sharing different lies out among its
people, and, for bribes, over whom to approach (those who mind least, the leader's keenest, the target's worst enemies, or whoever backs
the strongest rival). It's judged on dice it hasn't seen. Still an upper bound; on 7 voters and 3 options it came within 0.09 of the
success rate of brute force. Nobody defends.

## Can you game it?

| Property | Definition |
|---|---|
| **Manipulable** | P(one voter gains, on average over the dice, by voting as if they held some other order of their values) |
| **No-show** | P(one voter gains by staying at home) |
| **Clone drift** | total variation between the results before and after one option gets a near-identical twin, the twins counted as one; what two tries at the same election differ by is taken off |
| **Clone gain** | the change in the family's chance of winning: negative is vote splitting, positive is teaming |

## What if everybody plays to win?

[`strategy.respond`](polity_lab/strategy.py). Starting from the truth, a call goes out to a random voter and the *g* − 1 most
like-minded. They know how everybody would vote now, give or take (each other voter has a 30% chance of voting like somebody else), but not
the lots. They consider the truth, "only *a*", "anything but *b*" and "*a* first, *b* last", all saying the same, and adopt a lie
if it clearly gains them something on average and nobody in the group expects to lose; if the truth does as well, they tell it. Then the
next group. After three rounds of the electorate, on average, results are read off at four moments and compared with honest voting in the same
electorates with the same dice. *g* is a dial from individuals to organised parties.

| Property | Definition |
|---|---|
| **Honest, strategic** | efficiency before and after, on what people really want |
| **Lying** | the share of ballots that differ from the honest one |
| **Moved** | P(the winner isn't the one honesty would have given) |
| **Forks** | P(two replays of one electorate, with other calls and polls, have different winners at the same moment): is there one outcome, or several? |
| **Restless** | the share of the last round of calls that changed somebody's vote: 0 is settled |

## Is it plural?

Two camps of 70% and 30% disagree on 4 questions a round for 10 rounds, and don't always care equally.

| Property | Definition |
|---|---|
| **Per head** | (the 30%'s share of decisions won) / 30%. 0 is rule by the majority, 1 is proportional |
| **Intensity efficiency** | welfare achieved / the most possible, in *unscaled* values: does the side that cares more win? |

## How fast, and how much work?

| Property | Definition |
|---|---|
| **Decided** | P(a round produces a decision) |
| **Rounds to fund** | the median number of rounds until a project costing a tenth of the budget passes, wanted by a share *q* |
| **Work** | voters who fill in a ballot × log₂(ballots they could cast on one choice), in bits. Learning about the options isn't counted, and is probably most of the real cost |

# Under strain

The second set, in [`stress.py`](polity_lab/stress.py) (one election) and [`society.py`](polity_lab/society.py) (many questions, many rounds).
[`suite.py`](polity_lab/suite.py) measures everything once, and `experiments/sweep` applies it to every legal mechanism.
Welfare is always for everybody, on what they really want. "Efficiency" is as above.

## Who turns out, and who has power?

| Property | Definition |
|---|---|
| **Turnout 10, 30, 50** | efficiency when that share votes, at random. The rest are silent, and a quorum counts them |
| **Uneven turnout** | the same with two camps, when 90% of the smaller (35%) votes and 30% of the larger |
| **Equality** | (Σp)² / (N Σp²), *p<sub>i</sub>* = 𝔼 *v<sub>i</sub>(w)* when nobody has anything in common, for given offices, wealth and delegations. 1: everybody has the same power; 1/N: one has it all. For a jury it's the power of today's jury, not of all who might have been drawn |
| **Rich** | the richest tenth's share of Σp: 0.1 is their due |
| **Rich, buying** | the same if credits cost money, so everybody has them in proportion to wealth |

## Who can be bought, invented or misled?

| Property | Definition |
|---|---|
| **Fakes** | invented members per real person before the worst option wins half the time; none if doubling the electorate isn't enough |
| **Rich, one / many** | P(the worst option wins) for an adversary with a fifth of everybody's credits and wealth, as one extra person; and shared out over as many invented people as suits it best |
| **Swayed** | how much more often the worst option wins if a message makes it look 3 standard deviations better to half the voters. **Misled loss**: the efficiency that costs |
| **Fog 1, 3** | efficiency when each voter sees their own interest through noise of that size |
| **Shared mistakes** | the jury test, with part of each voter's error common to their group |
| **Grip, early and late** | an adversary pays the 10% (30%) with most power on day one, and wants the worst option on 4 questions for 16 rounds. The share of decisions it holds in the first four rounds and in the last four |
| **Scar** | the welfare still missing, in the four rounds after its people are let go |

## Good behaviour

How often a rule is caught, among random electorates, with the same dice before and after. 0 isn't a proof.

| Property | Caught when |
|---|---|
| **Monotone** | some voters move the winner to the top, and it loses (8 tries) |
| **Pareto** | an option wins though everybody prefers one particular other |
| **Unanimous** | everybody's favourite doesn't win |
| **Irrelevant** | a losing option is withdrawn, and the winner changes. No rule that always decides, on rankings, avoids it but a dictator's (Arrow) |

## Minorities, money and time

| Property | Definition |
|---|---|
| **Region / scattered 10, 30, 45** | (share of decisions won by a camp that always wants something else) / (its share of the people), when it fills whole regions and when it is spread evenly. 1 is proportional. There are 4 questions and attention for 3, so a camp can win what the rest don't care about; *per head*, above, has no such openings |
| **Lifetime floor, efficiency** | mean welfare over 64 decisions for the tenth who did worst, when everybody keeps their place in a plane and new options come by |
| **Same losers** | the correlation between what people got in the first half of life and in the second. 0: it evens out |
| **Budget efficiency** | 24 projects, money for 12, three regional camps (60, 25 and 15%): total worth bought / the most possible |
| **Small camps' money** | the two smaller camps' share of what camps got for their own projects / their share of the people |
| **Left out** | the share of voters who are no better off for all the money spent. **Spent**: the share of the money that was |
| **Follow** | opinion jumps halfway through 16 rounds: efficiency in the next four rounds |
| **Track** | opinion wanders all the time: efficiency throughout |
| **Churn** | opinion stands still but for whims: how much more often the decision changes than the best option does |

## Scale

| Property | Definition |
|---|---|
| **Questions** | *q* at once (1, 4, 16), attention for 3, different people caring about different ones: efficiency; **neglected**, the share of questions that under a tenth of the people look at; **bribes**, to capture one of them half the time |
| **Options** | efficiency with 2 to 16 |
| **Entanglement** | 6 yes-or-no questions, each one's worth depending on *k* others (Kauffman's NK landscapes, part shared and part personal). Everybody judges each question as if the rest will stay as it is. Efficiency of the last three rounds against the best *set* of answers; **settled**: P(the last round changed nothing) |
| **Disagreement** | efficiency and floor when nearly everybody agrees, and when two halves want opposite things |
| **People** | everything in the first set, from 11 to 1001; questions, from 30 to 1000 |

## Not measured

Whether people can understand the rule, trust it, or check the count; legitimacy; deliberation; who sets the agenda; secrecy, which needs a
briber who pays only for what it can check; play over many rounds, such as losing on purpose to save up influence. That a rule treats voters
and options alike (anonymity, neutrality) follows from how the counts are written, and isn't tested; *equality* would show the first.
A mechanism that looks good here has passed some tests, not all of them.
