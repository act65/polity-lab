# TODO

**S** is one function, **M** adds state or a new experiment, **L** changes the shape of the lab. Todos about mechanisms are in [polity](https://github.com/act65/polity/blob/main/TODO.md).

- [x] Strategic voters: groups that answer a poll, and an adversary that searches (`polity_lab/strategy.py`)
- [x] Turnout, power, invented members, propaganda, sanity rules, minorities, budgets, change, lasting capture, scale (`stress.py`, `society.py`)
- [x] Correlated errors in the jury test (*shared mistakes*); still to do: how they scale with N
- [x] The full sweep: all legal mechanisms on `suite.py` (`experiments/sweep`), and a page to explore it (`explorer/`)
- [ ] Real ballots (PrefLib, Pabulib) next to the made-up electorates
- [ ] Sweep `Settings`: nobody has

## Strategic behaviour (the sweep assumes sincere voters)

The full sweep measures honest voters under every rule. What is left to do about dishonest ones, roughly in order:

- [ ] M  Strategy for the whole sweep. `experiments/strategy` covers the 29 named mechanisms; first cut the 3,237 down to distinct rules (merge those
      with identical numbers) and to a shortlist, then run `strategy.respond` and `strategy.attack` on those. Add the results to the explorer
- [ ] M  Put a strategic public through `stress.py` and `society.py`: does strategy undo what equal shares, quadratic votes and perpetual voting do for
      minorities? `society.run` needs a `said` next to its `V`
- [ ] M  Lies on budgets: hiding support for a project that will pass anyway (free riding is the known weakness of equal shares)
- [ ] M  A larger menu of lies, or a learned one, for ballots that say more than an order: say-no votes, how much to spend and on which question,
      whom to delegate to
- [ ] L  Strategy over many rounds: losing on purpose to save up influence (perpetual, conviction, credits that keep). Needs learning
- [ ] M  An adversary who knows the institution: buys the founders of parties, the delegates with most votes behind them, the senate; picks the question
      hardly anybody looks at
- [ ] M  Capture spread over several rounds, for mechanisms with memory, with a budget to spread
- [ ] M  Defenders: a public that answers the adversary back
- [ ] L  A briber who pays, with prices, under open and secret ballots (polity's FUTURE, question 4)
- [ ] M  Strategic candidates: who stands, which options and copies are put forward, in what order (agenda)
- [ ] S  Check the search on small cases against brute force for every kind of ballot, not only on rankings
