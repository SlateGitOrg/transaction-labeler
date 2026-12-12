# transaction-labeler

[![CI](https://github.com/SlateGitOrg/transaction-labeler/actions/workflows/ci.yml/badge.svg)](https://github.com/SlateGitOrg/transaction-labeler/actions/workflows/ci.yml)

![transaction-labeler](assets/hero.png)

transaction-labeler files bank transactions into eight expense categories without a single hand label. Eighteen heuristic rules (vendor keyword lists, MCC code tables, a recurring-payment detector, amount bands, weekend and payday patterns) vote on each transaction. A Dawid-Skene label model, fitted by EM, learns each rule's confusion matrix from the pattern of agreement alone, so it recovers how accurate every rule is, flags a duplicated rule, and out-votes plain majority vote. A scikit-learn classifier trained on the resulting soft labels then labels the rows no rule covers. All data is synthetic and comes from a seeded generator that knows every transaction's true category, which is what lets the project check the label model against the truth it never saw.

## The problem

A small-business bookkeeping product has to file bank transactions into expense categories before it has any labelled data. The accountants on the team can write rules (merchant keywords, MCC code ranges, recurring same-amount payments, amount bands), but each rule covers part of the data, some are wrong in systematic ways, and two rules copied from the same keyword list vote twice. Majority vote lets the noisy and duplicated rules win, and nobody knows how accurate each rule is.

## How it works

```mermaid
flowchart LR
    T["Transactions<br/>20,000 rows, 400 businesses"] --> R["18 heuristic rules<br/>keywords, MCC, amount, timing"]
    R --> M["Sparse label matrix<br/>int8, -1 = abstain"]
    M --> EM["Dawid-Skene EM<br/>confusion matrix per rule"]
    EM --> D{"Dependence check<br/>agreement vs independence"}
    D -- "pair flagged: collapse it" --> EM
    D -- "no pair above z = 3" --> P["Posteriors<br/>and per-rule accuracy"]
    P --> E["End classifier<br/>merchant n-grams, amount, recurrence"]
    E --> L["A category for every row,<br/>including rows no rule covers"]
```

1. `rules.py` holds a decorator-based registry. A rule maps a `Transaction` plus its merchant history to a category index or `ABSTAIN`. `apply_rules` builds an `int8` matrix of shape `(n, 18)`; `rule_stats` reports each rule's coverage, overlap and conflict.
2. `labelmodel.py` fits class-conditional confusion matrices `theta[rule, class, vote]` and a class prior by EM, starting from the majority vote. Votes are the only evidence in the confusion matrices; abstentions are left out of them.
3. `dependence.py` compares, for every pair of rules, how often they agree against how often two conditionally independent rules would. Pairs above z = 3 are collapsed into one rule, one pair per round, and the model is refit.
4. `endmodel.py` trains logistic regression on hashed character n-grams of the merchant string plus amount bins and a recurrence flag, with each row repeated per class and weighted by its posterior.
5. `evaluate.py` scores everything against the hidden category and draws a 300-row audit sample with a Wilson interval.

The label model never sees a category. It estimates a rule's accuracy as the mean posterior probability of the class the rule voted for, over the rows where the rule votes.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

transaction-labeler simulate --out data/transactions.csv   # 20,000 synthetic rows
transaction-labeler apply    --data data/transactions.csv  # rule summary
transaction-labeler fit      --data data/transactions.csv --out data/posteriors.csv
transaction-labeler evaluate --data data/transactions.csv  # needs the hidden category
transaction-labeler explain  --data data/transactions.csv --txn-id 877

pytest -q
```

Every command also runs without `--data`: it simulates in memory from `--seed` (default 7), `--transactions` (20,000) and `--businesses` (400). The same seed always gives the same data.

## Example output

`transaction-labeler apply` (seed 7). Coverage is the share of rows where the rule votes; overlap is the share where it votes and another rule does too; conflict is the share where another rule votes a different class. `est.acc` comes from the label model without labels, `true.acc` from the hidden category.

```text
20000 transactions, 18 rules, label matrix (20000, 18) int8
rows no rule covers: 9.8%

rule                   coverage  overlap conflict  est.acc true.acc
-------------------------------------------------------------------
kw_vendors_core           13.7%    13.6%     5.8%    89.5%    88.3%
kw_vendors_legacy         13.0%    12.9%     5.1%    93.3%    92.5%
kw_vendors_b               8.8%     7.3%     3.3%    90.9%    92.0%
kw_vendors_c               8.6%     7.0%     3.9%    81.3%    81.3%
kw_vendors_d               3.3%     2.8%     1.5%    99.3%   100.0%
kw_vendors_e               3.9%     3.0%     1.6%    90.7%    92.7%
kw_name_words              4.8%     4.0%     2.0%    67.6%    68.7%
prefix_processor          17.1%    14.4%     8.6%    53.9%    53.0%
mcc_primary               12.8%    11.3%     4.7%    95.0%    95.8%
mcc_secondary              8.4%     7.2%     3.5%    93.6%    94.4%
mcc_tertiary               3.8%     3.2%     1.6%    95.7%    97.8%
mcc_quaternary             6.2%     4.8%     3.2%    67.4%    67.5%
mcc_quinary                6.7%     5.2%     3.4%    71.4%    71.2%
amount_tiny_meals          7.7%     7.0%     3.5%    59.4%    58.0%
amount_bands              24.8%    23.0%     9.9%    82.9%    82.2%
recurring_cadence         18.8%    16.5%    10.7%    66.7%    66.1%
weekend_meals             29.6%    25.0%    15.4%    51.9%    51.7%
payroll_day               17.2%    16.5%     7.9%    70.0%    69.6%
```

`transaction-labeler evaluate`. The 2-point margin over majority vote is claimed for the dependence-fixed model (+10.4 points here); before the fix the label model is only +1.9 points ahead, because the duplicated rules still double count. The end model's covered-row figures are in-sample: it trains on those rows' soft labels. The 81.5% on rows no rule covers is the held-out figure.

```text
strategy                                         rows  accuracy  macro-F1
-------------------------------------------------------------------------
majority vote (covered rows)                    18044     77.8%     0.765
label model (covered rows)                      18044     79.7%     0.786
label model, dependence fixed (covered rows)    18044     88.2%     0.881
end model (covered rows)                        18044     94.0%     0.941
end model (rows no rule covers)                  1956     81.5%     0.595
final labels (every row)                        20000     87.5%     0.881

audit of 300 random covered rows: 265/300 correct, estimate 88.3%, Wilson 95% interval [84.2%, 91.5%] (true accuracy 88.2%)
```

`transaction-labeler fit` reports the dependence check:

```text
EM iterations: 58 (first fit), 68 (after fix)
...
dependent rule pairs collapsed (z = excess agreement over independence):
  kw_vendors_core + kw_vendors_legacy: z=8.5, overlap=2518
```

`transaction-labeler explain --txn-id 877`: two rules that share a list (`AMAZON` is an office-supplies keyword in both) vote office supplies twice, so the votes are office supplies x2, meals x2, software x1 and utilities x1. Majority vote has a tie and breaks it to meals, which is wrong; the MCC rule is right, and the model knows the two keyword rules are one voice.

```text
txn 877  2025-01-19  business 256
merchant 'AMAZON WEB SERVICES'  MCC 7372  amount 4.68
hidden category: software

rule votes:
  kw_vendors_core        -> office_supplies
  kw_vendors_legacy      -> office_supplies
  mcc_primary            -> software
  amount_tiny_meals      -> meals
  recurring_cadence      -> utilities
  weekend_meals          -> meals
  (12 rules abstain)
  collapsed into one rule for the posterior: kw_vendors_core + kw_vendors_legacy

posterior:
  software         1.000
  office_supplies  0.000
  ...
```

## Design decisions

**Disjoint rule tables, each with several classes.** The keyword rules are vendor tables that map different vendors to different categories, and the MCC rules are code tables with the same shape. Tables on the same field hold disjoint keywords or codes, so two of them almost never fire on the same row (the planted duplicate and a handful of collisions are the exceptions, and a test checks that). That keeps rules conditionally independent given the category, which the label model assumes. The cost is that each table covers only 3-14% of rows. The rules that always vote one class (`amount_tiny_meals`, `weekend_meals`, `payroll_day`) are kept because they are the realistic ones an accountant writes first, and they are the hard case for the model.

**Abstentions stay out of the confusion matrices, but coverage is modelled.** Confusion matrices are estimated from the rows where a rule votes. A rule that only ever says `meals` has the same confusion matrix for every class, so a model that ignores abstention completely cannot use its votes or estimate its accuracy. `LabelModel(coverage=False)` is that plain model; on the default data it reaches 67.5% on covered rows, below majority vote (a test asserts it loses to the default by more than 5 points). The default adds a per-rule, per-class probability that the rule votes at all, which makes `weekend_meals` informative because it fires on 65-72% of meals and 10-25% of everything else. This departs from the usual "abstains ignored" reading, which is why the switch exists.

**Dirichlet smoothing of 0.1 per cell.** With eight classes each matrix row gets `8 * alpha` pseudo-votes, so a larger value flattens the rows of rare classes. EM maximises the penalised log-likelihood, which it never decreases; `objective_history_` records it and a test checks monotonicity for the full, symmetric, coverage and plain variants.

**Dependence is tested without the two rules' own votes, and per series.** The class posterior of each overlap row is computed without either rule's vote, so expected agreement does not depend on the votes it is compared with. A recurring payment repeats the same merchant, MCC and amount, so the rows of one series count once in the variance (cluster-robust). A duplicated rule also inflates its twin's fitted accuracy and makes unrelated pairs look dependent, so the fix collapses one pair per round, the one with the largest echo score, and refits until nothing is above z = 3. On seed 3 one unrelated pair (z = 3.4) is also collapsed; the tests allow at most one such pair.

**The end model trains on soft labels, covered rows only.** Each covered row appears once per class with posterior at least 0.01, weighted by that posterior. Rows no rule covers carry no evidence, so they are predicted, not trained on. Merchant strings generated from tail vocabulary (no keyword matches) are labelled through other rules such as MCC, so the n-gram model learns them and carries them to uncovered rows.

**Planted properties are close to the design targets, not exact.** On seed 7 the share of rows no rule covers is 9.8% (target: about 12%), per-rule coverage runs from 3.3% to 29.6% (target: 2% to 35%), and `kw_vendors_d` is 100.0% accurate on its covered rows, above the 0.55-0.98 band the other rules fall in.

**Seeded `random.Random`, not numpy, for the data.** The generator uses only the standard library's Mersenne Twister, so the same seed gives the same rows on every platform and numpy version, and the committed numbers above reproduce.

## Testing

```bash
GITHUB_ACTIONS=true CI=true COLUMNS=80 pytest -q
```

71 tests, all offline, with `filterwarnings = ["error"]`. They check, among other things:

- the label matrix is `(n, 18)` `int8` with `-1` for abstain, a `SQ *BLUE BOTTLE` transaction triggers the meals rules, and per-rule coverage on a 10-row fixture equals hand counts;
- in the symmetric model with two classes and a uniform prior, a 0.9-accurate rule voting class 1 and a 0.6-accurate rule voting class 2 give posterior 6/7 (to 1e-12);
- the penalised log-likelihood never decreases, and shuffling rule columns permutes the confusion matrices and leaves posteriors equal to 1e-9;
- EM recovers known confusion matrices and per-rule accuracies on synthetic data;
- after the dependence fix every rule with at least 3% coverage has estimated accuracy within 0.05 of its true accuracy, and the dependence-fixed label model beats majority vote by at least 2 points on seeds 1-3 (12,000 rows each; about 9-10 points in practice), while the label model before the fix beats it by a smaller 1.2-1.9 points (the shipped-rule tests name the planted rules and use the seed-7 data, so changing the vocabulary means revisiting them);
- the planted duplicate is the strongest flagged pair, at most one other pair is flagged, and collapsing it raises accuracy on rows where the pair conflicts with the strongest overlapping rule;
- the end model reaches at least 0.6 on rows no rule covers, every row gets a category, and the 300-row audit interval covers the label model's true accuracy;
- the same seed gives identical posteriors and the `apply` summary is stable.

## Project layout

```text
src/transaction_labeler/
  schema.py       categories, Transaction, CSV helpers
  vocab.py        simulator vocabularies, MCC and amount distributions
  simulate.py     seeded generator with a hidden category
  rules.py        rule registry, 18 shipped rules, merchant history, label matrix
  labelmodel.py   Dawid-Skene EM (full, symmetric, coverage variants), majority vote
  dependence.py   pairwise dependence check, collapse, iterative refit
  endmodel.py     hashed n-gram logistic regression on soft labels
  evaluate.py     accuracy, macro-F1, Wilson interval, audit sample
  pipeline.py     end-to-end run and score table
  cli.py          simulate, apply, fit, evaluate, explain
tests/            pytest suite
.github/workflows/ci.yml
```

## License

MIT. See `LICENSE`.
