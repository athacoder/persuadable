# Persuadable

A shop tests an offer on some customers, then picks who should get it next time. Usually it scores a
few targeting rules on the trial and takes the one with the best number. This project measures how
often that picks the wrong rule, and how much too good the winning number is.

## A real trial that cannot answer the question

In a 2008 email trial with 64,000 customers, both emails clearly worked: the men's email added 7.7
visits per 100 customers and $0.77 of spending each. Who should get an email is another matter.
When 30% of customers are emailed:

| Lead over "email the likely buyers", in error bars | Visits | Purchases | Spending |
|---|---|---|---|
| S-learner | -1.3 | +0.1 | -1.4 |
| T-learner | +0.2 | +0.7 | -0.3 |
| X-learner | -0.9 | +0.3 | 0.0 |
| DR-learner | -0.4 | +1.7 | +0.1 |

Nothing passes 1.96, so no uplift model is shown to beat the simple rule. To see a lead worth a tenth
of a random mailing, a trial needs about 400,000 scored customers for visits and 7 to 10 million for spending.

## How often the best number is wrong

**On real people.** Criteo published 14 million people from its ad tests. I drew 240 trials from it, chose a
rule with each, and measured the truth on 3 million people who were in none of them. "Lead" is extra
visits compared with always showing ads to likely buyers.

**10% of people can see the ads**

| People in the trial | True lead of the four models | Best number picks a worse rule | What that costs or brings | Its number is off by | Careful picks a worse rule | Careful switches to a model |
|---|---|---|---|---|---|---|
| 20,000 | -22% to -15% | 51% | -9% | +36% | 0% | 0% |
| 100,000 | -1% to +12% | 16% | +6% | +12% | 0% | 3% |
| 500,000 | +11% to +19% | 0% | +17% | +1% | 0% | 17% |

**30% of people can see the ads**

| People in the trial | True lead of the four models | Best number picks a worse rule | What that costs or brings | Its number is off by | Careful picks a worse rule | Careful switches to a model |
|---|---|---|---|---|---|---|
| 20,000 | -26% to -22% | 42% | -9% | +25% | 0% | 0% |
| 100,000 | -12% to -1% | 35% | -2% | +7% | 0% | 0% |
| 500,000 | -3% to +1% | 38% | -1% | +2% | 0% | 0% |

- **Trial size decides.** With a 10% budget, all four models truly lose after 20,000 people and truly win after 500,000.
- **Careful has a price.** It switches only when a model's lead is clearly more than luck. It never picked a worse
  rule, but at 500,000 people it missed the better model in 83% of trials.
- **With a 30% budget no model is shown to beat likely buyers,** at any size tried.
- **The truth has an error too.** All trials share the same 3 million people. At 500,000 people that is about 6 points
  either way for the 10% budget, 4 for the 30%.

**On simulated offers.** 1,560 trials on real customer records, in a shop where likely buyers are the right people:

| Customers | Best number picks a worse rule | Its number is off by | Careful picks a worse rule | Best rule's sales that careful keeps, when a model is better |
|---|---|---|---|---|
| 5,000 | 46% | +14% | 0.0% | 70% |
| 20,000 | 47% | +8% | 0.0% | 98% |
| 80,000 | 34% | +2% | 0.8% | 100% |

When everyone reacts alike and no model can win, the usual scoring still called one better than random in 10% to 13% of trials. Scoring in
order brings that to 5% to 6%, as it should be.

## Try it

```
python -m venv .venv
.venv/Scripts/pip install -e .[dev]
.venv/Scripts/persuadable report data/hillstrom.csv     # about a minute
.venv/Scripts/persuadable study data/hillstrom.csv      # hours; continues if stopped
.venv/Scripts/persuadable criteo data/criteo-research-uplift-v2.1.csv.gz   # hours; continues if stopped
.venv/Scripts/persuadable site
npm --prefix web install && npm --prefix web run build
python -m http.server 8811 --directory web/dist
```

[DATA.md](DATA.md) says where to get the file. On Linux and macOS the scripts are in `.venv/bin`.

## How it works

- **Is the trial sound?** (`validity.py`) Group sizes against the plan, and whether a model can guess
  who got what from their history. It must not be able to.
- **Did it work?** (`effects.py`) Differences with intervals, corrected for asking six questions.
- **Who should get it?** (`rules.py`) Likely buyers against S-, T-, X- and DR-learners, all with the
  same boosted trees. Rules are compared on the same customers, never by two separate intervals.
- **Scored in order.** Each fifth of the customers is scored only by models trained on earlier fifths
  ([Wager 2024](https://arxiv.org/abs/2405.05534)). The usual cross-fitting raised false alarms in 9%
  to 14% of 160 trials where no model could win; in order, 3% to 6% of 240.
- **How often is the choice wrong?** (`study.py`) Many simulated trials, two ways of choosing, and the truth.

## Limits

- Offers in the simulation are ours: who buys and who is persuaded follow simple formulas. It uses one budget, 30%.
- One kind of model. Settings were fixed before seeing results, not tuned, and better models may need fewer people.
- Criteo's groups were not a fair lottery, so its numbers are weighted (see [DATA.md](DATA.md)). It also changed the effect size on
  purpose, so the numbers describe this file, not advertising.
- The email trial is from 2008 and followed customers for two weeks.

## Closest work

[Anastasia Kalugina's project](https://github.com/nastkalugi3/criteo-uplift-targeting) found first that uplift models win at 10% and tie at 30% on
the full Criteo data. This one asks how large a trial must be before the choice is safe. [Simester, Timoshenko and Zoumpoulis](https://pubsonline.informs.org/doi/10.1287/mnsc.2022.02947) give a
formula for the trial size needed to certify a targeting rule. [Bokelmann and Lessmann](https://arxiv.org/abs/2210.02152)
show uplift scores are noisy and that adjusting outcomes helps, which is used here. [Bastani et al.](https://arxiv.org/abs/2602.08892)
study why a chosen policy's value is overstated. Watching a test daily is covered by Stoplight, a separate project.

## Tests

`pytest -n auto`. They plant effects and check they are found, rig a trial and check it is caught, and
check the error bars where nothing should be found.
