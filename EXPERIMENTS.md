# Follow-up experiment plan

Written 2026-12-18, **after** the SST-2 study (Qwen2.5-0.5B/1.5B, 3 demonstration sets) and **before** any score from
the experiments below existed. The SST-2 study found that reverse pairs disagree slightly less than random pairs
(-0.41 pp at 1.5B). The follow-up asks when and why that happens. Everything listed here is reported, whatever it shows.

## Idea: reversing is antithetic sampling

Averaging a permutation with its reverse is a known variance-reduction device (antithetic sampling). For one review let
z(o) be the log odds under order o, with variance S over the 24 orders. Split z into an *even* part
(z(o) + z(rev o)) / 2 and an *odd* part (z(o) - z(rev o)) / 2. They are orthogonal, so S = E + O. Then

- the mean of a reverse pair has variance exactly E = S - O;
- the mean of two distinct random orders has variance exactly S * 11/23;
- so reversing beats random pairing, in log-odds variance, **exactly when the odd share O/S exceeds 12/23 = 52.2%**.

This is algebra, not a finding. What is empirical: how large the odd share is, and whether lower log-odds variance
turns into fewer changed predictions, which are thresholded and measured on probabilities.

## Runs

All use 300 evaluation items, all 24 orders, float32, and the sampling rules of the SST-2 study.

| ID | Question | Datasets | Models | Demo sets | Shots |
|---|---|---|---|---:|---:|
| E1 `deep` | Does it generalise over demonstrations and tasks? | SST-2, CoLA, SUBJ, irony | Qwen2.5-1.5B, 0.5B | 10 | 4 |
| E2 `wide` | Does it depend on scale or model family? | same four | Qwen2.5-3B, 7B, SmolLM2-1.7B | 3 | 4 |
| E3 `core --shots 8/16` | Does it depend on the number of examples? | same four | Qwen2.5-1.5B | 3 | 8, 16 |
| E4 `core`, `sst2w` configs | Does it depend on the prompt wording? | SST-2, two other wordings | Qwen2.5-1.5B | 3 | 4 |

The first three demonstration sets of E1 are the sets of the SST-2 study, and the 8- and 16-shot sets contain the
4-shot sets. With more than 4 shots each letter stands for a block of 2 or 4 same-class examples; the 24 block orders
are closed under exact reversal of the whole sequence, but they are only a structured subset of all orders.

## Analyses (no extra GPU time)

- A1 Mechanism: odd share, share explained by the label pattern alone, share explained by additive position effects.
- A2 Is it *reversal*? Compare with the 15 other ways to pair an order with a fixed rearrangement of itself.
- A3 Budget: reverse pairs against random orders at 2, 4, 6, 8 and 12 prompts per review.
- A4 Averaging log odds instead of probabilities, and combining reversal with contextual calibration.
- A5 Which reviews flip: margin |mean z| against spread. Predict disagreement from these two numbers.
- A6 Intervals that resample demonstration sets as well as reviews.

## Hypotheses

- H1 The odd share exceeds 12/23 in most model x dataset cells.
- H2 Across cells, a larger odd share goes with a larger relative cut in disagreement (reverse vs random pair).
- H3 Reversal is the best of the 16 fixed pairings on average, because it is the one that mirrors every position.
- H4 The absolute benefit (pp) is larger where single orders disagree more.
- H5 The odd share falls with more shots.

The primary estimate for each cell stays reverse minus random pair, for disagreement and accuracy. The other analyses are
secondary. There are many cells, so single intervals excluding zero are weak evidence; the pooled estimate and the count
of cells with each sign matter more.

## Deviations

Recorded here if anything above changes.

The plan above is unchanged. With only the line above in this section, this file has SHA-256
`7064d50b84ed1f4c616bdcd8b3e35075480b44cf10ab68604e5ffe426c22440a`, which the run log records before the first
follow-up score.

1. **Prefix caching.** The first uncached runs took about 63 prompts/s, so during the follow-up the scorer began to
   compute the shared examples of a prompt once per order and reuse them for all 300 items. On stored SST-2 shards the
   cached and uncached probabilities differ by at most 1.6e-5 (1.5B) and 1.2e-5 (0.5B), and no prediction changes.
2. **Memory bug.** The first `wide` runs stopped after the 3B model because the scorer did not release it before loading
   the 7B model. The fix only frees memory; the finished 3B scores were kept and the runs resumed.
3. **Added after seeing partial results** (4-shot runs of the 0.5B and 1.5B models): the per-demonstration-set check of
   the 12/23 rule (`X1` in `tests.csv`), the pooled estimate over cells with accuracy of at least 60%, and the
   accuracy side of the calibration x reversal comparison. After the 8- and 16-shot runs: the check that reversal moves
   accuracy towards that of the 24-order average (`X2`). Also added late: whether reversal still beats random pairing
   after calibration (`X3`), and the comparison of pairings that do and do not move both end examples (`X4`). These are
   exploratory.
