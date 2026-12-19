# Data dictionary

Units: accuracy, disagreement, any_flip, predicted_positive are proportions in [0, 1].
Differences in paired_effects.csv and position.csv are percentage points (pp).
Every table has a `scope` column (SYNTHETIC fixture, DEVELOPMENTAL pilot, core, full).
Decision rule: positive iff p > 0.5.

## per_order.csv (one row per model x demo set x order)
accuracy / calibrated_accuracy: fraction of reviews correct with raw / calibrated probabilities.
predicted_positive: fraction predicted positive. brier: mean (p - y)^2.
calibration_bias_log_odds: log odds of the content-free "N/A" query (b); calibration_p_positive = sigmoid(b).
pattern: label pattern (N/P) of the four demonstrations; first_class / last_class: 0 negative, 1 positive.

## per_set.csv (one row per model x demo set x method)
candidates: number of candidate outputs (24, 276, 12, 264, 10626, 1). cost: prompt evaluations per review.
accuracy: mean candidate accuracy; accuracy_sd / min / max / range: population SD and extremes over
candidates (best and worst are descriptive oracle extremes). disagreement: mean over reviews of 2q(1-q),
q = fraction of candidates predicting positive. any_flip: fraction of reviews with 0 < q < 1 (descriptive;
candidate counts differ). prob_sd: mean over reviews of the SD of candidate probabilities.
brier: mean over reviews and candidates of (p - y)^2.

## summary.csv (one row per model x method)
Set-level values from per_set.csv averaged equally over demonstration sets.
accuracy_sd_within_sets: mean of the within-set SDs. accuracy_sd_across_sets: SD of set means.

## paired_effects.csv
estimate: mean over reviews of (first - second) per-review value, averaged over sets, in pp.
lower / upper: 2.5th / 97.5th percentiles from `replicates` stratified bootstrap resamples of reviews
(within true class, seed `resampling_seed`, indices shared across methods and sets). Conditional on the
sampled demonstration sets. favors_first_when: sign of the estimate that favors the first method.

## position.csv
effect_pp: mean P with a positive demo at `position` minus mean P with a negative demo there (12 orders
each), averaged over reviews of `true_class`. Position 4 (is_last) is the recency association.
demo_seed = "mean" rows average the sets equally.

## endpoints.csv
Reverse pairs split by whether the first and last demonstrations share a label (4 pairs) or not (8).
within_pair_gap: mean |P_order - P_reverse|. member_single_accuracy: mean single-order accuracy of members.

## failures.csv / example_probs.csv
Predefined selection on the first demo set: 3 largest single-order probability ranges among reviews whose
prediction flips, 2 most confident full-ensemble errors, 2 largest (random pair - reverse pair) expected
accuracy gaps, 1 stable correct control (all orders correct, smallest range). Deduplicated, ties broken by
query ID. qualifying_in_category gives how many reviews qualified. example_probs.csv lists all 24 order
probabilities for each selected review. Review text appears only in private/ (never in replay bundles).
