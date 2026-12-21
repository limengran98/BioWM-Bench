# Secondary analysis of frozen TRANSFER predictions

This is an exploratory reanalysis of F212–F234. The original splits, weights, support conditions, prediction space and budgets are fixed. Each new predictor replay must reproduce the archived energy distance at every budget within the reconstruction tolerances (relative 0.00002, absolute 0.0000002). Keep failures visible. Never substitute training or a new random fit for a failed replay.

## Comparisons

Use the same three predictors throughout. They are the evaluated method, the matched control, and the shifted control. Separate zero support from the normalized trapezoidal area over each experiment's original budget grid. The first measures transfer without responses from the test context. The second includes any information introduced by the support protocol.

Within a fold, compare targets in the same query context. O10 uses separate panels per donor. O09 uses separate panels per cell line within a plate, with only lines assayed for both conditions contributing to discrimination. O04 holds out one duration per fold and cannot assess within-context discrimination. Never count different wells as different interventions.

## Endpoints

* Energy distance uses the original empirical distributions and reduction. Lower is better.
* Effect error is a weighted mean squared error. For each condition, subtract the centroid of its supplied control cells from the prediction. For observed change, subtract the mean of control centroids in the same context from the treated centroid. This keeps random differences between the assigned control samples out of true between-condition contrasts. Weight each feature by the absolute observed change and normalize the weights to sum to one. Features are the frozen training-selected panel. Lower is better. Also compute the unweighted error and a sensitivity analysis using the condition's own control for both deltas.
* Within each context, subtract the average change across conditions separately in prediction and observation. Compute the cosine between the flattened centered matrices. A constant prediction has undefined cosine. Report the count of defined panels.
* The primary discrimination score is the fraction of unordered condition pairs where assigning the two predicted changes to their correct observed changes yields lower total squared error than swapping them. Equivalently the two pairwise differences have positive dot product. Ties, including constant predictions, receive half credit. Chance is 0.5. Also report the average fraction of incorrect observed changes ranked below the correct match by L1 distance, with midranks for ties. Keep prediction labels fixed and use the same candidates for every method.
* Calibration uses the exact expectation under randomized labels (0.5) and a within-sample repeatability check. Randomly partition each measured query population in two, compare the condition differences from the two halves, and average over 32 partitions. The two halves share the experimental context and measure sampling repeatability only.

Average queries equally for error metrics, contexts equally for identification, then held-out groups equally within each setting. Report paired group differences and sample SD when at least two groups are available. Report source-level counts separately. Repeated methods, overlapping O09 query sets and shared test groups do not represent independent evidence.

## Follow-up check of the zero-support assignment contrast

After examining descriptive scores, permute the measured condition labels independently within each eligible query context, keeping both predictors together. Each draw recomputes the paired model-minus-shifted matching advantage, with equal weights for contexts and then for eligible groups. Use 20,000 permutations, a one-sided upper tail with plus-one correction, and Holm adjustment over all 21 eligible zero-support settings. The null is exchangeability of condition labels within the panel. This comparison is conditional on the archived samples, not a test of transfer to another study.

## Readout sensitivity

For the four O07 new-target settings, intersect the held-out target names with the training-selected feature names separately in each fold. Evaluate zero-support identification on all 256 readouts, on the 253, 252 or 251 remaining features after removing the intersection from both matrices, and on the intersection alone. Keep the original target pairs. This is a descriptive follow-up to the label permutation. The adjusted p-values apply only to the all-feature analysis.

## Reading the evidence

`zero_support.tsv` shows the zero-support estimates and paired gains for one setting per row. `summary.tsv` also includes normalized AUC and final budgets. Each gain is oriented so a positive value favors the model. All rates are fractions. Multiplying a gain in assignment rate by 100 gives percentage points. Blank cells mark undefined estimates. The number of eligible folds is recorded separately for every endpoint and method. For centered cosine the averages use defined panels only, and integration requires a value at every budget. A single fold has no sample SD. The model, the original control sample and its shifted version are named `model`, `control` and `shifted` respectively.

The six sources comprise O03, O04, O07, O08, O09 and O10. Zero-support effect wins come from O09 and O10. Pair assignment is available for 96 held-out groups across five sources. Pair wins occur in O03, O07 and O09. Observed effect size refers to change on the frozen panel of measured features. No gene-level significance labels are inferred. The repeated splits of measured cells, setting counts, and sample SDs address different units of variation.

## Portable randomization

The review archive includes `assignment_products.npz`. Its 784 entries each have shape (2, n, n), with the model first and the shifted control second. An entry key gives the result ID, fold and within-fold panel index. For each method the matrix equals the predicted effect matrix times the transpose of the observed effect matrix after centering each feature across the n conditions. Row and column offsets cancel in every two-condition assignment margin. For labels permuted by π, compare the sum of entries (i, π(i)) and (j, π(j)) with the sum at (i, π(j)) and (j, π(i)). This retains all the information needed to repeat the test without releasing the input expression profiles or identifiers.

NumPy's default generator is seeded separately for each panel by the integer tuple (20261215, numeric result ID, fold, panel index). Two-condition panels use a random sign. Larger panels use uniform row-wise permutations in batches of 128. A margin with absolute value at most 1e-10 earns half credit. The unpermuted comparison is checked against the saved panel summaries and excluded from the 20,000 draws.
