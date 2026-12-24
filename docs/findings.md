# Results and interpretation

## Data accounting

UCI source: 1,067,371 rows; mutually exclusive exclusions in order: 243,007 missing customer ID, 83,063 non-UK, 16,051 invalid or nonpurchase, 81,717 outside matched windows. Retained 643,533 rows. These exclusions constrain the target population and could introduce selection bias. The 2010 cohort contains 2,548 active customers (1,911 development, 637 holdout); 2011 contains 2,460, including 1,094 IDs absent from the 2010 baseline. Source workbook and derived feature rows are kept local.

## Statistical model comparison

The reference is K-means with k=2, chosen by development silhouette 0.378. On held-out customers its silhouette is 0.386, Davies–Bouldin 1.009, Calinski–Harabasz 505.2. Its smaller segment covers 40.8% of the sample. All 15 main configurations converged. At k=2, diagonal and full GMMs yield respective silhouettes of 0.356 and 0.283 and ARIs vs K-means of 0.674 and 0.411. The full-GMM BIC prefers k=5 within the tested grid, diagonal BIC k=6 (the grid boundary); neither BIC selection is evidence of natural customer types. Some mixture components may model skew, correlated features or point concentrations rather than distinct groups.

## Stability and sensitivity

Reference initialization median ARI = 1.000; subsample median = 0.981 (10th–90th percentiles 0.963–0.994). This demonstrates repeatability conditional on the sample, distance representation and model class. Raw-feature standardization gives silhouette 0.726 but minimum share 0.00314 (2/637) and ARI 0.003. Winsorization and robust scaling preserve most assignments (ARI 0.981 and 0.969), while dropping breadth drives ARI down to 0.657. Replacing spend with basket size gives 0.843. PCA preserves this particular binary K-means partition in this sample, but changes geometry and cannot establish that the clusters are real.

## Simulation

Twenty covariance-matched single-Gaussian replicates have selected held-out silhouette median 0.328, range 0.311–0.358. Median simulated subsample stability ARI is 0.966 even though the data have no latent groups. The deliberately separated positive control produces silhouette median 0.836 and perfect truth ARI in all 20 replicates. Retail's held-out silhouette 0.386 is above these Gaussian draws; this is weak descriptive evidence relative to this particular null, not proof of latent groups, a formal test or a comparison to every continuous data-generating process. The null fails to preserve zero/one-frequency masses, heavy tails and nonlinear dependence. Strongly separated control is intentionally easy, not a calibrated realistic alternative.

## Temporal and downstream evidence

Independent 2011 refitting produces an ARI of 0.984 versus frozen 2010 predictions on the same 2011 customers; 1,366 IDs appear in both baseline windows, but their frozen-model cross-year membership ARI is only 0.131. A repeatable partition rule need not create stable customer identities. This may reflect real behavioral change or sampling frequency, rather than model failure alone.

2010 holdout: observed repeat rates 59.2% and 90.0% and median gross future spend £149.35 and £989.00 in the two reference groups. These are descriptively meaningful differences, but they are unsurprising given the segmentation features.

| Cohort | Constant Brier | Segments | Continuous | Combined |
|---|---:|---:|---:|---:|
| 2010 holdout, n=637 | .2036 | .1805 | .1763 | .1763 |
| 2011 all, n=2460 | .2216 | .1937 | .1855 | .1854 |
| 2011 non-overlap, n=1094 | .2622 | .2281 | .2184 | .2183 |

On the 2011 non-overlap group, AUC is 0.641 for segments vs 0.706 for continuous features. Brier difference (segments minus continuous) = +0.00971, conditional paired percentile interval [0.00375, 0.01548]. Combined minus continuous = −0.000124, interval [−0.000258, 0.000013]. The latter is small and compatible with no improvement. In 2010 holdout, segment-only vs continuous difference +0.00416 has interval [−0.00328, 0.01140]. We do not claim population-level significance across multiple cohorts or a causal difference. All model tuning and outcome-model fitting are restricted to the 2010 development sample.

## Decision

Retain the two-group reference as an interpretable descriptive operational summary if simplicity is valuable. Do not market it as discovery of true latent customer types. For repeat-purchase prediction, favor continuous features. Future work: alternative realistic continuous/null models (e.g. count/covariate copula), more retailers and time periods, independently preregistered experiments, explicit treatment of returns and ambiguous duplicate lines, richer prediction baselines and business-utility evaluation.

## Verification scope

Independent script reconstructs the silhouette from explicit pairwise distances, recomputes Brier via squared errors and AUC via direct pair comparisons, reconciles counts and medians, and separately scans the original workbook for 24 sampled customer-window aggregations. Tests include window boundaries, leakage-safe clipping, label invariance, degenerate metrics and the end-to-end synthetic runner. This does not independently reimplement the clustering algorithms; software/library implementations are relied upon. CI runs synthetic tests rather than downloading and rerunning the full dataset on every push.
