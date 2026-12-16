# Model card · RiskLens

## Scope

Research on historical Home Credit applications with a binary repayment difficulty label. The target is the dataset's definition of difficulty. It does not measure lifetime loss, fraud or creditworthiness. Do not use these scores to grant or deny credit.

## Data contract

The source is a [public Kaggle edition](https://www.kaggle.com/datasets/rakeshnereduapalli/home-credit-default-risk) of the [Home Credit benchmark](https://www.kaggle.com/competitions/home-credit-default-risk). The checksum and row counts are in [source.json](reports/source.json). Obtain data under the applicable terms. No source records or fitted weights are distributed.

Only labeled applications enter the cohort. Five history tables are grouped independently before joining on SK_ID_CURR. Missing histories remain null. The numeric application block replaces the 365243 employment sentinel with null and adds credit to income, annuity to income, credit to annuity and mean external score. Non-numeric application fields are excluded. Age decade and reported gender are retained separately for auditing. The record identifier determines sampling and never enters fitting.

History prefixes map to the following sources.

|Prefix|Source|Additional summary|
|---|---|---|
|h1|Credit bureau|Debt relative to reported credit|
|h2|Previous applications|Fraction refused|
|h3|Installments|Late share and mean payment ratio|
|h4|Point-of-sale cash balances|Delinquency and remaining installments|
|h5|Credit cards|Balance, drawings, limits and delinquency|

Summed balances across months represent repeated snapshots. They should never be interpreted as a current outstanding balance. The data lacks reliable absolute timestamps for a prospective evaluation. Verify historical availability of every field, particularly payment records, before attempting any operational study.

## Protocol

DuckDB's hash modulo three selects a cohort before stratified splitting with seed 42. The 60% fit portion supplies all imputations and three-fold tuning. A 20% validation set supports model comparisons, logistic recalibration of raw margins and threshold selection. The remaining 20% is held out. The target pipeline is tuned LightGBM throughout. The equal probability blend is an exploratory comparator. A 300-resample percentile interval measures test sampling variability conditional on the fitted pipeline. It excludes variation from retraining.

Average precision summarizes precision and recall. Brier loss is mean squared probability error. The synthetic cost is five times missed events plus false flags. The frozen threshold minimizes this cost over validation thresholds from 2% through 50.5% in half-point steps. The dashboard uses a separate 0%–100% grid with half-point steps and adjustable costs for sensitivity analysis. Precision is undefined when nobody is flagged. The costs are hypothetical.

## Post-fit diagnostics

The seven simulations use the existing test cohort after the original analysis. They are exploratory and do not establish performance on new borrowers. No model or cutoff was selected from the simulations. Each outage replaces every affected feature with a missing value, including the derived ratios or summaries associated with that feed. The model uses its learned missing-value paths. This differs from the median profile used by the API.

Each ROC AUC difference compares masked and baseline predictions on the same applicants. The 95% percentile intervals use 300 paired resamples with seed 42. They do not adjust for multiple comparisons or uncertainty from training. The dashboard uses Wilson intervals for subgroup error rates. For example, among applicants in their sixties the miss rate is 85.8% (95% interval 78.9%–90.7%) based on 134 events.

The benchmark was trained using LightGBM 4.7.0. The Windows environment pins 4.6.0 following native access violations with 4.7.0. Replaying the existing model on 4.6.0 reproduced the reported holdout and outage scores. A fresh training run can differ across platforms or library versions.

## Risks and review

* External scores dominate many credit models. Their provenance and embedded biases require independent review. Proxy information can remain even after removing age and gender.
* False positive rates condition on actual negatives. False negative rates condition on actual positives. Groups below 100 records or with one class are omitted. Check sample sizes and uncertainty before interpreting differences.
* The score population stability index compares two random splits with half-count smoothing. It gives a baseline for later comparisons. Stability over time remains untested.
* Simulation replaces unspecified fields with training medians. Overrides do not recompute dependent ratios. Combinations can be unrealistic. SHAP contributions explain the raw margin before calibration and have no causal interpretation.
* Keep services local. Load only trusted joblib artifacts. No authentication, external validation or prospective monitoring is provided.

