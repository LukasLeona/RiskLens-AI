# Model card · RiskLens

## Scope

Research on historical Home Credit applications with a binary repayment difficulty label. The target is the dataset's definition of difficulty. It does not measure lifetime loss, fraud or creditworthiness. Do not use these scores to grant or deny credit.

## Version 3 · More detailed borrowing history

### Data and timing

The v3 study uses the v2 row order and the same 215,197 training, 20,431 validation, 20,431 original test and 51,452 second test applicants. It checks the v2 metrics on both cohorts before publishing comparisons. Both test sets had already been reported in the previous study. These are repeat benchmark comparisons. A later time period or separate lender would be needed to assess generalization beyond these records.

The matrix contains all 323 v2 inputs and 187 additions.

| New block | Inputs | Construction |
|---|---:|---|
| Bureau loans and monthly statements | 60 | Require negative opening and update days and exclude realized closures on or after day zero. Future contractual maturities are allowed. Use negative statement months only. Closed and unknown months do not enter severity denominators. |
| Credit card and point-of-sale balances | 44 | Measure utilization, repayment and status changes across months −6 to −1 and −12 to −7. No snapshots from the application month. |
| Previous applications | 45 | Use prior decisions, including term and payment ratios, refusal attributes and the maximum number of applications within 30 days. Scheduled excess payments over principal are a contract proxy. |
| Changes from prior activity | 22 | Compare amounts, debt, employment and payment timing. A nonpositive denominator or missing input gives a missing ratio. |
| Comparable offers | 16 | Frequency and median features use only the fit rows. Require at least 30 similar offers for a median. Other features compare the current request with recent approvals and refusals. |

The previous history blocks retain their timing limitations. For example, a bureau opening in the original summary can be dated day zero, and some new differences reuse those summaries. Relative dates cannot establish when a lender received a record. The setup does not guarantee point-in-time correctness. Reported gender, age and row IDs remain outside model inputs, although proxy information can persist.

### How a model is selected

Two full-width LightGBM fits use 31 and 17 leaves respectively. Each stops after 85 rounds without validation ROC AUC improvement, subject to caps of 830 and 900 trees. Candidate blends give the original v2 ensemble either zero or 20% weight. The remaining weight goes to the two new models in quarter steps. Validation ROC AUC ranks these ten options. The selected blend's raw margin receives logistic calibration on validation rows. The validation cutoff minimizes five units per missed event plus one per false flag. All weights, calibration and cutoffs are fixed before the two holdouts are scored.

The API prefers a locally promoted v3 artifact when v3 ROC AUC exceeds v2 on both cohorts. This benchmark rule uses point estimates. It does not establish readiness for real lending. Contributions are weighted in raw margin units and exclude the final logistic calibration. The report includes the 30 largest mean absolute contributions across 512 seeded second-holdout rows. The measured values depend on the fitted model and correlated inputs can share credit.

### Reading the comparison

The [v3 report](reports/v3.json) uses 1,000 paired bootstrap samples within each cohort. The score changes condition on the fitted models. Each capacity comparison ranks applicants by score, reviews the same integer number in each version and breaks ties by the saved row order. This measures recall and precision at an identical workload. The separate validation cutoffs can produce different workloads. Different error rates across age or gender groups still require investigation.


## Version 2 comparison

The v2 study keeps the original 20,431-row validation set and 20,431-row test set. Sort labeled applicants by ID before reconstructing the original split. Hash residues 1 and 2 modulo 12 form a second holdout of 51,452 people outside the original modeling sample. The remaining 153,904 previously unused applicants join the original 61,293 training examples. Both holdouts come from the same historical source. The second holdout has no role in feature selection, fitting, calibration, early stopping or threshold choice. The original test results were already known before this study.

### Feature changes

* The original 221 numeric predictors stay in the same order. The new blocks contain 54 application and 48 history features. IDs, labels, reported gender and age remain excluded. Education, family status, pension income and other proxies can still encode group differences.
* Fixed indicators represent categories such as education, occupation and contract type. Income and annuity ratios use null values for zero denominators. External score products require every participating input. The weighted mean uses weights 1, 2 and 3, normalized across available scores.
* Previous applications use decisions strictly before day zero. The most recent decision uses the largest prior loan ID to break same-day ties. Payment windows require both a past due date and a past entry date. Differences compare the most recent 365 days with older history. Split payments count as separate entries.
* These timing safeguards apply to the new summaries. Legacy history aggregates still need a field-level availability audit before any prospective use.

### Training and evaluation

A control uses the original 221 features and the previously tuned settings on the expanded training cohort. The expanded model adds the two new feature blocks with the same settings. Two other models use row and column subsampling, regularization and early stopping after 60 iterations without validation ROC AUC improvement. The maximum tree counts are 550 and 620. The three full-schema models and four equal-weight combinations of their raw margins compete on validation ROC AUC. The control isolates training size and is excluded from selection.

A logistic model calibrates the winning margin on validation rows. A separate sweep on the same validation rows minimizes five units per missed event and one per false flag. Validation scores are selection statistics. A consistent change in test ROC AUC is the promotion criterion. The API prefers v2 when its artifact exists after a positive point estimate on both holdouts. It falls back to v1 on a fresh install with only the baseline bundle.

Each interval uses 1,000 applicant-level bootstrap replicates with seed 42. Within a replicate, the two models score identical rows and tied predictions get half credit. Subtracting the two AUCs before taking the 2.5th and 97.5th percentiles gives the paired interval for the change. The procedure conditions on the fitted pipelines and does not capture retraining uncertainty or future distribution shift.

The [comparison report](reports/upgrade.json) contains both versions' aggregate metrics, threshold outcomes and v2 subgroup errors. The original outage scenarios, attribution plots and Wilson intervals below describe v1. They have not been re-estimated for v2.


### Interpreting the comparison

The demonstration cutoff changed from 17.5% to 15.5%. On the independent sample, the updated pipeline missed 2,178 of 4,108 events and produced 5,455 false flags. Its false negative rate was 80.8% for the 60–69 age band and 38.4% for the 20–29 band. Improvements in overall ranking do not resolve those differences. No operational use is recommended.

## Version 1 data contract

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

