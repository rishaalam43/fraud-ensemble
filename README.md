# fraud-ensemble

Train a fraud detector that does not ignore the rare class, and score new
transactions with a short reason for every alert. A random forest written from
scratch, with class-imbalance handling, honest hold-out evaluation and
per-transaction reason codes.

Two command-line tools and a Python API. No dependencies beyond Python.

| Tool | What it does |
|---|---|
| `ensemblefraud` | Trains a random forest (bootstrap, Gini CART trees, random feature subsets) with `--balance none\|class-weight\|undersample`, reports precision, recall, F1, ROC AUC, PR AUC and the confusion matrix on a stratified test set, and saves `model.json` |
| `fraudscore` | Scores a CSV with a saved model, flags rows at or above the threshold and adds the top three reason codes per flagged row |

## Install

```
pip install git+https://github.com/rishaalam43/fraud-ensemble
```

## ensemblefraud

```
ensemblefraud --data examples/transactions.csv --label is_fraud --balance class-weight --model model.json
```

```
trained 100 trees on 2250 rows (57 fraud), balance=class-weight
threshold 0.5000 (default)

test set: 750 rows, 19 fraud
precision 0.647  recall 0.579  F1 0.611  ROC AUC 0.956  PR AUC 0.693

confusion matrix   pred 0  pred 1
  actual 0            725       6
  actual 1              8      11

feature importance (mean decrease in impurity)
  merchant_risk          0.358  ##############
  account_age_days       0.190  ########
  distance_from_home_km  0.150  ######
  hour                   0.116  #####
  txn_velocity_1h        0.072  ###
  amount                 0.065  ###
  card_present           0.049  ##

model saved to model.json
```

Every column except `--label` is used as a numeric feature. The data are split
75/25 into training and test sets, stratified by class and seeded
(`--test-size`, `--seed`); the forest is trained on the training part only and
all metrics above are on the untouched test part. PR AUC is average precision.
Defaults: 100 trees, `--max-depth 8`, `--min-samples-leaf 10`, and the square
root of the number of features tried at each split (`--max-features`).

**Effect of class imbalance handling.** The same data, split and seed, changing
only `--balance` (the threshold stays at 0.5):

| `--balance` | precision | recall | F1 | ROC AUC | PR AUC | fraud caught (of 19) | false alarms (of 731) |
|---|---|---|---|---|---|---|---|
| `none` | 1.000 | 0.316 | 0.480 | 0.961 | 0.677 | 6 | 0 |
| `class-weight` | 0.647 | 0.579 | 0.611 | 0.956 | 0.693 | 11 | 6 |
| `undersample` | 0.224 | 0.895 | 0.358 | 0.960 | 0.684 | 17 | 59 |

Without balancing, fraud is only 2.5% of the training rows, so few leaves ever
reach a fraud share of 0.5 and recall stays low. `class-weight` gives each class
half the total weight in the Gini impurity and the leaf scores; `undersample`
trains every tree on all fraud rows plus an equal number of legitimate rows.
The ranking quality (ROC AUC, PR AUC) hardly changes; what changes is where the
scores fall relative to the threshold, so balancing trades precision for recall.

**Choosing the threshold for a recall target.** `--target-recall R` picks the
highest threshold whose recall on the training rows' **out-of-bag** scores
(each row scored only by the trees that did not see it) is at least R. The
test set is not used to choose it. `--fail-on-recall-below R` exits with status 1
when test recall falls short.

```
ensemblefraud --data examples/transactions.csv --label is_fraud --balance class-weight \
              --target-recall 0.8 --model model.json --fail-on-recall-below 0.8
```

```
trained 100 trees on 2250 rows (57 fraud), balance=class-weight
threshold 0.2016 (highest threshold with out-of-bag training recall >= 0.8)

test set: 750 rows, 19 fraud
precision 0.239  recall 0.895  F1 0.378  ROC AUC 0.956  PR AUC 0.693

confusion matrix   pred 0  pred 1
  actual 0            677      54
  actual 1              2      17

feature importance (mean decrease in impurity)
  merchant_risk          0.358  ##############
  account_age_days       0.190  ########
  distance_from_home_km  0.150  ######
  hour                   0.116  #####
  txn_velocity_1h        0.072  ###
  amount                 0.065  ###
  card_present           0.049  ##

model saved to model.json
```

`model.json` holds the serialized trees, feature names, threshold and how it
was chosen, the training median of every feature, the settings, the test
metrics and the feature importance. `--json` prints all of it except the trees.

## fraudscore

```
fraudscore --model model.json --data examples/new_transactions.csv --out scored.csv
```

```
rows scored:  300
rows flagged: 31
flag rate:    10.3% (threshold 0.2016)

leading reason among flagged rows:
  merchant_risk            10
  account_age_days         9
  distance_from_home_km    5
  txn_velocity_1h          3
  hour                     2
  card_present             2

highest-risk rows (up to 10):
  T00291     0.873  account_age_days, txn_velocity_1h, card_present
  T00153     0.624  merchant_risk, account_age_days, card_present
  T00075     0.606  merchant_risk, distance_from_home_km, card_present
  T00241     0.511  card_present, merchant_risk, hour
  T00254     0.493  card_present, distance_from_home_km, hour
  T00165     0.487  merchant_risk, hour, amount
  T00050     0.483  distance_from_home_km, merchant_risk, txn_velocity_1h
  T00276     0.442  account_age_days, merchant_risk, distance_from_home_km
  T00300     0.384  account_age_days, card_present, txn_velocity_1h
  T00029     0.370  merchant_risk, distance_from_home_km, card_present

scored file written to scored.csv
```

The output CSV keeps every input column and adds `risk_score`, `flag` and
`reason_1` to `reason_3`:

```
txn_id,amount,hour,merchant_risk,txn_velocity_1h,distance_from_home_km,card_present,account_age_days,risk_score,flag,reason_1,reason_2,reason_3
T00013,34.7,9,0.433,0,0.4,1,37,0.3469,1,account_age_days (-0.321),merchant_risk (-0.119),
T00029,5.14,21,0.418,0,22.5,0,2827,0.3698,1,merchant_risk (-0.270),distance_from_home_km (-0.239),card_present (-0.073)
```

A reason code is found by replacing one feature at a time with its training
median and re-scoring; the number is how much the risk score drops. Only
features whose replacement lowers the score are listed, so a row can have
fewer than three. `--threshold` overrides the model's threshold, `--json`
prints the summary and the flagged rows, and `--fail-on-flagged` exits with
status 1 when any row is flagged. The example files are synthetic, generated by
`examples/make_examples.py` (3000 labelled rows with about 3% fraud, and 300
unlabelled rows).

```python
from fraudensemble import fit, read_labelled_csv, score_rows

features, X, y = read_labelled_csv("examples/transactions.csv", "is_fraud")
model = fit(features, X, y, label="is_fraud", balance="class-weight", target_recall=0.8)
print(model["metadata"]["test_metrics"]["recall"])
result = score_rows(model, [[950.0, 3, 0.62, 4, 310.0, 0, 12]])[0]
print(result["risk_score"], result["flag"], result["reasons"])
```

## Limits

- Pure Python: 100 trees on the 2250 example training rows take a few seconds,
  but the tool is not built for millions of rows or hundreds of features.
- Numeric features only. Categories must be encoded first; blank cells are
  rejected when training and replaced by the training median when scoring.
- The example test set holds only 19 fraud rows, so one row moves recall by
  about 0.05. Treat the numbers above as an illustration on synthetic data, not
  as evidence about real fraud.
- With `class-weight` or `undersample` the risk score is no longer a calibrated
  probability of fraud; it is useful for ranking and thresholding only.
- The out-of-bag threshold is an estimate from training data; recall on new
  data can land above or below the target, as the 0.895 test recall for a 0.8
  target shows.
- Reason codes change one feature at a time and miss interactions. They explain
  the model's score, not the cause of a transaction, and a binary feature's
  median is simply its more common value.
- `model.json` is plain JSON and is not signed; anyone who can edit it can
  change the model.

## Research context

Alam (2026), in a comparative study of machine learning models for digital
commerce analytics, reported that advanced models raised fraud-detection recall
from 72.4% to 88.9% after class imbalance was addressed, and that ensemble
methods were among the strongest performers. The author has also evaluated
random forest and ensemble methods for infection trend forecasting (Alam, 2025). This
repository implements that class-imbalance-aware ensemble approach as a
reusable tool; it does not reproduce the numbers of those studies. It pairs
with the sibling repository [txn-sentinel](https://github.com/rishaalam43/txn-sentinel),
which handles streaming alerts.

- Alam, R. (2026). A comparative study of machine learning models for predictive business analytics in digital commerce (2018–2026). American Journal of Advanced Technology and Engineering Solutions, 6(1), 545–582. https://doi.org/10.63125/2hj6p796
- Alam, R. (2025). Impact of random forest and ensemble methods on infection trend forecasting: A quantitative evaluation using global post COVID-19 data. ASRC Procedia: Global Perspectives in Science and Scholarship, 1(1), 2570–2610. https://doi.org/10.63125/b0yw2q91

## Development

```
pip install -e . pytest
pytest
```

MIT License.
