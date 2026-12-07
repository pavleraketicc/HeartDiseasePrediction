# Heart Disease Classification

How much better do two tabular classifiers separate labeled cases than a majority-class baseline? This is an educational benchmark, **not a clinical risk or diagnosis tool**.

## Method

UCI Cleveland data → binary target (0 vs. 1–4) → five stratified folds → fit preprocessing and classifier on each training fold → score its held-out fold.

Logistic regression provides a linear reference; a random forest checks whether nonlinear splits improve the same evaluation. Both impute missing values inside each training fold. Only logistic regression scales the features. A majority baseline shows what happens without using any features.

## Results

303 rows, 139 positives. Mean ± standard deviation across five folds with seed 42; Python 3.13, pandas 2.3.3, scikit-learn 1.6.1.

| Model | ROC-AUC | F1 (positive class) |
|---|---:|---:|
| Majority baseline | 0.500 ± 0.000 | 0.000 ± 0.000 |
| Logistic regression | 0.912 ± 0.018 | 0.813 ± 0.055 |
| Random forest | 0.908 ± 0.023 | 0.817 ± 0.042 |

The two trained models perform similarly on this split; these results do not establish a winner. The majority baseline predicts no positives, so its positive-class F1 is zero.

## Run and test

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
curl -fL 'https://archive.ics.uci.edu/static/public/45/heart+disease.zip' -o heart-disease.zip
unzip -p heart-disease.zip processed.cleveland.data > processed.cleveland.data
python benchmark.py processed.cleveland.data
python -m unittest -v
```

The unit test checks missing-value parsing, target encoding, and separation of the target from the features. It runs without downloading the dataset.

## Limitations

- This is a small, historical cohort from one site. There is no external validation, calibration, or subgroup evaluation. Fold variability is not a confidence interval.
- The benchmark treats existing category codes as numeric; it does not compare encodings or tune hyperparameters.
- The [original exploratory notebook](Pavle%20Raketic.ipynb) uses a Kaggle CSV and fits its scaler before the split. Its historical results are **not** used in the table above. `benchmark.py` is the reproducible evaluation path.

Data source: [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease), Cleveland subset. Raw data is not included in the repository.
