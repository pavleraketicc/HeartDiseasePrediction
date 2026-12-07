"""Compare classifiers on the UCI Cleveland heart-disease dataset."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

COLUMNS = (
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
    "exang", "oldpeak", "slope", "ca", "thal", "num",
)


def load_cleveland(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load UCI Cleveland rows and map disease severity 1–4 to positive."""
    data = pd.read_csv(path, header=None, na_values="?")
    if data.shape[1] != len(COLUMNS):
        raise ValueError("Expected the 14-column UCI processed.cleveland.data file")
    data.columns = list(COLUMNS)
    severity = data.pop("num")
    if not severity.isin(range(5)).all():
        raise ValueError("Expected disease labels from 0 to 4")
    return data, severity.gt(0).astype(int)


def main() -> None:
    """Print fold-averaged metrics for the supplied Cleveland data file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="path to processed.cleveland.data")
    features, target = load_cleveland(parser.parse_args().data)
    models = {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression()
        ),
        "Random forest": make_pipeline(
            SimpleImputer(strategy="median"), RandomForestClassifier(random_state=42)
        ),
    }
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    print(f"Rows: {len(target)} | positive: {target.sum()}")
    print("Model\tROC-AUC (mean ± SD)\tF1 (mean ± SD)")
    for name, model in models.items():
        scores = cross_validate(
            model, features, target, cv=folds, scoring=("roc_auc", "f1"),
            error_score="raise",
        )
        auc, f1 = scores["test_roc_auc"], scores["test_f1"]
        print(f"{name}\t{auc.mean():.3f} ± {auc.std():.3f}\t{f1.mean():.3f} ± {f1.std():.3f}")


if __name__ == "__main__":
    main()
