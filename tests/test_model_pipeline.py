import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from model_utils import build_preprocessing_pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "online_shoppers_intention.csv"


def _sample_data(n=600):
    data = pd.read_csv(DATA_PATH).drop_duplicates()
    X_train, _, y_train, _ = train_test_split(
        data.drop(columns=["Revenue"]),
        data["Revenue"].astype(int),
        train_size=n,
        random_state=42,
        stratify=data["Revenue"].astype(int),
    )
    return X_train, y_train


def _small_model():
    X, y = _sample_data()
    model = Pipeline([
        ("prep", build_preprocessing_pipeline(include_page_values=True)),
        ("clf", HistGradientBoostingClassifier(
            max_iter=15, max_leaf_nodes=15, min_samples_leaf=10, random_state=42
        )),
    ])
    return model, X, y


def test_pipeline_fits_and_returns_valid_probabilities():
    model, X, y = _small_model()
    model.fit(X, y)
    probabilities = model.predict_proba(X.iloc[:20])[:, 1]

    assert probabilities.shape == (20,)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_pipeline_handles_unseen_categories():
    model, X, y = _small_model()
    model.fit(X, y)
    sample = X.iloc[:2].copy()
    sample.loc[sample.index[0], "Month"] = "FutureMonth"
    sample.loc[sample.index[1], "VisitorType"] = "UnseenVisitor"
    probabilities = model.predict_proba(sample)[:, 1]

    assert len(probabilities) == 2
    assert np.isfinite(probabilities).all()


def test_pipeline_joblib_round_trip(tmp_path):
    model, X, y = _small_model()
    model.fit(X, y)
    expected = model.predict_proba(X.iloc[:10])[:, 1]

    artifact = tmp_path / "pipeline.joblib"
    joblib.dump(model, artifact)
    restored = joblib.load(artifact)
    actual = restored.predict_proba(X.iloc[:10])[:, 1]

    np.testing.assert_allclose(actual, expected)
