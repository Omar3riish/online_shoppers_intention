"""Shared preprocessing for the Online Shoppers Purchasing Intention project."""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class SessionFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create row-level behavioral features from raw session columns."""

    def __init__(self, include_page_values=True):
        self.include_page_values = include_page_values

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()
        df["TotalPages"] = (
            df["Administrative"] + df["Informational"] + df["ProductRelated"]
        )
        df["TotalDuration"] = (
            df["Administrative_Duration"]
            + df["Informational_Duration"]
            + df["ProductRelated_Duration"]
        )
        df["AvgTimePerPage"] = df["TotalDuration"] / (df["TotalPages"] + 1.0)
        df["ProductPageShare"] = df["ProductRelated"] / (df["TotalPages"] + 1.0)
        df["ExitMinusBounce"] = df["ExitRates"] - df["BounceRates"]

        if self.include_page_values and "PageValues" in df.columns:
            df["HasPageValue"] = (df["PageValues"] > 0).astype(int)
        elif not self.include_page_values and "PageValues" in df.columns:
            df = df.drop(columns=["PageValues"])

        categorical = [
            "Month", "VisitorType", "Weekend", "OperatingSystems",
            "Browser", "Region", "TrafficType",
        ]
        for column in categorical:
            df[column] = df[column].astype(str)
        return df


def build_preprocessing_pipeline(include_page_values=True):
    """Build the same feature engineering and preprocessing used for training."""
    numeric = [
        "Administrative", "Administrative_Duration",
        "Informational", "Informational_Duration",
        "ProductRelated", "ProductRelated_Duration",
        "BounceRates", "ExitRates", "SpecialDay",
        "TotalPages", "TotalDuration", "AvgTimePerPage",
        "ProductPageShare", "ExitMinusBounce",
    ]
    if include_page_values:
        numeric.extend(["PageValues", "HasPageValue"])

    categorical = [
        "Month", "VisitorType", "Weekend",
        "OperatingSystems", "Browser", "Region", "TrafficType",
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    transformer = ColumnTransformer([
        ("num", numeric_pipeline, numeric),
        ("cat", categorical_pipeline, categorical),
    ], remainder="drop")

    return Pipeline([
        ("feature_engineer", SessionFeatureEngineer(include_page_values)),
        ("preprocessor", transformer),
    ])
