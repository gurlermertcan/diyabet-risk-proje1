import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder
from sklearn.utils.validation import check_is_fitted
from .settings import Settings
from .preprocessing import Preprocessing


class GroupedTargetEncoder(TransformerMixin, BaseEstimator):
    def __init__(self, seed=42):
        self.seed = seed

    @staticmethod
    def make_encoder():
        return Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("target", TargetEncoder(target_type="binary", smooth="auto")),
        ])

    def fit(self, X, y):
        self.encoder_ = self.make_encoder()
        self.encoder_.fit(X[["BMI"]], y)
        return self

    def fit_transform(self, X, y=None):
        if y is None:
            raise ValueError("Hedef kodlama için eğitim etiketleri gereklidir.")
        target = pd.Series(np.asarray(y), index=X.index)
        groups = pd.util.hash_pandas_object(X[Settings.FEATURES], index=False)
        splits = Preprocessing.make_grouped_splits(
            X, target, groups, folds=3, repeats=1, seed=self.seed,
        )
        encoded = np.empty((len(X), 1))
        for train, validation in splits:
            inner_encoder = self.make_encoder()
            inner_encoder.fit(X.iloc[train][["BMI"]], target.iloc[train])
            encoded[validation] = inner_encoder.transform(X.iloc[validation][["BMI"]])
        self.fit(X, target)
        return encoded

    def transform(self, X):
        check_is_fitted(self, "encoder_")
        return self.encoder_.transform(X[["BMI"]])
