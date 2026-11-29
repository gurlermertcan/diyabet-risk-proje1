import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.utils.validation import check_is_fitted
from .settings import Settings
from .preprocessing import Preprocessing


class GroupedCalibratedClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator, seed=42):
        self.estimator = estimator
        self.seed = seed

    def fit(self, X, y):
        groups = pd.util.hash_pandas_object(X[Settings.FEATURES], index=False)
        target = pd.Series(y, index=X.index)
        splits = Preprocessing.make_grouped_splits(X, target, groups, repeats=1, seed=self.seed)
        self.classifier_ = CalibratedClassifierCV(
            estimator=self.estimator, method="sigmoid", cv=splits,
            ensemble=False, n_jobs=1,
        )
        self.classifier_.fit(X, target)
        self.classes_ = self.classifier_.classes_
        self.n_features_in_ = len(X.columns)
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "classifier_")
        return self.classifier_.predict_proba(X)

    def predict(self, X):
        check_is_fitted(self, "classifier_")
        return self.classifier_.predict(X)
