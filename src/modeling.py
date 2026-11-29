import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, recall_score,
    precision_score, f1_score, balanced_accuracy_score, brier_score_loss,
    precision_recall_curve, confusion_matrix)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier, export_text
from .preprocessing import Preprocessing
from .grouped_calibrated_classifier import GroupedCalibratedClassifier


class Modeling:
    @staticmethod
    def classification_metrics(truth, probability, threshold=0.5):
        prediction = (np.asarray(probability) >= threshold).astype(int)
        return {
            "AP": average_precision_score(truth, probability),
            "ROC_AUC": roc_auc_score(truth, probability),
            "Recall": recall_score(truth, prediction, zero_division=0),
            "Precision": precision_score(truth, prediction, zero_division=0),
            "F1": f1_score(truth, prediction, zero_division=0),
            "Balanced_accuracy": balanced_accuracy_score(truth, prediction),
            "Brier": brier_score_loss(truth, probability),
        }

    @staticmethod
    def summarize_scores(scores):
        return (
            scores.groupby("model")[["AP", "ROC_AUC", "Recall", "Precision", "F1", "Brier"]]
            .agg(["mean", "std"])
            .round(4)
        )

    @staticmethod
    def evaluate_model(pipeline, name, features, target, validation_splits, threshold=0.5):
        rows = []
        predictions = []
        for fold, (train, test) in enumerate(validation_splits):
            print(f"  {name}: kat {fold + 1}/{len(validation_splits)}", flush=True)
            train_features = features.iloc[train]
            train_target = target.iloc[train]
            test_features = features.iloc[test]
            test_target = target.iloc[test]
            fitted = clone(pipeline)
            fitted.fit(train_features, train_target)
            probability = fitted.predict_proba(test_features)[:, 1]
            row = {"model": name, "fold": fold}
            scores = Modeling.classification_metrics(test_target, probability, threshold)
            row.update(scores)
            rows.append(row)
            predictions.append(
                pd.DataFrame(
                    {
                        "row_id": features.iloc[test].index,
                        "fold": fold,
                        "target": target.iloc[test].to_numpy(),
                        "probability": probability,
                        "model": name,
                    }
                )
            )
        return pd.DataFrame(rows), pd.concat(predictions, ignore_index=True)

    @staticmethod
    def make_pipeline(estimator, indicator=True, columns=None):
        pipeline = Pipeline([
            ("preprocess", Preprocessing.make_preprocessor(indicator, columns)),
            ("model", estimator),
        ])
        if isinstance(estimator, LinearSVC):
            return Pipeline([("calibrated", GroupedCalibratedClassifier(pipeline, estimator.random_state))])
        return pipeline

    @staticmethod
    def compare_missing_indicators(features, target, validation_splits):
        parts = []
        for enabled in [False, True]:
            pipeline = Modeling.make_pipeline(LogisticRegression(max_iter=600), indicator=enabled)
            scores, _ = Modeling.evaluate_model(pipeline, "indicator=" + str(enabled), features, target, validation_splits)
            parts.append(scores)
        return pd.concat(parts, ignore_index=True)

    @staticmethod
    def compare_encodings(features, target, validation_splits, seed):
        names = ["onehot_bmi", "rare_bmi", "group_crossfit_target_bmi", "WRONG_full_target_bmi"]
        wrong = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", TargetEncoder(target_type="binary", smooth="auto")),
        ]).fit(features[["BMI"]], target)
        wrong_frame = features.copy()
        wrong_frame["BMI"] = wrong.transform(features[["BMI"]])[:, 0]
        rows = []
        for fold, (train, test) in enumerate(validation_splits):
            for name in names:
                frame = features
                if name == "WRONG_full_target_bmi":
                    frame = wrong_frame
                pipeline = Preprocessing.make_encoding_pipeline(name, seed)
                pipeline.fit(frame.iloc[train], target.iloc[train])
                probability = pipeline.predict_proba(frame.iloc[test])[:, 1]
                bmi_output = pipeline.named_steps["preprocess"].output_indices_["bmi"]
                encoded_levels = bmi_output.stop - bmi_output.start
                row = {"model": name, "fold": fold, "encoded_levels": encoded_levels}
                row.update(Modeling.classification_metrics(target.iloc[test], probability))
                rows.append(row)
        return pd.DataFrame(rows)

    @staticmethod
    def compare_leakage(features, target, validation_splits):
        matrix = Preprocessing.make_preprocessor().fit_transform(features, target)
        wrong = []
        for fold, (train, test) in enumerate(validation_splits):
            fitted = LogisticRegression(max_iter=600).fit(matrix[train], target.iloc[train])
            probability = fitted.predict_proba(matrix[test])[:, 1]
            row = {"model": "WRONG_full_preprocess", "fold": fold}
            row.update(Modeling.classification_metrics(target.iloc[test], probability))
            wrong.append(row)
        correct, _ = Modeling.evaluate_model(
            Modeling.make_pipeline(LogisticRegression(max_iter=600)), "correct_pipeline", features, target, validation_splits
        )
        return pd.concat([pd.DataFrame(wrong), correct], ignore_index=True)

    @staticmethod
    def create_models(seed):
        return {
            "Dummy": DummyClassifier(strategy="prior"),
            "Logistic": LogisticRegression(max_iter=600),
            "LogisticBalanced": LogisticRegression(max_iter=600, class_weight="balanced"),
            "LinearSVM": LinearSVC(dual="auto", max_iter=3000, random_state=seed),
            "Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=40, random_state=seed),
            "kNN": KNeighborsClassifier(n_neighbors=35, algorithm="brute", n_jobs=-1),
            "Forest": RandomForestClassifier(
                n_estimators=80, max_depth=12, min_samples_leaf=15, n_jobs=4, random_state=seed
            ),
            "HistGBBalanced": HistGradientBoostingClassifier(
                max_iter=100, max_leaf_nodes=15, l2_regularization=2,
                class_weight="balanced", random_state=seed,
            ),
            "HistGB": HistGradientBoostingClassifier(
                max_iter=100, max_leaf_nodes=15, l2_regularization=2, random_state=seed
            ),
        }

    @staticmethod
    def benchmark_models(models, features, target, validation_splits):
        score_tables = []
        prediction_tables = []
        for name, estimator in models.items():
            pipeline = Modeling.make_pipeline(estimator)
            scores, predictions = Modeling.evaluate_model(pipeline, name, features, target, validation_splits)
            score_tables.append(scores)
            prediction_tables.append(predictions)
        return pd.concat(score_tables, ignore_index=True), pd.concat(prediction_tables, ignore_index=True)

    @staticmethod
    def compare_thresholds(predictions):
        rows = []
        first_repeat = predictions.loc[predictions.fold.lt(3)]
        for name, part in first_repeat.groupby("model", sort=True):
            if part.row_id.duplicated().any():
                raise ValueError("Eşik seçiminde kişi başına tek OOF tahmini bekleniyor.")
            precision, recall, thresholds = precision_recall_curve(part.target, part.probability)
            denominator = precision[:-1] + recall[:-1]
            f1 = np.divide(2 * precision[:-1] * recall[:-1], denominator,
                           out=np.zeros_like(denominator), where=denominator != 0)
            best = np.flatnonzero(f1 == f1.max())[-1]
            selected = float(thresholds[best])
            for policy, threshold in [("fixed_0.5", 0.5), ("development_max_f1", selected)]:
                row = {"model": name, "policy": policy, "threshold": threshold, "n": len(part)}
                row.update(Modeling.classification_metrics(part.target, part.probability, threshold))
                matrix = confusion_matrix(part.target, part.probability.ge(threshold), labels=[0, 1])
                row.update(zip(["TN", "FP", "FN", "TP"], matrix.ravel()))
                rows.append(row)
        return pd.DataFrame(rows)

    @staticmethod
    def explain_tree(estimator, features, target):
        pipeline = Modeling.make_pipeline(estimator).fit(features, target)
        names = pipeline["preprocess"].get_feature_names_out()
        text = export_text(pipeline["model"], feature_names=list(names), max_depth=2)
        importance = pd.Series(pipeline["model"].feature_importances_, index=names).sort_values(
            ascending=False
        )
        numeric_pipeline = pipeline["preprocess"].named_transformers_["numeric"]
        numeric = numeric_pipeline["scale"]
        scale = pd.DataFrame(
            {"mean": numeric.mean_, "std": numeric.scale_},
            index=numeric_pipeline["impute"].get_feature_names_out(),
        )
        return text, importance, scale

    @staticmethod
    def nested_tree_search(features, target, groups, validation_splits, seed):
        grid = {"model__max_depth": [3, 6, 10], "model__min_samples_leaf": [20, 60]}
        inner = StratifiedGroupKFold(3, shuffle=True, random_state=seed)
        search = GridSearchCV(
            Modeling.make_pipeline(DecisionTreeClassifier(random_state=seed)),
            grid,
            scoring="average_precision",
            cv=inner,
            n_jobs=1,
        )
        search.fit(features, target, groups=groups)
        rows = []
        for fold, (train, test) in enumerate(validation_splits):
            fitted = clone(search)
            fitted.fit(
                features.iloc[train], target.iloc[train], groups=groups.iloc[train]
            )
            probability = fitted.predict_proba(features.iloc[test])[:, 1]
            rows.append(
                {
                    "fold": fold,
                    "inner_best": fitted.best_score_,
                    "outer_AP": Modeling.classification_metrics(target.iloc[test], probability)["AP"],
                }
            )
        return search.best_score_, pd.DataFrame(rows)

    @staticmethod
    def mcnemar_test(truth, probabilities, threshold):
        first, second = list(probabilities)
        truth = np.asarray(truth)
        correct_a = (probabilities[first] >= threshold) == truth
        correct_b = (probabilities[second] >= threshold) == truth
        count_b = int((correct_a & ~correct_b).sum())
        count_c = int((~correct_a & correct_b).sum())
        if count_b + count_c == 0:
            p_value = 1.0
        else:
            test_result = binomtest(count_b, count_b + count_c, 0.5)
            p_value = float(test_result.pvalue)
        return {
            "first": first,
            "second": second,
            "only_first_correct": count_b,
            "only_second_correct": count_c,
            "p_value": p_value,
        }

    @staticmethod
    def threshold_sensitivity(predictions):
        rows = []
        for fold, part in predictions.groupby("fold"):
            for threshold in [0.1, 0.2, 0.3, 0.5, 0.7]:
                row = {"fold": fold, "threshold": threshold}
                row.update(Modeling.classification_metrics(part.target, part.probability, threshold))
                rows.append(row)
        return pd.DataFrame(rows)
