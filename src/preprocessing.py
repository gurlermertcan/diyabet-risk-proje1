from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from .settings import Settings


class Preprocessing:
    @staticmethod
    def make_grouped_splits(frame, target, groups, folds=3, repeats=2, seed=42):
        result = []
        for repeat in range(repeats):
            splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=seed + repeat)
            for train, test in splitter.split(frame, target, groups):
                if set(groups.iloc[train]) & set(groups.iloc[test]):
                    raise ValueError("Profil sızıntısı bulundu.")
                result.append((train, test))
        return result

    @staticmethod
    def make_preprocessor(indicator=True, columns=None):
        if columns is None:
            columns = Settings.FEATURES
        numeric = []
        categorical = []
        for name in columns:
            if name in Settings.NUMERIC:
                numeric.append(name)
            else:
                categorical.append(name)
        numeric_steps = [
            ("impute", SimpleImputer(strategy="median", add_indicator=indicator)),
            ("scale", StandardScaler()),
        ]
        category_steps = [
            ("impute", SimpleImputer(strategy="most_frequent", add_indicator=indicator)),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
        return ColumnTransformer(
            [
                ("numeric", Pipeline(numeric_steps), numeric),
                ("categorical", Pipeline(category_steps), categorical),
            ],
            verbose_feature_names_out=False,
        )

    @staticmethod
    def make_encoding_pipeline(name, seed):
        other_columns = Settings.FEATURES.copy()
        other_columns.remove("BMI")
        bmi_columns = ["BMI"]
        if name == "group_crossfit_target_bmi":
            from .grouped_target_encoder import GroupedTargetEncoder
            bmi_encoder = GroupedTargetEncoder(seed=seed)
            bmi_columns = Settings.FEATURES
        elif name == "WRONG_full_target_bmi":
            bmi_encoder = "passthrough"
        else:
            minimum_frequency = None
            if name == "rare_bmi":
                minimum_frequency = 0.01
            elif name != "onehot_bmi":
                raise ValueError("Bilinmeyen BMI kodlama yöntemi: " + name)
            bmi_encoder = Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(
                    handle_unknown="ignore", sparse_output=False,
                    min_frequency=minimum_frequency,
                )),
            ])
        preprocessor = ColumnTransformer([
            ("other", Preprocessing.make_preprocessor(columns=other_columns), other_columns),
            ("bmi", bmi_encoder, bmi_columns),
        ])
        return Pipeline([
            ("preprocess", preprocessor),
            ("model", LogisticRegression(max_iter=600)),
        ])
