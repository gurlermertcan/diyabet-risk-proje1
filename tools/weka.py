import csv
import os
import re
import subprocess
import pandas as pd
from src.settings import Settings
from src.preprocessing import Preprocessing
from src.modeling import Modeling


class Weka:
    WEKA_CLASSIFIERS = {'ZeroR': 'weka.classifiers.rules.ZeroR', 'J48': 'weka.classifiers.trees.J48'}

    @staticmethod
    def run_weka(class_name, arguments):
        home = Settings.WEKA_WORK_DIR / "home"
        home.mkdir(exist_ok=True)
        jars = [str(Settings.WEKA_DIR / "weka.jar"), str(Settings.WEKA_DIR / "bounce.jar")]
        classpath = os.pathsep.join(jars)
        command = [
            str(Settings.JAVA_PATH),
            "-Xmx2g",
            "-DWEKA_HOME=" + str(home),
            "-Dweka.packageManager.offline=true",
            "-cp",
            classpath,
            class_name,
            *arguments,
        ]
        environment = os.environ.copy()
        environment["WEKA_HOME"] = str(home)
        process = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=1200,
            encoding="utf-8",
            errors="replace",
            env=environment,
        )
        if process.returncode:
            raise RuntimeError(process.stderr or process.stdout)
        return process.stdout + "\n" + process.stderr

    @staticmethod
    def write_arff(frame, path, nominal):
        lines = ["@relation diabetes", ""]
        for name in frame:
            values = sorted(frame[name].dropna().unique())
            kind = "numeric"
            if name in nominal:
                kind = "{" + ",".join(str(value) for value in values) + "}"
            lines.append("@attribute " + name + " " + kind)
        lines += ["", "@data"]
        for row in frame.itertuples(index=False, name=None):
            lines.append(",".join("?" if pd.isna(value) else str(value) for value in row))
        path.write_text("\n".join(lines), encoding="utf-8")

    @staticmethod
    def read_weka_predictions(text, model_name):
        rows = []
        header_found = False
        for values in csv.reader(text.splitlines()):
            if values and values[0] == "inst#":
                header_found = True
                continue
            if not header_found or not values or not values[0].isdigit():
                continue
            actual = values[1].split(":")[1]
            predicted = values[2].split(":")[1]
            probability = values[5].replace("*", "")
            rows.append({
                "model": model_name,
                "position": int(values[0]) - 1,
                "target": int(float(actual)),
                "predicted": int(float(predicted)),
                "probability": float(probability),
            })
        if not rows:
            raise ValueError("Weka'nın CSV tahminleri okunamadı.")
        return pd.DataFrame(rows)

    @staticmethod
    def run_native_weka(development_data):
        frame = development_data[Settings.FEATURES + [Settings.TARGET]]
        nominal = [name for name in Settings.FEATURES if name not in Settings.NUMERIC] + [Settings.TARGET]
        path = Settings.WEKA_WORK_DIR / "weka_classification.arff"
        Weka.write_arff(frame, path, nominal)
        results = {}
        for name, class_name in Weka.WEKA_CLASSIFIERS.items():
            arguments = ["-t", str(path), "-x", "10", "-s", str(Settings.SEED)]
            if name == "J48":
                arguments += ["-M", "40"]
            results[name] = Weka.run_weka(class_name, arguments)
            (Settings.RESULTS_DIR / f"weka_{name}.txt").write_text(results[name], encoding="utf-8")
        return results

    @staticmethod
    def predict_weka_fold(development_data, train, test):
        nominal = [name for name in Settings.FEATURES if name not in Settings.NUMERIC] + [Settings.TARGET]
        frame = development_data[Settings.FEATURES + [Settings.TARGET]]
        paths = [Settings.WEKA_WORK_DIR / "weka_train.arff", Settings.WEKA_WORK_DIR / "weka_test.arff"]
        for ids, path in [(train, paths[0]), (test, paths[1])]:
            Weka.write_arff(frame.iloc[ids], path, nominal)
        results = []
        for name, class_name in Weka.WEKA_CLASSIFIERS.items():
            arguments = [
                "-t", str(paths[0]), "-T", str(paths[1]),
                "-classifications",
                "weka.classifiers.evaluation.output.prediction.CSV -distribution -decimals 17",
            ]
            if name == "J48":
                arguments += ["-M", "40"]
            text = Weka.run_weka(class_name, arguments)
            predictions = Weka.read_weka_predictions(text, name)
            results.append(predictions)
        result = pd.concat(results, ignore_index=True)
        if len(result) != 2 * len(test):
            raise ValueError("Weka tahmin sayısı uyuşmuyor.")
        return result

    @staticmethod
    def compare_weka_classifiers(development_data, features, target, groups, models):
        splits = Preprocessing.make_grouped_splits(
            features, target, groups, folds=10, repeats=1, seed=Settings.SEED
        )
        rows = []
        predictions = []
        for fold, (train, test) in enumerate(splits):
            frame = Weka.predict_weka_fold(development_data, train, test)
            for name, part in frame.groupby("model"):
                row = {"model": "Weka_" + name, "fold": fold}
                row.update(Modeling.classification_metrics(part.target, part.probability))
                rows.append(row)
                part = part.copy()
                part["row_id"] = features.iloc[test].index
                part["fold"] = fold
                predictions.append(part)
            if not frame.loc[frame.model.eq("ZeroR"), "predicted"].eq(0).all():
                raise ValueError("ZeroR kararı değişti.")
        python = []
        for name in ["Dummy", "Tree"]:
            result, _ = Modeling.evaluate_model(Modeling.make_pipeline(models[name]), "Python_" + name, features, target, splits)
            python.append(result)
        score_tables = [pd.DataFrame(rows)] + python
        return pd.concat(score_tables, ignore_index=True), pd.concat(predictions)

    @staticmethod
    def compare_weka_rules(text, rules):
        rows = []
        for line in text.splitlines():
            if "==>" not in line or "Diabetes=1" not in line.split("==>")[-1]:
                continue
            left, right = line.split("==>", 1)
            items = re.findall(r"(AgeBand|BMIBand|HighBP|GenHealth)=([^\s]+)", left)
            antecedent = frozenset(name + "=" + value for name, value in items)
            match = rules.loc[rules.antecedents.eq(antecedent)]
            confidence = re.search(r"conf:\(([^)]+)\)", right)
            if len(match) and confidence:
                python = float(match.iloc[0]["confidence"])
                weka = float(confidence.group(1))
                rows.append(
                    {
                        "antecedent": " & ".join(sorted(antecedent)),
                        "python_confidence": python,
                        "weka_confidence_rounded": weka,
                        "absolute_difference": abs(python - weka),
                    }
                )
        return pd.DataFrame(rows)

    @staticmethod
    def check_weka_rules(transactions, rules, min_support=0.01, min_confidence=0.20):
        path = Settings.WEKA_WORK_DIR / "weka_transactions.arff"
        Weka.write_arff(transactions, path, list(transactions.columns))
        arguments = [
            "-t",
            str(path),
            "-N",
            "2147483647",
            "-T",
            "0",
            "-C",
            str(min_confidence),
            "-U",
            "1.0",
            "-M",
            str(min_support),
            "-D",
            "0.05",
            "-A",
            "-c",
            "last",
        ]
        text = Weka.run_weka("weka.associations.Apriori", arguments)
        (Settings.RESULTS_DIR / "weka_Apriori.txt").write_text(text, encoding="utf-8")
        comparison = Weka.compare_weka_rules(text, rules)
        if len(comparison) != len(rules):
            raise ValueError("Weka/Python kural sayısı eşleşmedi.")
        if comparison.absolute_difference.max() > 0.00500001:
            raise ValueError("Güven farkı yuvarlamayı aşıyor.")
        return text, comparison
