import hashlib
import json
from pathlib import Path
import shutil
import zipfile
import numpy as np
import pandas as pd
import sklearn
from .settings import Settings


class Data:
    TRANSFER_FILES = ['manifest.json', 'model_pipeline.joblib', 'clean_sample.csv', 'splits.csv', 'model_fold_scores.csv', 'out_of_fold_predictions.csv', 'selected_model_oof.csv', 'data_lineage.json']

    @staticmethod
    def load_source(data_dir=Settings.DATA_DIR):
        archive = data_dir / Settings.RAW_FILE
        if not archive.is_file():
            raise FileNotFoundError(f"Ham BRFSS arşivi eksik: {archive}")
        with archive.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != Settings.RAW_SHA256:
            raise ValueError("Ham BRFSS arşivi beklenen sürümle uyuşmuyor.")
        columns = [
            "DIABETE4",
            "CHCKDNY2",
            "BPHIGH6",
            "TOLDHI3",
            "CHOLCHK3",
            "ASTHMA3",
            "CHCCOPD3",
            "_BMI5",
            "SMOKE100",
            "CVDSTRK3",
            "_MICHD",
            "EXERANY2",
            "_RFDRHV8",
            "_HLTHPL1",
            "MEDCOST1",
            "GENHLTH",
            "MENTHLTH",
            "PHYSHLTH",
            "DIFFWALK",
            "SEXVAR",
            "_SEX",
            "_AGEG5YR",
            "EDUCA",
            "INCOME3",
        ]
        with zipfile.ZipFile(archive) as package:
            with package.open("LLCP2023.csv") as stream:
                return pd.read_csv(stream, usecols=columns)

    @staticmethod
    def map_source_fields(source):
        maps = {
            "Diabetes_binary": ("DIABETE4", {1: 1, 2: 0, 3: 0, 4: 0}),
            "HighBP": ("BPHIGH6", {1: 1, 2: 0, 3: 0, 4: 0}),
            "HighChol": ("TOLDHI3", {1: 1, 2: 0}),
            "CholCheck": ("CHOLCHK3", {1: 0, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 8: 0}),
            "Smoker": ("SMOKE100", {1: 1, 2: 0}),
            "Stroke": ("CVDSTRK3", {1: 1, 2: 0}),
            "HeartDiseaseorAttack": ("_MICHD", {1: 1, 2: 0}),
            "PhysActivity": ("EXERANY2", {1: 1, 2: 0}),
            "HvyAlcoholConsump": ("_RFDRHV8", {1: 0, 2: 1}),
            "AnyHealthcare": ("_HLTHPL1", {1: 1, 2: 0}),
            "NoDocbcCost": ("MEDCOST1", {1: 1, 2: 0}),
            "DiffWalk": ("DIFFWALK", {1: 1, 2: 0}),
            "Sex": ("_SEX", {1: 1, 2: 0}),
        }
        result = pd.DataFrame(index=source.index)
        for target, (original, mapping) in maps.items():
            result[target] = source[original].map(mapping)
        for target, original in {
            "KidneyDisease": "CHCKDNY2",
            "Asthma": "ASTHMA3",
            "COPD": "CHCCOPD3",
        }.items():
            result[target] = source[original]
        result["BMI"] = (source._BMI5 / 100).round()
        for original, target in [("MENTHLTH", "MentHlth"), ("PHYSHLTH", "PhysHlth")]:
            result[target] = (
                source[original].replace(88, 0).where(source[original].isin(list(range(1, 31)) + [88]))
            )
        for target, original, maximum in [
            ("GenHlth", "GENHLTH", 5),
            ("AgeGroup", "_AGEG5YR", 13),
            ("Education", "EDUCA", 6),
            ("Income", "INCOME3", 11),
        ]:
            result[target] = source[original].where(source[original].between(1, maximum))
        return result

    @staticmethod
    def prepare_source(source):
        columns = [
            "Diabetes_binary", "KidneyDisease", "HighBP", "HighChol", "CholCheck",
            "Asthma", "COPD", "BMI", "Smoker", "Stroke", "HeartDiseaseorAttack",
            "PhysActivity", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost",
            "GenHlth", "MentHlth", "PhysHlth", "DiffWalk", "Sex", "AgeGroup",
            "Education", "Income",
        ]
        mapped = Data.map_source_fields(source)[columns]
        return mapped.dropna(subset=["Diabetes_binary"]).astype(float)

    @staticmethod
    def clean_health_codes(frame):
        result = frame.copy()
        for column in ["KidneyDisease", "Asthma", "COPD"]:
            unexpected = set(frame[column].dropna().unique()) - {1, 2, 7, 9}
            if unexpected:
                raise ValueError(f"{column}: beklenmeyen kod {unexpected}")
            result[column] = frame[column].map({1: 1, 2: 0})
        return result

    @staticmethod
    def audit_columns(raw, clean):
        result = pd.DataFrame(
            {
                "storage_type": raw.dtypes.astype(str),
                "missing_raw": raw.isna().mean(),
                "missing_clean": clean.isna().mean(),
                "unique": raw.nunique(),
                "zero_rate": raw.eq(0).mean(),
                "minimum": raw.min(),
                "maximum": raw.max(),
            }
        )
        result["measurement"] = "categorical"
        result.loc[["BMI", "MentHlth", "PhysHlth"], "measurement"] = "numeric"
        result.loc[["AgeGroup", "Income", "Education", "GenHlth"], "measurement"] = "ordinal"
        return result

    @staticmethod
    def audit_source(source, prepared):
        retained = source.loc[prepared.index]
        return {
            "survey_wave": 2023,
            "source_file": Settings.RAW_FILE,
            "source_sha256": Settings.RAW_SHA256,
            "source_rows": len(source),
            "source_columns_read": len(source.columns),
            "clean_rows": len(prepared),
            "dropped_rows": len(source) - len(prepared),
            "clean_columns": list(prepared.columns),
            "target_source": "DIABETE4",
            "target_mapping": {"1": 1, "2": 0, "3": 0, "4": 0},
            "unknown_target": "excluded",
            "source_target_counts": {
                str(code): int(count)
                for code, count in source.DIABETE4.value_counts(dropna=False).items()
            },
            "retained_target_counts": {
                str(int(code)): int(count)
                for code, count in prepared.Diabetes_binary.value_counts().items()
            },
            "sexvar_disagreements": int(retained.SEXVAR.ne(retained._SEX).sum()),
            "cohort_rule": "Fixed code mapping, exclude unknown target only; retain missing inputs for fold-local imputation",
        }

    @staticmethod
    def save_table(frame, name, index=False):
        frame.to_csv(Settings.RESULTS_DIR / name, index=index, encoding="utf-8-sig")

    @staticmethod
    def save_json(value, name):
        path = Settings.RESULTS_DIR / name
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def read_transfer_manifest(directory):
        if directory is None or not str(directory).strip():
            raise ValueError("Proje 1'den aktarılan veri klasörünü seçin.")
        source = Path(directory).expanduser().resolve()
        if not source.is_dir():
            raise ValueError("Seçilen veri klasörü bulunamadı.")
        missing = [name for name in Data.TRANSFER_FILES if not (source / name).is_file()]
        if missing:
            raise ValueError("Bu klasör eksik bir aktarım içeriyor. Eksik: " + ", ".join(missing))
        try:
            manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8-sig"))
        except (ValueError, OSError) as error:
            raise ValueError(
                "Aktarım bilgisi okunamadı; Proje 1 çıktısını yeniden seçin."
            ) from error
        if manifest.get("features") != Settings.FEATURES:
            raise ValueError("Verinin model alanları bu Proje 2 sürümüyle uyumlu değil.")
        if manifest.get("versions", {}).get("sklearn") != sklearn.__version__:
            raise ValueError("Modelin sklearn sürümü bu uygulamayla uyumlu değil.")
        try:
            threshold = float(manifest.get("threshold", -1))
        except (TypeError, ValueError) as error:
            raise ValueError("Aktarımın eşik bilgisi geçersiz.") from error
        if not isinstance(manifest.get("seed"), int) or not 0 <= threshold <= 1:
            raise ValueError("Aktarımın tohum/eşik bilgisi eksik veya geçersiz.")
        return manifest

    @staticmethod
    def export_transfer(destination):
        source = Settings.RESULTS_DIR
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        for name in Data.TRANSFER_FILES:
            shutil.copy2(source / name, destination / name)
        Data.read_transfer_manifest(destination)
        return destination
