from pathlib import Path
import shutil


class Settings:
    FEATURES = [
        "KidneyDisease",
        "HighBP",
        "HighChol",
        "CholCheck",
        "Asthma",
        "COPD",
        "BMI",
        "Smoker",
        "Stroke",
        "HeartDiseaseorAttack",
        "PhysActivity",
        "HvyAlcoholConsump",
        "GenHlth",
        "MentHlth",
        "PhysHlth",
        "DiffWalk",
        "Sex",
        "AgeGroup",
    ]

    NUMERIC = ["BMI", "GenHlth", "MentHlth", "PhysHlth", "AgeGroup"]

    TARGET = "Diabetes_binary"

    RAW_FILE = "brfss2023_raw.zip"

    RAW_SHA256 = "e3dade7b1a76fa9f49d14061afd486cb7a77c0a8ab87674a82a65215a141678b"

    SEED = 42

    THRESHOLD = 0.50

    PROJECT_ROOT = Path(__file__).resolve().parents[1]

    DATA_DIR = PROJECT_ROOT / "data"

    RESULTS_DIR = PROJECT_ROOT / "results"

    WEKA_DIR = PROJECT_ROOT / "runtime/weka"

    WEKA_WORK_DIR = PROJECT_ROOT / ".cache/weka"

    JAVA_PATH = PROJECT_ROOT / "runtime/java/bin/java.exe"

    if not JAVA_PATH.is_file():
        JAVA_PATH = Path(shutil.which("java") or "java")
