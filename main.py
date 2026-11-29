import argparse
from datetime import datetime, timezone
import hashlib
from importlib import import_module, metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile


class Main:
    ROOT = Path(__file__).resolve().parent

    sys.path.insert(0, str(ROOT))

    NOTEBOOK = ROOT / "BIL545_Project1_Diabetes.ipynb"

    PROJECT_FILES = (
        "BIL545_Project1_Diabetes.ipynb", "requirements.txt", "setup.cmd",
        "src/settings.py", "src/data.py", "src/preprocessing.py", "src/modeling.py",
        "src/association.py", "src/grouped_target_encoder.py", "src/grouped_calibrated_classifier.py",
        "tools/notebook_shell.py", "tools/sync_notebook.py", "tools/plots.py", "tools/weka.py",
        "tools/setup_project.py",
    )
    DATA_URL = "https://api.kaggle.com/v1/datasets/download/luisangelparra/cdc-brfss-survey-2023?datasetVersionNumber=1"
    WEKA_FILES = {
        "weka.jar": (
            "https://repo.maven.apache.org/maven2/nz/ac/waikato/cms/weka/weka-stable/3.8.6/weka-stable-3.8.6.jar",
            "932ea2f342b58fe45736389e9c426d5b5955e610d1f5f6485117f532068915e9",
        ),
        "bounce.jar": (
            "https://repo.maven.apache.org/maven2/nz/ac/waikato/cms/weka/thirdparty/bounce/0.18/bounce-0.18.jar",
            "bffff1505335c02256b7ab2ccffbe4aa4d3ac9fe14c17557809b7c9d99d666ca",
        ),
    }

    @staticmethod
    def configure_environment():
        cache = Main.ROOT / ".cache"
        for name in ("tmp", "mpl", "ipython"):
            (cache / name).mkdir(parents=True, exist_ok=True)
        os.environ.update({
            "BIL545_OFFLINE": "1",
            "MPLCONFIGDIR": str(cache / "mpl"),
            "IPYTHONDIR": str(cache / "ipython"),
            "TEMP": str(cache / "tmp"),
            "TMP": str(cache / "tmp"),
            "OMP_NUM_THREADS": str(min(4, os.cpu_count() or 1)),
            "OPENBLAS_NUM_THREADS": str(min(4, os.cpu_count() or 1)),
            "MKL_NUM_THREADS": str(min(4, os.cpu_count() or 1)),
        })
        os.chdir(Main.ROOT)
        for stream in (sys.stdin, sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8")

    @staticmethod
    def check_project_files():
        return ["Proje dosyası eksik: " + name + ". ZIP'in tamamını ayıklayın."
                for name in Main.PROJECT_FILES if not (Main.ROOT / name).is_file()]

    @staticmethod
    def check_python_packages():
        requirements = Main.ROOT / "requirements.txt"
        if not requirements.is_file():
            return []
        missing = []
        different = []
        for line in requirements.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, expected = line.split("==", 1)
            try:
                installed = metadata.version(name)
            except metadata.PackageNotFoundError:
                missing.append(name)
                continue
            if installed != expected:
                different.append(f"{name}: kurulu {installed}, gereken {expected}")
        issues = []
        if missing:
            issues.append("Python paketleri eksik: " + ", ".join(missing))
        if different:
            issues.append("Paket sürümleri requirements.txt ile farklı: " + "; ".join(different))
        if not issues:
            for module in ("numpy", "pandas", "scipy", "sklearn.preprocessing", "sklearn.calibration",
                           "mlxtend.frequent_patterns", "matplotlib.pyplot", "IPython", "nbformat", "joblib"):
                try:
                    import_module(module)
                except Exception as error:
                    issues.append(f"{module} yüklenemedi: {type(error).__name__}: {error}")
        return issues

    @staticmethod
    def matches_sha256(path, expected):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest() == expected

    @staticmethod
    def check_raw_data():
        from src.settings import Settings

        path = Main.ROOT / "data" / Settings.RAW_FILE
        advice = f"Dosyayı {path} konumuna koyun. İndirme: {Main.DATA_URL}"
        if not path.is_file():
            return ["Ham veri eksik. " + advice]
        try:
            if not Main.matches_sha256(path, Settings.RAW_SHA256):
                return ["Ham verinin SHA256 özeti beklenen sürümle uyuşmuyor; dosya bozuk veya farklı sürüm. " + advice]
            with zipfile.ZipFile(path) as archive:
                if "LLCP2023.csv" not in archive.namelist():
                    return ["Ham arşivin içinde LLCP2023.csv bulunamadı. " + advice]
        except (OSError, zipfile.BadZipFile) as error:
            return [f"Ham veri arşivi okunamadı: {error}. " + advice]
        return []

    @staticmethod
    def find_java():
        packaged = Main.ROOT / "runtime/java/bin/java.exe"
        if packaged.is_file():
            return str(packaged)
        return shutil.which("java")

    @staticmethod
    def check_java():
        java = Main.find_java()
        if not java:
            return ["Java bulunamadı. Java kurun (doğrulanan ortam: Java 17) ve bin klasörünü PATH'e ekleyin. Kontrol: java -version"]
        try:
            result = subprocess.run([java, "-version"], capture_output=True, text=True, timeout=15,
                                    encoding="utf-8", errors="replace")
        except (OSError, subprocess.TimeoutExpired) as error:
            return [f"Java başlatılamadı: {error}. Kontrol: java -version"]
        if result.returncode:
            return ["Java sürümü okunamadı: " + (result.stderr or result.stdout).strip()]
        return []

    @staticmethod
    def check_weka():
        issues = []
        for name, (url, digest) in Main.WEKA_FILES.items():
            path = Main.ROOT / "runtime/weka" / name
            if not path.is_file():
                issues.append(f"Weka dosyası eksik: {path}. İndirin: {url}")
            else:
                try:
                    if not Main.matches_sha256(path, digest):
                        issues.append(f"{name} SHA256 doğrulaması başarısız; bozuk veya farklı sürüm. İndirin: {url}")
                except OSError as error:
                    issues.append(f"{name} okunamadı: {error}")
        java = Main.find_java()
        if not issues and java:
            classpath = os.pathsep.join(str(Main.ROOT / "runtime/weka" / name) for name in Main.WEKA_FILES)
            try:
                result = subprocess.run([java, "-Dweka.packageManager.offline=true", "-cp", classpath, "weka.core.Version"],
                                        capture_output=True, text=True, timeout=15, encoding="utf-8", errors="replace")
                if result.returncode:
                    issues.append("Java, Weka'yı açamadı: " + (result.stderr or result.stdout).strip())
            except (OSError, subprocess.TimeoutExpired) as error:
                issues.append(f"Weka başlatılamadı: {error}")
        return issues

    @staticmethod
    def validate_setup():
        print("Kullanılan Python:", sys.executable)
        print("Python sürümü:", sys.version.split()[0], "| Deneylerin doğrulandığı sürüm: 3.12")
        issues = Main.check_project_files()
        if sys.version_info < (3, 12):
            issues.append("Python 3.12 veya daha yenisi gerekiyor. Doğrulanan sürüm: Python 3.12.")
        issues.extend(Main.check_python_packages())
        if (Main.ROOT / "src/settings.py").is_file():
            issues.extend(Main.check_raw_data())
        issues.extend(Main.check_java())
        issues.extend(Main.check_weka())
        if not issues:
            print("Gerekli kurulum kontrolleri geçti.")
            return True
        print("\nBaşlatılamadı. Düzeltilmesi gerekenler:")
        for issue in issues:
            print("-", issue)
        print("\nPython paketleri için proje klasöründe örnek kurulum:")
        print("  py -3.12 -m venv .venv")
        print('  ".venv\\Scripts\\python.exe" -m pip install -r requirements.txt')
        print("Python 3.12 kurulu değilse: https://www.python.org/downloads/windows/")
        print("Paket/veri/Weka hazırlığını otomatik yapmak için setup.cmd kullanabilirsiniz.")
        print("Sonra: run.cmd --doctor")
        return False

    @staticmethod
    def write_json(path, value):
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def save_notebook(notebook):
        import nbformat

        content = nbformat.writes(notebook)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=Main.NOTEBOOK.parent,
                prefix="." + Main.NOTEBOOK.name + ".", suffix=".tmp", delete=False,
            ) as stream:
                temporary = Path(stream.name)
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            for attempt in range(6):
                try:
                    os.replace(temporary, Main.NOTEBOOK)
                    return
                except PermissionError:
                    if attempt == 5:
                        raise
                    time.sleep(0.1 * 2 ** attempt)
        except PermissionError as error:
            recovery_dir = Main.NOTEBOOK.parent / ".cache" / "notebook_recovery"
            recovery_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=recovery_dir,
                prefix=Main.NOTEBOOK.stem + "-", suffix=".ipynb", delete=False,
            ) as stream:
                recovery = Path(stream.name)
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            raise PermissionError(
                "Notebook başka bir işlem tarafından kilitli. Hesaplanan çıktılar korundu: "
                + str(recovery) + ". Dosyayı kullanan işlemi kapatıp kurtarma kopyasını inceleyin."
            ) from error
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @staticmethod
    def run_cell(shell, cell):
        import nbformat
        from IPython.utils.capture import capture_output

        cell.outputs = []
        cell.execution_count = shell.execution_count
        with capture_output() as captured:
            result = shell.run_cell(cell.source, store_history=True)
        for name, content in (("stdout", captured.stdout), ("stderr", captured.stderr)):
            if content:
                cell.outputs.append(nbformat.v4.new_output("stream", name=name, text=content))
        for output in captured.outputs:
            cell.outputs.append(nbformat.v4.new_output(
                "display_data", data=output.data, metadata=output.metadata,
            ))
        error = result.error_before_exec or result.error_in_exec
        if error:
            cell.outputs.append(nbformat.v4.new_output(
                "error", ename=type(error).__name__, evalue=str(error),
                traceback=[str(error)],
            ))
            raise RuntimeError("Hücre çalışmadı: " + cell.metadata.get("stage", "Kod")) from error

    @staticmethod
    def execute_notebook():
        import nbformat
        from tools.notebook_shell import NotebookShell


        notebook = nbformat.read(Main.NOTEBOOK, as_version=4)
        pending = list(Main.NOTEBOOK.parent.glob("." + Main.NOTEBOOK.name + ".*.tmp"))
        legacy = Main.NOTEBOOK.with_suffix(".ipynb.tmp")
        if legacy.exists():
            pending.append(legacy)
        if pending:
            raise RuntimeError(
                "Önceki çalıştırmadan geçici notebook kaldı. Yeni çalıştırmadan önce "
                "asıl dosyayla karşılaştırın; korunmamış çıktılar olabilir: "
                + ", ".join(str(path) for path in pending)
            )
        shell = NotebookShell.instance()
        shell.reset(new_session=True)
        shell.execution_count = 1
        code_cells = []
        for cell in notebook.cells:
            if cell.cell_type == "code":
                code_cells.append(cell)
        for cell in code_cells:
            cell.outputs = []
            cell.execution_count = None
        started = time.monotonic()
        for cell in code_cells:
            print(cell.metadata.get("stage", "Kod"), flush=True)
            try:
                Main.run_cell(shell, cell)
            except (Exception, KeyboardInterrupt) as error:
                try:
                    Main.save_notebook(notebook)
                except Exception as save_error:
                    error.add_note("Notebook kaydedilirken ek hata: " + str(save_error))
                raise
            Main.save_notebook(notebook)
        return {
            "project": 1,
            "seconds": round(time.monotonic() - started, 2),
            "executed_code_cells": len(code_cells),
            "errors": 0,
        }

    @staticmethod
    def print_summary(output):
        import pandas as pd

        if not (output / "manifest.json").is_file():
            print("Bölüm 1 tamamlandı. Çıktılar notebook ve results klasöründedir.")
            return
        scores = pd.read_csv(output / "model_fold_scores.csv")
        summary = scores.groupby("model")[["AP", "ROC_AUC"]].agg(["mean", "std"])
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        print("\nModel karşılaştırması (ortalama / standart sapma)")
        print(summary.round(4).to_string())
        print("\nSeçilen model:", manifest["selected_model"])
        print("Sabit karar eşiği:", manifest["threshold"])
        comparison = output / "holdout_threshold_comparison.csv"
        if comparison.is_file():
            columns = ["policy", "threshold", "Recall", "Precision", "F1", "AP", "ROC_AUC"]
            print("\nAynı son testte eşik karşılaştırması (oranlar 0–1):")
            print(pd.read_csv(comparison)[columns].round(4).to_string(index=False))
        print("Sonuçlar:", output)
        print("Aktarım klasörü:", Main.ROOT / "transfer")
        print("Çalıştırılmış defter:", Main.NOTEBOOK)

    @staticmethod
    def main():
        parser = argparse.ArgumentParser(description='Proje 1 defterini çevrimdışı çalıştıran konsol uygulaması.')
        mode = parser.add_mutually_exclusive_group()
        mode.add_argument("--doctor", action="store_true", help="Kurulumu ve girdileri kontrol et; eğitimi başlatma.")
        mode.add_argument("--setup", action="store_true", help="Sanal ortamı, paketleri, ham veriyi ve Weka'yı hazırla.")
        arguments = parser.parse_args()
        Main.configure_environment()
        if arguments.setup:
            from tools.setup_project import SetupProject
            return SetupProject.run()
        if not Main.validate_setup():
            return 2
        if arguments.doctor:
            print("Analiz başlatılmadı. Tam çalıştırma için run.cmd kullanın.")
            return 0
        output = Main.ROOT / "results"
        output.mkdir(exist_ok=True)
        from tools.sync_notebook import SyncNotebook
        changed = SyncNotebook.sync_notebook(Main.ROOT)
        if changed:
            print("Kaynak dosyalarından güncellenen tanımlar:", ", ".join(changed), flush=True)
        (output / "run_report.json").unlink(missing_ok=True)
        try:
            result = Main.execute_notebook()
            Main.print_summary(output)
            Main.write_json(output / "run_report.json", {
                "completed_utc": datetime.now(timezone.utc).isoformat(),
                "python": sys.version.split()[0],
                "python_executable": sys.executable,
                "execution_engine": "IPython in-process; no sockets",
                "mode": "offline",
                "projects": [result],
            })
            (output / "last_error.txt").unlink(missing_ok=True)
            print("Analiz tamamlandı.", flush=True)
            return 0
        except Exception:
            (output / "last_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            raise


if __name__ == "__main__":
    try:
        raise SystemExit(Main.main())
    except KeyboardInterrupt:
        print("İşlem iptal edildi.")
        raise SystemExit(130)
    except Exception as error:
        print("İşlem tamamlanamadı:", error)
        raise SystemExit(1)
