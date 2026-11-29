import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback


class Main:
    ROOT = Path(__file__).resolve().parent

    sys.path.insert(0, str(ROOT))

    NOTEBOOK = ROOT / "BIL545_Project1_Diabetes.ipynb"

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
            stream.reconfigure(encoding="utf-8")

    @staticmethod
    def write_json(path, value):
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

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
        try:
            for cell in code_cells:
                print(cell.metadata.get("stage", "Kod"), flush=True)
                Main.run_cell(shell, cell)
                temporary = Main.NOTEBOOK.with_suffix(".ipynb.tmp")
                nbformat.write(notebook, temporary)
                temporary.replace(Main.NOTEBOOK)
        finally:
            temporary = Main.NOTEBOOK.with_suffix(".ipynb.tmp")
            nbformat.write(notebook, temporary)
            temporary.replace(Main.NOTEBOOK)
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
        print("Kullanıcı kararıyla sabit karar eşiği:", manifest["threshold"])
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
        arguments = parser.parse_args()
        Main.configure_environment()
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
                "python_executable": "runtime/python/python.exe",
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
