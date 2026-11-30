from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import Request, urlopen

from main import Main
from src.settings import Settings


class SetupProject:
    PYTHON_URL = "https://www.python.org/downloads/release/python-31210/"
    JAVA_URL = "https://adoptium.net/temurin/releases/?version=17&os=windows&arch=x64"

    @staticmethod
    def ensure_environment():
        directory = Main.ROOT / ".venv"
        python = directory / "Scripts/python.exe"
        if python.is_file():
            result = subprocess.run([str(python), "-c", "import sys; sys.exit(0 if sys.version_info >= (3, 12) else 2)"],
                                    capture_output=True, text=True, timeout=20)
            if result.returncode:
                raise RuntimeError("Mevcut .venv kullanılamıyor. Python 3.12 veya daha yeni bir sürümle sanal ortamı yeniden oluşturun.")
            print("Mevcut .venv kullanılacak.", flush=True)
        else:
            print("Proje için .venv oluşturuluyor...", flush=True)
            subprocess.run([sys.executable, "-m", "venv", str(directory)], check=True)
        if not python.is_file():
            raise RuntimeError("Sanal ortamın Python dosyası oluşmadı. Standart Python kurulumunda venv ve pip bulunmalı.")
        return python

    @staticmethod
    def install_packages(python):
        print("Python paketleri hazırlanıyor; ilk kurulum biraz sürebilir...", flush=True)
        subprocess.run([str(python), "-m", "ensurepip", "--upgrade"], check=True)
        subprocess.run([str(python), "-m", "pip", "install", "--disable-pip-version-check",
                        "--only-binary=:all:", "-r", str(Main.ROOT / "requirements.txt")], check=True)

    @staticmethod
    def download(url, destination, digest):
        destination = Path(destination)
        if destination.is_file() and Main.matches_sha256(destination, digest):
            print(destination.name + " hazır; tekrar indirilmiyor.", flush=True)
            return destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".part")
        print("İndiriliyor: " + destination.name, flush=True)
        try:
            request = Request(url, headers={"User-Agent": "BIL545-Project1/1.0"})
            with urlopen(request, timeout=90) as response, temporary.open("wb") as output:
                shutil.copyfileobj(response, output)
            if not Main.matches_sha256(temporary, digest):
                raise RuntimeError(destination.name + " SHA256 doğrulamasını geçemedi. Dosya kullanıma alınmadı.")
            temporary.replace(destination)
        except (OSError, ValueError) as error:
            raise RuntimeError(f"{destination.name} indirilemedi. İnternet bağlantısını kontrol edip setup.cmd'yi yeniden çalıştırın. Kaynak: {url}. Ayrıntı: {error}") from error
        finally:
            temporary.unlink(missing_ok=True)
        return destination

    @staticmethod
    def prepare_inputs():
        SetupProject.download(Main.DATA_URL, Main.ROOT / "data" / Settings.RAW_FILE, Settings.RAW_SHA256)
        for name, (url, digest) in Main.WEKA_FILES.items():
            SetupProject.download(url, Main.ROOT / "runtime/weka" / name, digest)

    @staticmethod
    def run():
        print("Proje kurulumu başlatılıyor. Model eğitimi yapılmayacak.", flush=True)
        if sys.version_info < (3, 12):
            print("Python 3.12 veya daha yenisi gerekli. Doğrulanan sürüm: 3.12.")
            print("Kurulum: " + SetupProject.PYTHON_URL)
            return 2
        issues = Main.check_project_files()
        if issues:
            print("\n".join(issues))
            return 2
        java_issues = Main.check_java()
        if java_issues:
            print("\n".join(java_issues))
            print("Java 17 Windows x64 kurulumunu tamamlayın; PATH'e ekleme seçeneği açık kalsın.")
            print("İndirme: " + SetupProject.JAVA_URL)
            print("Kurulumdan sonra bu pencereyi kapatıp setup.cmd'yi yeniden açın.")
            return 2
        try:
            python = SetupProject.ensure_environment()
            SetupProject.install_packages(python)
            SetupProject.prepare_inputs()
            print("Son kurulum kontrolü yapılıyor...", flush=True)
            checked = subprocess.run([str(python), "-u", str(Main.ROOT / "main.py"), "--doctor"])
            if checked.returncode:
                print("Kurulum kontrolü geçmedi. Yukarıdaki eksikleri giderip setup.cmd'yi tekrar çalıştırın.")
                return checked.returncode
        except subprocess.CalledProcessError as error:
            print("Python ortamı veya paketler hazırlanamadı; analiz başlatılmadı.")
            print("Yukarıdaki kurulum hatasını kontrol edin. İnternet erişimi ve requirements.txt sürümleri gerekli.")
            print("Windows'ta uzun dosya yolu/Errno 2 hatasında ZIP'i C:\\BIL545 gibi kısa bir klasöre yeniden ayıklayıp setup.cmd'yi çalıştırın.")
            print("Başka Python sürümünde paket bulunamazsa doğrulanan Python 3.12 ile deneyin: " + SetupProject.PYTHON_URL)
            print("Kurulum komutunun çıkış kodu:", error.returncode)
            return 1
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            print("Kurulum tamamlanamadı:", error)
            return 1
        print("Kurulum tamamlandı. Model eğitimi yapılmadı.")
        print("Analizi başlatmak için run.cmd dosyasını açın.")
        return 0
