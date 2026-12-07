"""Запуск приложения одной командой: python run.py

При первом запуске создаётся окружение Python и ставятся библиотеки из requirements.txt (несколько минут),
затем запускается Streamlit и открывается браузер. Повторные запуски занимают несколько секунд.
Окружение в Windows лежит в %LOCALAPPDATA%\\cnc-planner, в macOS и Linux в папке .venv проекта.

Ключи:
  --port 8501     порт (по умолчанию первый свободный начиная с 8501)
  --no-browser    не открывать браузер
  --no-venv       не создавать окружение, работать в текущем окружении Python
  --lan           открыть доступ с других компьютеров локальной сети (по умолчанию только с этого компьютера)
"""
import argparse
import hashlib
import os
import platform
import socket
import subprocess
import sys
import time
import urllib.request
import venv
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MIN_PY = (3, 11)
MAX_PY = (3, 14)


def venv_dir(windows=None, local=None):
    """Папка окружения. В Windows она вне проекта, в %LOCALAPPDATA%: в папке проекта путь к файлам PyTorch
    бывает длиннее 260 знаков, а папку в OneDrive синхронизация замедляет и блокирует. Хеш пути проекта
    разделяет окружения разных копий приложения."""
    windows = os.name == "nt" if windows is None else windows
    if not windows:
        return ROOT / ".venv"
    base = Path(local or os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    tag = hashlib.sha256(str(ROOT).lower().encode("utf-8")).hexdigest()[:8]
    return base / "cnc-planner" / f"venv-{tag}"


VENV = venv_dir()


def say(text):
    print(text, flush=True)


def venv_python():
    if os.name == "nt":
        return VENV / "Scripts" / "python.exe"
    return VENV / "bin" / "python"


def in_project_venv():
    try:
        return Path(sys.prefix).resolve() == VENV.resolve()
    except OSError:
        return False


def requirements_hash():
    return hashlib.sha256((ROOT / "requirements.txt").read_bytes()).hexdigest()[:16]


def check_python():
    v = sys.version_info[:2]
    if v < MIN_PY or v > MAX_PY:
        say(f"Нужен Python от {MIN_PY[0]}.{MIN_PY[1]} до {MAX_PY[0]}.{MAX_PY[1]}, сейчас {sys.version.split()[0]}.")
        say("Установите Python 3.12 с сайта https://www.python.org/downloads/ и запустите снова.")
        sys.exit(1)
    if sys.maxsize <= 2 ** 32:
        say("Нужен 64-разрядный Python. Установите 64-разрядную версию с сайта python.org.")
        sys.exit(1)
    if os.name == "nt" and platform.machine().upper() == "ARM64":
        # для Windows на ARM нет сборок pyarrow и torch; Python для x64 работает там через эмуляцию
        say("Для Windows на процессоре ARM нужен Python для x64: на python.org файл «Windows installer (64-bit)».")
        sys.exit(1)


def ensure_venv():
    """Создаёт окружение и ставит библиотеки, если их нет или изменился requirements.txt."""
    py = venv_python()
    marker = VENV / "requirements.sha"
    if not py.exists():
        say(f"Первый запуск, создаётся окружение в папке {VENV}")
        VENV.parent.mkdir(parents=True, exist_ok=True)
        venv.EnvBuilder(with_pip=True, clear=False).create(VENV)
    if not marker.exists() or marker.read_text(encoding="utf-8").strip() != requirements_hash():
        say("Установка библиотек из requirements.txt. Это займёт несколько минут, нужен интернет.")
        base = [str(py), "-m", "pip", "install", "--disable-pip-version-check"]
        subprocess.run(base + ["--upgrade", "pip"], check=False)
        r = subprocess.run(base + ["-r", str(ROOT / "requirements.txt")])
        if r.returncode != 0:
            say("Библиотеки не установились. Обычно причина в отсутствии интернета, в прокси организации или в "
                "нехватке места на диске, точный текст ошибки pip выведен выше. Устраните причину и запустите "
                "снова, уже скачанные библиотеки повторно не загружаются.")
            sys.exit(1)
        marker.write_text(requirements_hash(), encoding="utf-8")
    return py


def free_port(start):
    for port in range(start, start + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start


def wait_health(port, proc, timeout=120):
    url = f"http://127.0.0.1:{port}/_stcore/health"
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.read().strip() == b"ok":
                    return True
        except OSError:
            time.sleep(0.5)
    return False


def lan_address():
    """Адрес компьютера в локальной сети. Соединение UDP только выбирает сетевой интерфейс, пакеты не уходят."""
    found = []
    for target in ("192.168.0.1", "192.168.1.1", "10.0.0.1", "172.16.0.1", "8.8.8.8"):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect((target, 1))
                ip = s.getsockname()[0]
        except OSError:
            continue
        if ip and not ip.startswith("127.") and ip not in found:
            found.append(ip)
    try:
        found += [ip for ip in socket.gethostbyname_ex(socket.gethostname())[2]
                  if not ip.startswith("127.") and ip not in found]
    except OSError:
        pass
    private = [ip for ip in found if ip.startswith(("192.168.", "10.")) or
               (ip.startswith("172.") and 16 <= int(ip.split(".")[1]) <= 31)]
    return (private or found or [None])[0]


def serve(port, open_browser, lan=False):
    try:
        import streamlit  # noqa: F401
    except ImportError:
        say("Не установлена библиотека streamlit. Установите библиотеки командой pip install -r requirements.txt")
        sys.exit(1)
    port = free_port(port or 8501)
    cmd = [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"), "--server.port", str(port),
           "--server.headless", "true", "--browser.gatherUsageStats", "false"]
    ip = lan_address() if lan else None
    if lan:
        # адрес задан явно, чтобы Streamlit не запрашивал внешний IP-адрес у стороннего сервиса
        cmd += ["--browser.serverAddress", ip or "localhost"]
    else:
        cmd += ["--server.address", "127.0.0.1"]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env)
    url = f"http://localhost:{port}"
    try:
        if wait_health(port, proc):
            say(f"Приложение запущено, адрес {url}")
            if ip:
                say(f"С других компьютеров сети адрес http://{ip}:{port}")
            say("Для остановки закройте это окно или нажмите Ctrl+C.")
            if open_browser:
                webbrowser.open(url)
        else:
            say("Приложение не запустилось. Сообщения выше помогут найти причину.")
        proc.wait()
    except KeyboardInterrupt:
        say("Остановка")
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    return proc.returncode or 0


def main():
    ap = argparse.ArgumentParser(description="Прогноз отказов станков с ЧПУ")
    ap.add_argument("--port", type=int, default=0, help="порт, по умолчанию первый свободный начиная с 8501")
    ap.add_argument("--no-browser", action="store_true", help="не открывать браузер")
    ap.add_argument("--no-venv", action="store_true", help="работать в текущем окружении Python")
    ap.add_argument("--lan", action="store_true", help="открыть доступ с других компьютеров локальной сети")
    a = ap.parse_args()
    check_python()
    if not a.no_venv and not in_project_venv():
        py = ensure_venv()
        args = [str(py), str(Path(__file__).resolve()), "--no-venv"]
        if a.port:
            args += ["--port", str(a.port)]
        if a.no_browser:
            args.append("--no-browser")
        if a.lan:
            args.append("--lan")
        try:
            sys.exit(subprocess.call(args, cwd=str(ROOT)))
        except KeyboardInterrupt:
            sys.exit(0)
    sys.exit(serve(a.port, not a.no_browser, a.lan))


if __name__ == "__main__":
    main()
