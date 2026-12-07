"""Папки проекта и рабочая папка пользователя."""
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = ROOT / "data" / "demo"
DEMO_UPDATE_DIR = ROOT / "data" / "demo_update"
MODELS_DIR = ROOT / "models"          # модели, обученные на демонстрационных данных


def _writable(folder):
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=folder, delete=True):
            pass
        return True
    except OSError:
        return False


def workspace():
    """Рабочая папка: загруженные наборы данных, переобученные модели, настройки.
    По умолчанию папка workspace рядом с приложением, если туда нельзя писать, то в домашней папке."""
    env = os.environ.get("PLANNER_WORKSPACE")
    candidates = [Path(env)] if env else []
    candidates += [ROOT / "workspace", Path.home() / "cnc-maintenance-planner"]
    for c in candidates:
        if _writable(c):
            return c
    return Path(tempfile.gettempdir()) / "cnc-maintenance-planner"
