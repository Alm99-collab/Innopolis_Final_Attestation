"""Обучение встроенного комплекта моделей на демонстрационных данных (папка models).

Запуск из корня проекта: python scripts/train_models.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from planner import loading, paths, pipeline  # noqa: E402


def main():
    t0 = time.time()
    ds = loading.load_demo()
    b = pipeline.train_and_save(ds, paths.MODELS_DIR / "demo", train_text=True,
                                progress=lambda msg: print(f"[{time.time() - t0:6.1f} с] {msg}", flush=True))
    print("Готово:", b.folder)
    print("Модель риска:", b.meta["risk_model"], b.meta["risk_test"])
    print("Нейронная сеть:", b.meta["text_test"])


if __name__ == "__main__":
    main()
