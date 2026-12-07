"""Общие данные для тестов: демонстрационный набор, подготовленные признаки, встроенные модели.

Тесты работают в отдельной временной рабочей папке и не трогают данные пользователя.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WORKSPACE = tempfile.mkdtemp(prefix="planner_tests_")
os.environ["PLANNER_WORKSPACE"] = WORKSPACE


def pytest_unconfigure(config):
    shutil.rmtree(WORKSPACE, ignore_errors=True)


@pytest.fixture(scope="session")
def demo():
    from planner import loading
    return loading.load_demo()


@pytest.fixture(scope="session")
def prep(demo):
    from planner import pipeline
    return pipeline.prepare(demo)


@pytest.fixture(scope="session")
def bundle():
    from planner import paths, registry
    return registry.load(paths.MODELS_DIR / "demo")
