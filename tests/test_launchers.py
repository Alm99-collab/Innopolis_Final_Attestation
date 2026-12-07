"""Запуск: зависимости с точными версиями, файлы запуска для Windows, macOS и Linux, старт сервера."""
import os
import re
import signal
import socket
import stat
import subprocess
import sys
import time
import urllib.request

import pytest

from conftest import ROOT


def test_requirements_pinned():
    lines = [ln.split("#")[0].strip() for ln in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()]
    lines = [ln for ln in lines if ln]
    assert len(lines) >= 10
    for ln in lines:
        assert re.match(r"^[A-Za-z0-9_.\-]+==[0-9][0-9A-Za-z.]*(\s*;.+)?$", ln), ln


def test_windows_launcher():
    data = (ROOT / "start_windows.bat").read_bytes()
    assert not data.startswith(b"\xef\xbb\xbf")
    assert b"\n" not in data.replace(b"\r\n", b"")
    assert b"run.py" in data
    data.decode("utf-8")


@pytest.mark.skipif(os.name == "nt", reason="права на выполнение проверяются в macOS и Linux")
def test_unix_launchers():
    for name in ("start_macos.command", "start_linux.sh", "run.py"):
        f = ROOT / name
        assert f.stat().st_mode & stat.S_IXUSR, name
        assert b"\r\n" not in f.read_bytes(), name


def test_run_help():
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--help"], capture_output=True, text=True,
                       encoding="utf-8", timeout=60)
    assert r.returncode == 0 and "--port" in r.stdout


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_server_starts():
    port = free_port()
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    proc = subprocess.Popen([sys.executable, str(ROOT / "run.py"), "--no-venv", "--no-browser", "--port", str(port)],
                            cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)
    try:
        ok = False
        for _ in range(120):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2) as r:
                    ok = r.read().strip() == b"ok"
                    break
            except OSError:
                time.sleep(0.5)
        assert ok, "сервер не ответил"
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=10) as r:
            assert r.status == 200
    finally:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
        else:
            os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=30)


def _run_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_launcher", ROOT / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_venv_location():
    run = _run_module()
    assert run.venv_dir(windows=False) == ROOT / ".venv"
    win = run.venv_dir(windows=True, local=str(ROOT.parent / "LocalAppData"))
    assert win.parent.name == "cnc-planner" and win.name.startswith("venv-") and ROOT not in win.parents


def test_launchers_agree_on_python_versions():
    run = _run_module()
    top = f"{run.MAX_PY[0]}.{run.MAX_PY[1]}"
    nxt = f"{run.MAX_PY[0]}.{run.MAX_PY[1] + 1}"
    for name in ("start_windows.bat", "start_macos.command", "start_linux.sh", "requirements.txt", "README.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert top in text and nxt not in text, name
