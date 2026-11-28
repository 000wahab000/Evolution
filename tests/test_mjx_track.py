"""CPU-safe structural and decoupling checks for the 3D MuJoCo MJX quickstart track."""

import ast
import importlib.util
from pathlib import Path

from mjx import smoke

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_legacy_mujoco_directory_removed():
    assert not (REPO_ROOT / "mujoco").exists()


def test_mjx_smoke_check_runs_on_cpu():
    assert smoke.main(["--check"]) == 0


def test_mjx_smoke_live_fails_gracefully_when_gpu_deps_missing(monkeypatch, capsys):
    real_find_spec = importlib.util.find_spec

    def _fake_find_spec(name, package=None):
        if name in smoke.GPU_PACKAGES:
            return None
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", _fake_find_spec)
    rc = smoke.main(["--live"])
    captured = capsys.readouterr()
    assert rc == 1
    assert "Missing optional 3D GPU dependencies" in captured.out
    assert "playground==0.2.0" in captured.out


def test_mjx_track_has_no_2d_core_imports():
    py_files = list((REPO_ROOT / "mjx").glob("*.py"))
    assert py_files
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("src", "web", "main", "app"))
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("src", "web", "main", "app"))
