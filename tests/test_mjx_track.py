"""CPU-safe structural and decoupling checks for the 3D MuJoCo MJX quickstart track."""

import ast
import importlib.util
import json
import sys
import types
from pathlib import Path

from mjx import smoke

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_legacy_mujoco_directory_removed():
    assert not (REPO_ROOT / "mujoco").exists()


def test_mjx_smoke_check_runs_on_cpu():
    assert smoke.main(["--check"]) == 0


def test_mjx_check_notebook_validation_failures(tmp_path, monkeypatch):
    missing = tmp_path / "missing.ipynb"
    ok, _ = smoke.check_notebook(missing)
    assert not ok

    bad_json = tmp_path / "bad.ipynb"
    bad_json.write_text("{not json", encoding="utf-8")
    assert not smoke.check_notebook(bad_json)[0]

    empty_cells = tmp_path / "empty.ipynb"
    empty_cells.write_text(json.dumps({"cells": []}), encoding="utf-8")
    assert not smoke.check_notebook(empty_cells)[0]

    incomplete = tmp_path / "incomplete.ipynb"
    incomplete.write_text(json.dumps({"cells": [{"source": ["MUJOCO_GL"]}]}), encoding="utf-8")
    ok, msg = smoke.check_notebook(incomplete)
    assert not ok and "Go1JoystickFlatTerrain" in msg

    monkeypatch.setattr(smoke, "NOTEBOOK_PATH", incomplete)
    assert smoke.main(["--check"]) == 1


def test_mjx_smoke_live_fails_gracefully_when_gpu_deps_missing(monkeypatch, capsys):
    def _fake_find_spec(name, package=None):
        if name.split(".")[0] == "mujoco" or name in smoke.GPU_PACKAGES:
            return None
        return importlib.machinery.ModuleSpec(name, None)

    monkeypatch.setattr(importlib.util, "find_spec", _fake_find_spec)
    rc = smoke.main(["--live"])
    captured = capsys.readouterr()
    assert rc == 1
    assert "Missing optional 3D GPU dependencies" in captured.out
    assert "mujoco.mjx" in captured.out
    assert "playground==0.2.0" in captured.out


def test_mjx_smoke_live_handles_dict_observations(monkeypatch, capsys):
    monkeypatch.setattr(smoke, "installed_gpu_packages", lambda: {p: True for p in smoke.GPU_PACKAGES})

    class _FakeArr:
        def __init__(self, shape):
            self.shape = shape

    class _FakeState:
        def __init__(self):
            self.obs = {"state": _FakeArr((48,)), "privileged_state": _FakeArr((96,))}
            self.reward = 1.25

    class _FakeEnv:
        action_size = 12

        def reset(self, key):
            return _FakeState()

        def step(self, state, action):
            assert action.shape == (12,)
            return state

    fake_jax = types.ModuleType("jax")
    fake_jax.random = types.SimpleNamespace(PRNGKey=lambda seed: seed)
    fake_jnp = types.ModuleType("jax.numpy")
    fake_jnp.zeros = lambda n: _FakeArr((n,))
    fake_jax.numpy = fake_jnp
    fake_pg = types.ModuleType("mujoco_playground")
    fake_pg.registry = types.SimpleNamespace(load=lambda name: _FakeEnv())

    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", fake_jnp)
    monkeypatch.setitem(sys.modules, "mujoco_playground", fake_pg)

    assert smoke.run_live_smoke() == 0
    out = capsys.readouterr().out
    assert "Go1JoystickFlatTerrain ready" in out
    assert "privileged_state" in out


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
