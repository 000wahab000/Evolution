"""Standalone CLI sanity check for the decoupled 3D MuJoCo MJX quickstart."""

import argparse
import importlib.util
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "colab_mjx.ipynb"
REQUIRED_TOKENS = ("MUJOCO_GL", "playground==0.2.0", "Go1JoystickFlatTerrain", "brax")
GPU_PACKAGES = ("jax", "mujoco", "mujoco.mjx", "mujoco_playground", "brax")


def check_notebook(notebook_path: Path | None = None) -> tuple[bool, str]:
    """Validate that colab_mjx.ipynb is readable nbformat JSON with required setup tokens."""
    notebook_path = NOTEBOOK_PATH if notebook_path is None else notebook_path
    if not notebook_path.exists():
        return False, f"Missing notebook: {notebook_path}"
    try:
        nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return False, f"Invalid JSON in {notebook_path}: {exc}"

    cells = nb.get("cells")
    if not isinstance(cells, list) or not cells:
        return False, f"Notebook {notebook_path} has no cells"

    source_text = "\n".join(
        "".join(c.get("source", [])) if isinstance(c.get("source"), list) else str(c.get("source", ""))
        for c in cells
    )
    missing = [tok for tok in REQUIRED_TOKENS if tok not in source_text]
    if missing:
        return False, f"Notebook {notebook_path} missing required setup tokens: {', '.join(missing)}"
    return True, f"Notebook OK ({len(cells)} cells)"


def _find_module_safe(name: str) -> bool:
    """Return True if a module (including dotted submodules) can be found without raising."""
    top = name.split(".", 1)[0]
    if importlib.util.find_spec(top) is None:
        return False
    return importlib.util.find_spec(name) is not None


def installed_gpu_packages() -> dict[str, bool]:
    """Return availability of optional 3D GPU/MJX packages without importing them."""
    return {pkg: _find_module_safe(pkg) for pkg in GPU_PACKAGES}


def run_live_smoke() -> int:
    """Import MJX/Playground stack and run one Go1JoystickFlatTerrain reset/step smoke."""
    pkgs = installed_gpu_packages()
    missing = [name for name, present in pkgs.items() if not present]
    if missing:
        print(
            "Missing optional 3D GPU dependencies: "
            + ", ".join(missing)
            + '\nInstall on a Colab GPU runtime with: pip install "playground==0.2.0" mujoco mujoco-mjx brax'
        )
        return 1

    import jax
    import jax.numpy as jnp
    from mujoco_playground import registry

    env = registry.load("Go1JoystickFlatTerrain")
    state = env.reset(jax.random.PRNGKey(0))
    obs_shape = state.obs.shape if hasattr(state.obs, "shape") else {k: v.shape for k, v in state.obs.items()}
    next_state = env.step(state, jnp.zeros(env.action_size))
    print("Go1JoystickFlatTerrain ready; obs shape:", obs_shape, "| reward:", float(next_state.reward))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the standalone 3D MJX quickstart track.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Run CPU-safe structure and package check (default).")
    mode.add_argument("--live", action="store_true", help="Import JAX/MJX/Playground and run a live env reset smoke.")
    args = parser.parse_args(argv)

    ok, msg = check_notebook()
    print(msg)
    if not ok:
        return 1

    if args.live:
        return run_live_smoke()

    pkgs = installed_gpu_packages()
    present = [k for k, v in pkgs.items() if v]
    print("Optional GPU packages installed:", ", ".join(present) if present else "none (CPU-only checkout OK)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
