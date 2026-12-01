# 3D MuJoCo MJX Track

This directory holds the standalone 3D GPU reinforcement-learning track for Evolution-1. It is intentionally decoupled from the 2D Pymunk core (`src/`, `scripts/`, `web/`):

- **No local mesh dumps or C ports:** Robot descriptions and meshes (Unitree Go1 via MuJoCo Menagerie) are fetched on demand by `mujoco_playground`, keeping git small.
- **GPU-native physics + PPO:** Instead of CPU-bound `SubprocVecEnv` rollouts, MJX and Brax compile thousands of parallel environments onto a single Colab T4/L4 GPU via XLA.

## Quickstart (Google Colab GPU)

1. Open [`notebooks/colab_mjx.ipynb`](../notebooks/colab_mjx.ipynb) in Google Colab and switch runtime to **GPU (T4 / L4)**.
2. Run the setup cell (`MUJOCO_GL=egl`, `pip install "jax[cuda12]==0.9.2" "flax<0.12.7" "playground==0.2.0" mujoco mujoco-mjx brax mediapy`).
3. Start with `SMOKE_ONLY = True` (`2_000_000` timesteps) to verify throughput, then set `SMOKE_ONLY = False` for full `Go1JoystickFlatTerrain` training.

## Local CPU Sanity Check

Verify the 3D quickstart structure and inspect available optional GPU packages on CPU without installing JAX or MuJoCo:

```bash
python mjx/smoke.py --check
```
