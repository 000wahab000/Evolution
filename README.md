# Evolution-1

A 2D physics lab where creatures learn to walk through evolution, not backprop.

No reinforcement learning frameworks in the 2D core path. No PyTorch Lightning. No 40-package dependency hell. Just a genetic algorithm, a tiny neural net, and Pymunk doing all the heavy lifting (with a separate standalone GPU MuJoCo MJX track in `mjx/` and `notebooks/colab_mjx.ipynb` for 3D RL experiments).

![Quadruped walking demo](docs/media/walking.gif)

---

## What this actually is

A quadruped creature (torso + 4 legs, all Pymunk rigid bodies) gets a small neural network brain - 15 inputs, one hidden layer of 16 neurons, 4 motor outputs. That's 324 parameters total. No gradients. No loss functions.

Each generation, the top 5 performers survive. The rest of the population is bred from crossovers between survivors, then mutated. Repeat. After enough generations the creature figures out how to walk forward without falling over - entirely from scratch, with no demonstration data.

The training signal is dead simple: **go right, don't fall**.

**Learning the codebase?** Start with [docs/LEARNING.md](docs/LEARNING.md): one module per layer (NumPy brain, physics, reward, evolution, parallelism, web, 3D, deploy), with study links and questions to check you can explain each part.

### How the state space works

The 15 network inputs at each timestep:

| Input | What it is |
| --- | --- |
| `torso_angle` | Body tilt |
| `torso_angular_velocity` | How fast it's rotating |
| `torso_velocity_x/y` | Forward/vertical speed |
| `torso_height` | How far off the ground |
| `leg[0..3].angle` | Each leg's angle relative to torso |
| `leg[0..3].angular_velocity` | Each leg's rotation speed |
| `cpg_sin, cpg_cos` | Central Pattern Generator clock (30-step rhythm signal) |

With `knees=True` (research runs only) there are 8 more inputs (per knee: shin angle relative to the thigh, shin angular velocity x 0.1) and 4 more outputs (the knee motors), so the network is 23→16→8.

The CPG is a precomputed sine/cosine table that gives the network a sense of rhythmic timing - it can phase-lock its gait to it. Without it, the creature tends to spam all motors at max speed and goes nowhere.

### Evolution loop

```
evaluate all N genomes (parallel, one rollout per core)
    ↓
rank by cumulative reward
    ↓
keep top 5 (elite carry-through)
    ↓
fill population:
  15% chance  → mutate one elite
  85% chance  → crossover two elites, then mutate result
    ↓
repeat
```

Mutation: per-parameter random mask (rate 0.15) with Gaussian noise (scale 0.35). Crossover: uniform parameter-level mixing (50/50 per weight from each parent).

---

## Research track: Evolving Virtual Creatures

This repo is also applying ideas from Karl Sims' "Evolving Virtual Creatures" (1994), one idea per PR. Each step is documented in `docs/evolving-virtual-creatures/NN-step/` with a plan, abstract and results; the roadmap is in [docs/evolving-virtual-creatures/README.md](docs/evolving-virtual-creatures/README.md).

**Step 1, knees (exp3, done).** Optional thigh+shin legs with powered one-way knees: 23 inputs, 8 outputs, 520 weights.
- Result: straight 394 px IQM vs knees 160 px on held-out test courses; the knees fell on 100/100 test episodes vs 17/100.
- The cause was traced to a geometric fall rule plus a leaking soft knee limit.
- Details: [01-knees/results.md](docs/evolving-virtual-creatures/01-knees/results.md) and the blog draft [docs/blog/01-knees-part-1.v2.md](docs/blog/01-knees-part-1.v2.md).

**Step 2, knees v2 (in progress).**
- `fall_rule="penalty"` (-2 per step with the torso on the ground, instead of death), knee limits enforced in code, and a Spot-inspired `knees="spot"` variant.
- Opt-in `guards`: hip clamp, a physics sanity cutoff (those episodes are marked `invalid`), and a progress-based stuck rule.
- exp4 is planned (`experiments/exp4_knees_v2.json`).

Every code change in steps 1 and 2 is listed in [knees-changes.md](docs/evolving-virtual-creatures/knees-changes.md). Session logs are in [docs/log/](docs/log/).

---

## The terrain

Flat ground from spawn (x=400) to x=600. Then, as `legacy_course()` in `src/terrain.py` builds it (the default, kept bug-for-bug so old models and replays still match):
- **Uphill** from x=600 to x=1600 (40px rise over 1000px)
- A 40px drop at x=1600, then a **second uphill** to x=2600 (meant to be a downhill: the second segment reuses the uphill's formula)
- Another 40px drop at x=2600 back to the flat ground, which ends at x=3000

There's no goal check in the env: an episode ends after 600 steps, a fall, or getting stuck. The best walker currently reaches about x=900, partway up the first hill.

`fixed_course()` is the intended course with a real downhill. Experiments use `random_course()`: seeded piecewise-linear courses (train/control slopes up to 4%, test slopes 5-8%).

---

## 3D view

The physics is still 2D. The dashboard draws it in 3D with [Three.js](https://threejs.org/) (0.160.1 from jsDelivr, no build step): torso and leg boxes, the terrain extruded into a strip with distance ticks every 100 px, and a follow camera. The legs are spread across depth so the pairs read as a quadruped. If WebGL is unavailable it falls back to the 2D canvas, and the 3D/2D button switches between them.

What it plays is a **recorded replay**, not a live simulation. The physics is chaotic: a 1e-6 difference in the network's forward pass (different CPU or BLAS kernel) makes the same brain walk differently, so a server can't be trusted to reproduce a walk you checked locally. `scripts/record_replay.py` runs one episode per dashboard model (`best`, `universal`, `random` with a fixed seed) and writes `web/static/replays/<model>.json` (about 76 KB each). Visitors download that file once and the browser plays it back, so the server does no simulation per viewer. Re-run the script after training and commit the output.

When training is enabled (`TRAINING_ENABLED=1`, the local default), a **Live (server)** button also streams the episode from `/api/stream/sim`. The public demo never opens that stream.

---

## MuJoCo MJX track (standalone 3D GPU)

For 3D quadruped RL, Evolution-1 keeps a standalone **MuJoCo MJX / Playground** quickstart beside the 2D core (`mjx/` + `notebooks/colab_mjx.ipynb`), completely decoupled from `src/` and `web/`:

- **Zero local mesh dumps or C ports:** Robot assets (`Go1JoystickFlatTerrain` via MuJoCo Menagerie) are fetched on demand inside Google Colab rather than tracked in git.
- **GPU-native physics + PPO:** Instead of CPU-bound `SubprocVecEnv` rollouts, MJX and Brax compile parallel rollouts directly onto a Colab GPU (`T4`/`L4`).

See [`mjx/README.md`](mjx/README.md) and [`notebooks/colab_mjx.ipynb`](notebooks/colab_mjx.ipynb), or run the CPU-safe check locally:

```bash
python mjx/smoke.py --check
```

---

## Quick start

```bash
pip install -r requirements.txt   # server + training (flask, gunicorn, numpy, pymunk)
pip install pygame matplotlib     # optional: local pygame viewer and plots (or: pip install -e .[viz])
```

**Run the best saved model:**
```bash
python main.py --render
```

**Train from scratch:**
```bash
python main.py --train --gens 100 --pop 50 --workers 4
```

**Web dashboard** (3D replay view, start/pause/tune training from the browser):
```bash
python app.py
# open http://localhost:8000
```

**Refresh the dashboard replays** after training (writes `web/static/replays/*.json`, commit them):
```bash
python scripts/record_replay.py
```

**Plot training history:**
```bash
python scripts/plot_logs.py
python scripts/plot_logs.py --live  # tails an active run
```

**Research experiments** (laptop-only extras: scipy, cma, matplotlib):
```bash
pip install -e .[research]
python scripts/run_experiment.py experiments/smoke.json --workers 2   # about 2 minutes
python scripts/analyze.py results/smoke                               # stats, F1-F10, REPORT.md
python scripts/run_experiment.py experiments/exp1_cpg.json --workers 6  # overnight: 120 runs
python scripts/verify_results.py results/exp1_cpg                     # before publishing to git
python scripts/export_dashboard.py results/exp1_cpg                   # dashboard Experiments tab
```
Each run writes `results/<exp>/<variant>/seed_<n>/` and is skipped once it has `DONE`, so an interrupted experiment resumes where it stopped. Hypotheses and the analysis plan are pre-registered in `experiments/HYPOTHESES.md`; tag it before the first full run.

**Training on GitHub Actions** (`.github/workflows/experiment.yml`):
- Push a branch named `experiment/<config-name>` and it runs `experiments/<config-name>.json` as one job per (variant, seed). `workflow_dispatch` works once the file is on the default branch.
- A collect job merges the runs, verifies and analyzes them (`--no-replay`), and uploads the artifact `results-<name>`.
- Download it with `gh run download <id> -n results-<name> -D results/<name>`.
- Champions trained on Linux CI can replay differently on Windows or macOS (chaotic physics), so run replays on the same platform.

**Docker:**
```bash
docker compose up --build
```

---

## Deploy (Render)

Runs as a Render web service straight from the `Dockerfile` (runtime: Docker, free plan). Render sets `PORT` and gunicorn binds to it.

| Env var | What it does |
| --- | --- |
| `TRAINING_ENABLED` | `0` = watch-only public demo (start button is off, `/api/training/start` returns 403). `1` (default) lets you train from the dashboard. |
| `TRAINING_WORKERS` | Process count for training. Default 4, use `1` on the free tier. |

Free tier heads-up: it sleeps after ~15 min idle (~1 min cold start), and there's no persistent disk, so anything trained on the server resets on every deploy. The committed `data/models/` and `data/logs/` are what the demo shows.

---

## Stack

| Piece | Why |
| --- | --- |
| **Pymunk** | 2D rigid body physics - fast, no GPU needed |
| **MuJoCo MJX + Brax** (Colab GPU track) | Standalone 3D RL quickstart (`mjx/`, `notebooks/colab_mjx.ipynb`) running parallel rollouts on GPU without blocking CPU 2D installs |
| **NumPy** | The brain is 324 weights: two matmuls + `tanh`, plus crossover/mutation on plain arrays. No deep learning framework needed |
| **Flask + SSE** | Real-time browser streaming without WebSockets |
| **Python multiprocessing** | Parallel rollout evaluation across CPU cores |
| **Matplotlib** | Training curve visualization |

No Ray. No Stable-Baselines. No CUDA required.

---

## Fitness modes

The `--fitness-mode` flag changes what penalties get applied during rollout:

| Mode | What it does |
| --- | --- |
| `baseline` | Reward = forward displacement only |
| `tilt_penalized` | Also penalizes body angle deviation |
| `energy_penalized` | Also penalizes total motor effort |
| `ground_termination` | Episode ends immediately on torso contact |
| `all_penalties` | Tilt + energy penalties combined |

Research runs also take `fall_rule` (`touch` default / `penalty`) and `guards` in `RunConfig`; see `src/research/config.py`.

---

## Project layout

```
main.py            - Command-line training (python main.py --train)
app.py             - Flask web dashboard; this is what Render runs
src/
  environment.py   - Pymunk physics world, creature construction, reward logic
  evolution.py     - Population class, crossover, mutation, rollout dispatch
  model.py         - CreatureBrain (15→16→4 tanh network, or 23→16→8 with knees)
  terrain.py       - Course builders (legacy, fixed, seeded random)
  gym_env.py       - Gymnasium wrapper (Evolution1-Quadruped-v0, optional [gym] extra)
  research/        - Seeded experiments: optimizers, evaluation, stats, figures
data/models/       - Saved checkpoints (best_model.npz, top_0..4.npz)
data/logs/         - history.csv (tracked, drives the chart); evolution.log (local only)
web/templates/     - Dashboard HTML
web/static/replays/ - Recorded episodes the dashboard plays back (scripts/record_replay.py)
experiments/       - Experiment configs and pre-registered hypotheses
notebooks/         - playground.ipynb, colab_optimizers.ipynb, colab_mjx.ipynb
mjx/               - Standalone 3D MuJoCo MJX quickstart (README.md, smoke.py)
scripts/           - record_replay.py, run_experiment.py, analyze.py, plot_logs.py, ...
docs/              - Study guide (LEARNING.md), strategy, plans, research notes, media
tests/             - pytest suite
docs/evolving-virtual-creatures/ - Sims-paper track: roadmap, per-step docs, knees-changes.md
docs/blog/         - Blog drafts and images
docs/log/          - Session logs
.github/workflows/experiment.yml - Experiments on GitHub Actions
Dockerfile, compose.yaml - Container build (Render) and local docker compose
```

---

## Roadmap

| Version | Status | What |
| --- | --- | --- |
| v1 - Straight-line walking | Done | Pymunk physics, CPG timing, GA baseline |
| v2 - Multi-core + web dashboard | Done | Parallel rollouts, SSE browser streaming, Docker |
| v3 - Procedural terrain | In progress | Continuously linked slope segments with progressive difficulty |
| Sims-paper track (knees, contact sensors, multi-course scoring, ...) | In progress | see docs/evolving-virtual-creatures/README.md |
| MuJoCo MJX 3D track | Active | Standalone GPU Colab quickstart (`mjx/`, `notebooks/colab_mjx.ipynb`) |
| v4 - Horse + rider | Planned | Extended morphology, rider balance constraints |
| v5 - Vision | Planned | Directional sensors for the rider |
| v6 - Multi-agent battles | Planned | Competitive co-evolution, combat physics |

---

## Why not just use CPU RL?

Standard RL (PPO, SAC, etc.) works, and we previously built a CPU Stable-Baselines3 PPO comparison harness (`ppo-baseline` branch / `archive/ppo-baseline` tag). Running 15M steps of CPU Pymunk + PyTorch took ~6+ hours per seed on free 2-vCPU Colab, so the CPU PPO track is archived in git history rather than kept on the active branch.

On the active branch, the 2D core focuses on zero-overhead NumPy evolutionary optimizers on CPU laptops, while 3D RL experiments move to [`notebooks/colab_mjx.ipynb`](notebooks/colab_mjx.ipynb) where MuJoCo MJX + Brax compile thousands of parallel quadrupeds onto a single Colab GPU.

The 2D network is deliberately tiny (324 params without knees, 520 with knees) — enough to study the gait and fitness landscape directly with zero deep-learning framework overhead.

---

## License

MIT

