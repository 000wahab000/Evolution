---
title: Repo Restructure and 3D MJX Separation - Plan
type: refactor
date: 2026-11-29
topic: repo-restructure-mjx
artifact_contract: ce-unified-plan/v1
artifact_readiness: implementation-ready
product_contract_source: ce-brainstorm
execution: code
---

# Repo Restructure and 3D MJX Separation - Plan

## Goal Capsule

- **Objective:** Restructure Evolution-1 into cleanly bounded domains so the 2D Pymunk evolutionary lab stays lightweight and reproducible while 3D RL experiments run rapidly on GPU-native MuJoCo MJX.
- **Means:** Consolidate duplicated 2D GA loops inside `src/evolution.py` (KTD4), archive CPU SB3 PPO onto `ppo-baseline` and remove it from active code (KTD2), replace the 3D C port and binary meshes with a decoupled `mjx/` and `notebooks/colab_mjx.ipynb` GPU quickstart (KTD1, KTD3), and clean stale packaging, results, worktrees, and docs (KTD5, KTD6).
- **Authority Hierarchy:** `## Product Contract` owns requirements, scope, and acceptance behavior; `## Planning Contract` owns technical mechanisms within those constraints; `## Implementation Units` trace directly to both without overriding either.
- **Execution Profile & Tail Ownership:** Standard code execution (`ce-work`) in dependency order (`U1` -> `U2`/`U3` -> `U4` -> `U5`); implementation owns local verification gates while remote branch pushes stay user-confirmed.
- **Stop Conditions:** Stop if archiving `ppo-baseline` risks overwriting uncommitted work on any branch, if 2D determinism (`tests/test_determinism.py`) or `clamp_knees()` physics changes, or if any worktree outside OS-cleaned ancestor temp checkouts holds unarchived user changes before pruning.

---

## Product Contract

### Summary

This plan executes the full brainstorm scope by organizing Evolution-1 around two decoupled tracks inside one repository: a consolidated 2D Pymunk evolutionary core and Flask/Three.js showcase alongside a slim GPU MuJoCo MJX / Playground quickstart in `mjx/` and `notebooks/colab_mjx.ipynb`. CPU SB3 PPO is preserved on the `ppo-baseline` archive ref before removing active RL scaffolding, the `87.07 MB` mesh dump and C port are removed from tracking, lightweight `[gym]` stays optional on CPU, and incomplete PPO results plus redundant local worktrees are pruned.

### Problem Frame

Evolution-1 drifted from its lightweight 2D evolutionary lab identity (`docs/STRATEGY.md`, `README.md`) when three tracks accumulated on `feat/knees-v2`: the core 2D kneed walker (`src/`), stalled 15M-step CPU SB3 PPO (`src/rl/`, `experiments/exp6_ppo.json`), and an `87.07 MB` MuJoCo mesh dump with a separate C port (`mujoco/evolution/c/`). Meanwhile, `main.py` and `app.py` duplicate the 2D training loop, `src/evolution.py` and `src/research/optimizers.py` duplicate 5-elite GA logic, `results/exp6_ppo/` and `results/smoke_ppo/` hold partial PPO artifacts, and five local worktrees clutter the workspace.

### Key Decisions

- **Two clean sibling tracks in one repository** (session-settled: user-directed — chosen over a multi-repo split and over a unified 2D/3D experiment pipeline): keep 2D Pymunk GA-first as core and add a standalone 3D GPU MJX/Playground quickstart without forcing shared physics abstractions or separate GitHub repos. Governs R1, R6, R7.
- **Archive CPU SB3 PPO to `ppo-baseline` history and remove it from active code** (session-settled: user-directed — chosen over waiting for a Kaggle run or deleting history): commit and tag the verified resumable PPO state on `ppo-baseline` before removing `src/rl/`, `exp6_ppo`, `smoke_ppo`, `colab_ppo.ipynb`, and the `[rl]` extra from the active tree. Governs R4, R5.
- **Slim 3D MJX track without C port or binary meshes in git** (session-settled: user-directed — chosen over keeping the C+Python GA port and 87 MB STL/OBJ assets): fetch quadruped models at runtime via MuJoCo Playground / Menagerie in a GPU Colab quickstart and drop `mujoco/evolution/c/` plus local STL/OBJ dumps from git. Governs R6, R7, R8.
- **Deduplicate internal 2D training and GA loops without altering 2D physics:** consolidate shared 2D GA and training orchestration across CLI, web server, and research runner while leaving `src/environment.py` knee physics bit-identical for `exp1`-`exp5`. Governs R2, R3.
- **Clean up stale git worktrees, incomplete PPO results, and root clutter:** prune obsolete local worktrees after verification, remove incomplete `results/exp6_ppo/` and `results/smoke_ppo/` scratch folders, and leave `feat/knees-v2` clean and PR-ready against `main`. Governs R9, R10, R11.

### Requirements

**2D Core & Deduplication**

- R1. Keep the 2D Pymunk quadruped simulation, evolutionary optimizers (`GA`, `CMA-ES`, `OpenAI-ES`, `es_raw`, `random_search`), and seeded research pipeline (`scripts/run_experiment.py`, `scripts/analyze.py`, `scripts/verify_results.py`) as the primary supported track.
- R2. Consolidate the duplicated 2D training/checkpoint/history loop shared between `main.py` and `app.py` and reconcile the duplicate 5-elite GA logic between `src/evolution.py` and `src/research/optimizers.py` without changing seeded research RNG determinism or legacy CLI behavior.
- R3. Preserve the Flask/Three.js dashboard (`app.py`, `web/templates/index.html`, `web/static/replays/`) and existing `clamp_knees()` physics behavior unchanged for `exp1`-`exp5`.

**CPU PPO Retirement & Archive**

- R4. Preserve the `ppo-baseline` commit history (including the verified checkpoint-resumable `notebooks/colab_ppo.ipynb` and `src/rl/` state) under the `ppo-baseline` branch and `archive/ppo-baseline` tag before removing CPU PPO from the active branch.
- R5. Remove CPU SB3 PPO artifacts (`src/rl/`, `experiments/exp6_ppo.json`, `experiments/smoke_ppo.json`, `notebooks/colab_ppo.ipynb`, `docs/RL-BASELINE.md`, H12/H13 entries in `experiments/HYPOTHESES.md`, the `[rl]` dependency extra, PPO branches in `src/research/runner.py`, and PPO-only tests) from the active codebase.

**3D MuJoCo MJX Track**

- R6. Replace `mujoco/` (`87.07 MB` binary meshes, `mujoco/evolution/c/`, and legacy MuJoCo scripts) with a slim `mjx/` directory and `notebooks/colab_mjx.ipynb` GPU quickstart.
- R7. Configure the 3D MJX notebook for GPU Colab execution (`playground==0.2.0`, `mujoco`, `mujoco-mjx`, `brax`, `MUJOCO_GL=egl`, JAX CUDA) using Menagerie quadruped models fetched at runtime (`Go1JoystickFlatTerrain` via `mujoco_playground.registry` and `locomotion_params.brax_ppo_config`) rather than committed `.stl`, `.obj`, `.dll`, or `.exe` files.
- R8. Keep 3D MJX completely decoupled from 2D `src/`, `src/research/`, and `web/` so missing JAX GPU dependencies never block local 2D installation or `pytest` on CPU-only machines.

**Repo Hygiene, Docs & Worktrees**

- R9. Organize top-level directories following `.agents/AGENTS.md` (`src/`, `scripts/`, `notebooks/`, `mjx/`, `web/`, `tests/`, `docs/`, `data/`) with zero tracked virtualenvs, logs, or compiled binaries, keeping optional `[gym]` (`src/gym_env.py`) intact.
- R10. Remove untracked `results/exp6_ppo/` and `results/smoke_ppo/` directories and prune the four redundant local git worktrees once `ppo-baseline` is archived and clean status is verified.
- R11. Update `README.md`, `docs/STRATEGY.md`, `.agents/AGENTS.md`, `docs/evolving-virtual-creatures/README.md`, and stale MuJoCo/PPO references in `docs/LEARNING.md` to match the restructured two-track repository.

### Acceptance Examples

- AE1. Fresh 2D CPU test and web boot
  - **Covers:** R1, R2, R3, R5, R8, R9
  - **Given:** a local Python environment with 2D dependencies and no PyTorch, Stable-Baselines3, or GPU JAX installed
  - **When:** `pytest` and `ruff` run on the restructured active branch
  - **Then:** all 2D simulation, optimizer, research determinism/integrity, `[gym]`, API, and MJX structure tests pass with zero imports from removed CPU PPO or GPU-only JAX packages
- AE2. Historical PPO retrieval
  - **Covers:** R4, R5
  - **Given:** a developer who wants to inspect or re-run the retired CPU SB3 PPO baseline later
  - **When:** checking `ppo-baseline` branch or `archive/ppo-baseline` tag in git while inspecting the active branch
  - **Then:** the resumable `src/rl/` implementation, `notebooks/colab_ppo.ipynb`, `src/gym_env.py`, and `tests/test_rl_train.py` exist intact on the archive ref and CPU PPO files are absent from the active branch
- AE3. Lean repository footprint for 3D MJX
  - **Covers:** R6, R7, R8, R10
  - **Given:** the restructured active branch checked out on disk or cloned in Google Colab
  - **When:** inspecting `git ls-files`, local worktrees, `results/`, and `notebooks/colab_mjx.ipynb`
  - **Then:** zero `.stl`, `.obj`, `.exe`, `.dll`, `mujoco/`, or `.venv*` files are tracked, extra worktrees and aborted PPO result folders are gone, and `notebooks/colab_mjx.ipynb` configures `playground==0.2.0` / `mujoco-mjx` / `brax` on demand

### Success Criteria

- Tracked files drop `mujoco/` (`87.07 MB` meshes + C port) and CPU SB3 PPO artifacts cleanly while retaining `archive/ppo-baseline`, leaving `feat/knees-v2` as a clean single-branch PR diff.
- `pytest` passes 100% of active tests on CPU without skipping due to missing `torch`/`stable_baselines3` or failing on `mujoco` imports.
- `main.py`, `app.py`, `src/evolution.py`, and `src/research/optimizers.py` share single-source 5-elite GA and training-loop helpers with bit-identical research determinism.
- `README.md`, `docs/STRATEGY.md`, `.agents/AGENTS.md`, and `pyproject.toml` reflect one consistent two-track layout and dependency set.

### Scope Boundaries

**Deferred for later**

- Fixing the 2D `clamp_knees()` energy-injection glitch (`docs/log/2026-10-26.md`) and running `exp4_knees_v2` / `exp5_optimizers_knees`.
- Integrating 3D MJX training curves, stats, or 3D replays into `scripts/analyze.py` and the Flask/Three.js web dashboard.

**Outside this product's identity**

- Splitting Evolution-1 into separate GitHub repositories or publishing separate packages.
- Maintaining a native C port (`mujoco/evolution/c/`) or committing third-party 3D mesh assets inside git.
- Running multi-hour CPU-bound SB3 PPO training on free Colab.

### Dependencies & Assumptions

- Google Colab GPU runtimes (`T4`/`L4`) support the RSS 2025 JAX/MJX/Brax release (`playground==0.2.0`, `mujoco-mjx`, `brax`, JAX CUDA) and runtime Menagerie asset downloads without local CAD meshes.
- `results/exp3_knees/`, `results/pilot*`, `data/models/`, `data/logs/history.csv`, and `web/static/replays/` remain untouched on disk.
- No blocking open questions remain before implementation.

### Sources / Research

- Strategy and conventions: `docs/STRATEGY.md`, `README.md`, `.agents/AGENTS.md`, `pyproject.toml`
- 2D core, loops, and physics notes: `src/evolution.py`, `src/research/optimizers.py`, `src/research/runner.py`, `main.py`, `app.py`, `docs/log/2026-10-26.md`
- PPO retirement targets: `src/rl/`, `docs/RL-BASELINE.md`, `experiments/HYPOTHESES.md`, `experiments/exp6_ppo.json`, `experiments/smoke_ppo.json`, `notebooks/colab_ppo.ipynb`
- External ecosystem research (`/last30days` + PyPI `playground` check): `playground>=1.0` moved to MuJoCo Warp / Python >=3.12 / `rsl_rl`, whereas `playground==0.2.0` (`mujoco_playground.registry` + `locomotion_params.brax_ppo_config` + `brax.training.agents.ppo.train`) is the JAX/MJX/Brax release supporting `Go1JoystickFlatTerrain` on Colab GPUs

---

## Planning Contract

### Key Technical Decisions

- KTD1. **Top-level directory split (`mjx/` + `notebooks/colab_mjx.ipynb`):** Place the lightweight 3D guide (`mjx/README.md`) and CPU-safe smoke/entry script (`mjx/smoke.py`) in `mjx/` while putting the Colab GPU notebook in `notebooks/colab_mjx.ipynb` alongside `notebooks/colab_optimizers.ipynb` (session-settled: user-directed — chosen over nesting the notebook inside `mjx/` or splitting into a second repo). Governs R6, R7, R8, R9.
- KTD2. **Archive-first PPO retirement inside `Evolution-1-colab` (`ppo-baseline` + `archive/ppo-baseline`):** Because `Evolution-1-colab` holds `ppo-baseline` checked out, transfer and commit the verified resumable `src/rl/`, `notebooks/colab_ppo.ipynb`, `src/gym_env.py` (`energy` info fix), and `tests/test_rl_train.py` fixes directly inside `Evolution-1-colab` on `ppo-baseline` and create annotated tag `archive/ppo-baseline` before deleting CPU PPO files on `feat/knees-v2` (session-settled: user-directed — chosen over losing the resumable checkpoint fixes or leaving `src/rl/` in active branches). Governs R4, R5, R10.
- KTD3. **On-demand JAX/MJX/Brax Colab quickstart (`playground==0.2.0`):** Replace `mujoco/` completely with a standalone `playground==0.2.0` + `mujoco-mjx` + `brax` workflow targeting `Go1JoystickFlatTerrain` and `MUJOCO_GL=egl` installed at Colab runtime, keeping zero JAX/MuJoCo imports in `src/` or `tests/` hot paths (session-settled: user-directed — chosen over maintaining `mujoco/evolution/c/`, `87.07 MB` of local meshes, or Python >=3.12 Warp packages). Governs R6, R7, R8.
- KTD4. **Single-source 5-elite GA and generation trainer in `src/evolution.py`:** Extract the shared uniform 5-elite parent selection, 15% mutate-only probability, and 50/50 uniform per-element mask crossover helpers taking a caller-provided RNG adapter inside `src/evolution.py` so both `Population` (4 separate `float32` parameter tensors with legacy global RNG) and `GAOptimizer` (flat `float64` vector with `np.random.Generator`) share reproduction rules without changing seed determinism; extract a configurable generation trainer in `src/evolution.py` parameterized for `main.py` vs. `app.py` behavior (history truncate vs. append, generation index 0 vs. 1, best-model save policy, pause hook, dynamic `mutation_rate` getter) (session-settled: user-approved — chosen over adding a new `src/training.py` module or wrapper inheritance). Governs R1, R2, R3.
- KTD5. **Retain `[gym]` extra while keeping MJX Colab-only:** Keep `src/gym_env.py`, `tests/test_gym_env.py`, and the `[gym]` extra in `pyproject.toml`, remove both `[rl]` and `[mujoco]` extras from `pyproject.toml` so `requires-python = ">=3.9"` stays conflict-free, and document Colab MJX installation strictly inside `mjx/README.md` and `notebooks/colab_mjx.ipynb` (session-settled: user-approved — chosen over deleting `src/gym_env.py` or pinning incompatible `playground[rl]>=1.1` in `pyproject.toml`). Governs R1, R5, R8, R9.
- KTD6. **Complete PPO scratch and worktree cleanup:** Delete untracked `results/exp6_ppo/` and `results/smoke_ppo/` folders and remove all four extra local worktrees (`ev1-exp3` with ancestor/temp verification, `.claude/worktrees/*`, and `Evolution-1-colab`) after `archive/ppo-baseline` is verified safely in git history (session-settled: user-approved — chosen over preserving partial `results/exp6_ppo/ga/` seeds or extra checkouts). Governs R9, R10.

### High-Level Technical Design

```mermaid
flowchart TB
  Archive["U1: Commit ppo-baseline in worktree + tag archive/ppo-baseline"] --> StripPPO["U1: Remove src/rl, exp6_ppo, colab_ppo"]
  StripPPO --> Dedup2D["U2: Share 5-elite GA & train loop in src/evolution.py"]
  StripPPO --> Track3D["U3: Replace mujoco/ with mjx/ + notebooks/colab_mjx.ipynb"]
  Dedup2D --> Cleanup["U4: Remove [rl]/[mujoco] extras, results/exp6_ppo, worktrees"]
  Track3D --> Cleanup
  Cleanup --> Docs["U5: Refresh README, STRATEGY, AGENTS, LEARNING docs"]
```

Non-prescriptive design note: `U2` and `U3` touch disjoint directory trees (`src/`, `main.py`, `app.py` vs. `mjx/`, `notebooks/colab_mjx.ipynb`) after `U1` removes PPO references from `src/research/runner.py` and `tests/`. Keeping the 2D `Population` and `GAOptimizer` reproduction rules factored through an explicit RNG and tensor-vs-vector adapter preserves identical RNG call sequences so `tests/test_determinism.py` checksums stay bit-exact while `tests/test_training.py` and `tests/test_api.py` preserve their existing CLI and web semantics.

### Sequencing & Constraints

1. Execute `U1` first so the uncommitted checkpoint-resumable PPO fixes on `feat/knees-v2` are transferred and committed onto `ppo-baseline` inside `Evolution-1-colab` and tagged `archive/ppo-baseline` before any deletion runs on `feat/knees-v2`.
2. Execute `U2` and `U3` against a clean PPO-free codebase; both preserve `data/models/`, `web/static/replays/`, and `src/environment.py` physics (`clamp_knees`).
3. Execute `U4` once `U1` has safely committed and tagged `ppo-baseline` and `tests/` no longer reference `src/rl/` or `mujoco/evolution/`.
4. Execute `U5` last so documentation and `.agents/AGENTS.md` describe verified final paths, commands, and clean PR state on `feat/knees-v2`.

---

## Implementation Units

### U1. Archive CPU SB3 PPO and remove active RL scaffolding

- **Goal:** Save the working resumable SB3 PPO code on `ppo-baseline` history and strip all CPU PPO modules, experiments, tests, and runner hooks from the active branch.
- **Requirements:** R4, R5, KTD2, AE2
- **Dependencies:** None (must execute first before deleting working-tree PPO edits)
- **Files:**
  - Modify: `src/research/runner.py` (remove `cfg.optimizer == "ppo"` lazy branch)
  - Modify: `experiments/HYPOTHESES.md` (remove `exp6_ppo` / H12-H13 section)
  - Modify/Migrate tests before deleting PPO suite: `tests/test_environment.py`, `tests/test_gym_env.py` (preserve `CreatureEnv` truncation/`fall_penalty` and `QuadrupedGymEnv` terminated-vs-truncated assertions previously only in `tests/test_rl_env.py`)
  - Archive on `ppo-baseline` + `archive/ppo-baseline`: `src/rl/`, `notebooks/colab_ppo.ipynb`, `src/gym_env.py`, `tests/test_rl_train.py`
  - Delete from active branch after archiving: `src/rl/` (`__init__.py`, `envs.py`, `export.py`, `policy.py`, `train.py`), `experiments/exp6_ppo.json`, `experiments/smoke_ppo.json`, `notebooks/colab_ppo.ipynb`, `notebooks/ppo_cloud.ipynb` (already deleted in working tree), `docs/RL-BASELINE.md`, `tests/test_rl_env.py`, `tests/test_rl_policy.py`, `tests/test_rl_train.py`
- **Approach:**
  1. Transfer the current working-tree fixes (`src/rl/`, `notebooks/colab_ppo.ipynb`, `src/gym_env.py` `energy` info edit, `tests/test_rl_train.py`) into `D:/wahab stuff/wahab code/Evolution-1-colab`, commit cleanly onto `ppo-baseline`, and create annotated tag `archive/ppo-baseline` (shared git object store).
  2. Migrate the non-RL `CreatureEnv` (`fall_penalty`, truncation) and `QuadrupedGymEnv` (`terminated` vs. `truncated`, `energy`) assertions from `tests/test_rl_env.py` into `tests/test_environment.py` / `tests/test_gym_env.py`.
  3. On `feat/knees-v2`, retain non-PPO cleanup edits (`.gitignore`, `web/templates/index.html`, `src/environment.py`, `src/gym_env.py`), remove all CPU PPO files (`src/rl/`, `experiments/*ppo*`, `notebooks/colab_ppo.ipynb`, `docs/RL-BASELINE.md`, `tests/test_rl_*.py`), and remove `"ppo"` from `src/research/runner.py` and H12/H13 from `experiments/HYPOTHESES.md`.
- **Execution note:** Verify `git show archive/ppo-baseline:notebooks/colab_ppo.ipynb` and `git show archive/ppo-baseline:src/rl/train.py` succeed before deleting any PPO file from `feat/knees-v2`.
- **Patterns to follow:** Existing `src/research/runner.py` error handling for unknown optimizer names (`ValueError` via `OPTIMIZERS` lookup).
- **Test scenarios:**
  - Happy path: `Covers AE2.` `archive/ppo-baseline` resolves cleanly via git and contains `src/rl/train.py`, `src/gym_env.py`, `notebooks/colab_ppo.ipynb`, and `tests/test_rl_train.py`.
  - Edge case: Migrated `CreatureEnv` truncation/`fall_penalty` and `QuadrupedGymEnv` `terminated`-vs-`truncated` assertions continue to pass without PyTorch or SB3.
  - Error/rejection path: Resolving an experiment config with `"optimizer": "ppo"` fails cleanly via unknown-optimizer lookup rather than importing `src.rl`.
  - Integration: `tests/test_research_integrity.py` and `tests/test_runner_smoke.py` pass with zero RL dependencies installed.
- **Verification:** `git rev-parse --verify archive/ppo-baseline` succeeds, zero files remain under `src/rl/` or `experiments/*ppo*`, and `src/research/runner.py` contains no `ppo` references.

### U2. Deduplicate 2D 5-elite GA reproduction and CLI/web training loop

- **Goal:** Eliminate duplicate 5-elite GA reproduction logic between `src/evolution.py` and `src/research/optimizers.py` and consolidate the shared generation training/checkpoint/CSV loop used by `main.py` and `app.py`.
- **Requirements:** R1, R2, R3, KTD4, AE1
- **Dependencies:** U1
- **Files:**
  - Modify: `src/evolution.py`
  - Modify: `src/research/optimizers.py`
  - Modify: `main.py`
  - Modify: `app.py`
  - Test: `tests/test_evolution.py`, `tests/test_determinism.py`, `tests/test_parallel.py`, `tests/test_research_integrity.py`, `tests/test_training.py`, `tests/test_api.py`, `tests/test_environment.py`
- **Approach:**
  1. Factor the existing 5-elite survival, uniform elite parent selection (with 15% mutate-only probability), 50/50 uniform per-element mask crossover, and Gaussian mutation into a pure reproduction helper inside `src/evolution.py` supporting both `Population` (4 separate `float32` parameter tensors + legacy global RNG) and `GAOptimizer` (single flat `float64` vector + `np.random.Generator`) without altering RNG call ordering.
  2. Refactor `GAOptimizer` in `src/research/optimizers.py` to delegate child creation to the shared helper while keeping `make_rng` seed streams bit-identical for `tests/test_determinism.py`.
  3. Extract a shared generation training helper in `src/evolution.py` exposing explicit options for `history.csv` write mode (truncate vs. append), generation index base (0 vs. 1), `best_model.npz` save policy (improvement-only vs. every generation), optional `universal_best` cache/reload behavior, optional wait/pause callback, `on_generation` callback, dynamic `mutation_rate` getter, and `should_stop` predicate; wire both `main.train()` and `app.run_training_loop()` to it without changing CLI flags or Flask `/api/*` payloads.
- **Execution note:** Keep `src/environment.py` physics (`clamp_knees()`) untouched; run `tests/test_determinism.py` immediately before and after editing `src/evolution.py` and `src/research/optimizers.py`.
- **Patterns to follow:** `src/utils.py` atomic saves (`atomic_save`, `save_universal_best`), `src/research/optimizers.py` `tell()`/`ask()` interface.
- **Test scenarios:**
  - Happy path: `Covers AE1.` `train(generations=1, pop_size=2, fitness_mode="baseline")` writes `data/models/best_model.npz`, `data/models/universal_best.npz`, `data/models/universal_best_meta.json`, and `data/logs/history.csv` with expected columns.
  - Determinism edge case: Running the same research seed twice via `GAOptimizer` produces byte-identical `history.csv`, `evals.csv`, and `final_test.json`.
  - Parallel consistency: Sequential and `multiprocessing.Pool` evaluation paths in `Population.evaluate` agree within floating tolerance.
  - Operational parity path: Web training loop respects pause/`should_stop`/`training_enabled=False`, appends 1-indexed rounded rows, picks up mid-run `mutation_rate` updates, and handles `POST /api/training/start` 403 when disabled.
- **Verification:** `tests/test_evolution.py`, `tests/test_parallel.py`, `tests/test_determinism.py`, `tests/test_research_integrity.py`, `tests/test_training.py`, `tests/test_api.py`, and `tests/test_environment.py` all pass.

### U3. Replace MuJoCo C port and meshes with decoupled 3D MJX quickstart

- **Goal:** Remove `mujoco/` (`87.07 MB` meshes + C port + legacy scripts) and create a slim, GPU-Colab-ready MuJoCo MJX / Playground track completely decoupled from 2D modules.
- **Requirements:** R6, R7, R8, KTD1, KTD3, AE3
- **Dependencies:** U1
- **Files:**
  - Delete: `mujoco/` (entire directory: `mujoco/evolution/c/`, `mujoco/evolution/models/`, `mujoco/evolution/scripts/`)
  - Create: `mjx/README.md`, `mjx/smoke.py`, `notebooks/colab_mjx.ipynb`
  - Create: `tests/test_mjx_track.py`
- **Approach:**
  1. Remove `mujoco/` cleanly from git tracking so zero `.stl`, `.obj`, `.exe`, `.dll`, or C port files remain in the tree.
  2. Create `notebooks/colab_mjx.ipynb` following the style of `notebooks/colab_optimizers.ipynb`: GPU check (`nvidia-smi`), `MUJOCO_GL=egl`, on-demand install of the RSS 2025 JAX/MJX/Brax stack (`playground==0.2.0`, `mujoco`, `mujoco-mjx`, `brax`), loading `Go1JoystickFlatTerrain` via `mujoco_playground.registry`, inspecting `locomotion_params.brax_ppo_config`, running a short Brax PPO smoke/training loop (`brax.training.agents.ppo.train`), and rendering a rollout preview.
  3. Create `mjx/smoke.py` as a slim CLI check supporting `--check` on CPU (verifying notebook config and reporting whether GPU JAX/MJX/Playground packages are available with install hints) plus optional live smoke execution when `mujoco_playground` and `jax` are installed, and document the 3D workflow in `mjx/README.md`.
  4. Add `tests/test_mjx_track.py` to validate notebook JSON validity, absence of binary/mesh artifacts, zero imports from 2D `src/` or `web/` inside `mjx/`, and CPU-safe `mjx/smoke.py --check` execution without GPU dependencies.
- **Execution note:** Keep `mjx/` and `notebooks/colab_mjx.ipynb` completely free of imports into `src/` or `web/` so neither track depends on the other.
- **Patterns to follow:** `notebooks/colab_optimizers.ipynb` sectioning and Colab runtime guards.
- **Test scenarios:**
  - Happy path: `Covers AE3.` `mjx/smoke.py --check` and `tests/test_mjx_track.py` succeed on CPU-only Python without importing `src.environment` or requiring GPU `jax`.
  - Notebook structural check: `notebooks/colab_mjx.ipynb` parses as valid nbformat JSON, sets `MUJOCO_GL=egl`, pins `playground==0.2.0`, references `Go1JoystickFlatTerrain`, and passes `ruff` lint checks.
  - Graceful missing-dependency path: Running live mode of `mjx/smoke.py` without `mujoco_playground`/`jax` exits non-zero with an actionable Colab/GPU install message rather than an unhandled import crash.
- **Verification:** Zero files exist under `mujoco/`, `mjx/` and `notebooks/colab_mjx.ipynb` pass structural and `ruff` checks, and `tests/test_mjx_track.py` passes on CPU.

### U4. Update packaging, clean stale results, and prune redundant worktrees

- **Goal:** Align `pyproject.toml` and `.gitignore` with the slim two-track architecture, verify `[gym]` stays clean, remove incomplete PPO experiment results, and prune redundant local git worktrees.
- **Requirements:** R5, R8, R9, R10, KTD5, KTD6, AE1, AE3
- **Dependencies:** U1, U2, U3
- **Files:**
  - Modify: `pyproject.toml` (remove `rl` and `mujoco` extras so `requires-python = ">=3.9"` stays clean; keep `gym`, `viz`, `research`, `dev`)
  - Modify: `.gitignore` (remove obsolete `mujoco/evolution/*` rules; keep `.venv*/`, `results/`, `MUJOCO_LOG.TXT`, OS/editor noise)
  - Verify intact: `src/gym_env.py`, `tests/test_gym_env.py`
  - Delete untracked disk directories: `results/exp6_ppo/`, `results/smoke_ppo/`
  - Prune git worktrees: `.claude/worktrees/evolution-high-detail-summary-418ee3`, `.claude/worktrees/mcp-render-tracking-6f957d`, `C:/Users/Wahab/AppData/Local/Temp/ev1-exp3`, and `Evolution-1-colab`
- **Approach:**
  1. Remove `[rl]` and `[mujoco]` extras from `pyproject.toml` while verifying `src/gym_env.py` and `tests/test_gym_env.py` pass standalone on CPU.
  2. Clean obsolete MuJoCo entries from `.gitignore` while keeping ignore coverage for transient logs, virtualenvs, and `results/`.
  3. Inspect each extra worktree before pruning: confirm `git merge-base --is-ancestor 76a2da5 feat/knees-v2` and zero untracked files in OS-cleaned `ev1-exp3` before forced removal, confirm clean status in `.claude/worktrees/*` and `Evolution-1-colab` (post-`U1` commit + `archive/ppo-baseline` tag verification), then remove all four worktrees and run `git worktree prune`.
  4. Delete untracked `results/exp6_ppo/` and `results/smoke_ppo/` while preserving `results/exp3_knees/` and `results/pilot*`.
- **Execution note:** If either `.claude/worktrees/*` worktree contains unmerged commits or untracked/modified user files, stop and report before forcing removal.
- **Patterns to follow:** `.agents/AGENTS.md` directory and hygiene rules (`data/models/`, `data/logs/`, no root pollution).
- **Test scenarios:**
  - Happy path: `Covers AE1, AE3.` `git worktree list` reports only the primary workspace, `results/exp3_knees/` remains intact while `results/exp6_ppo/` and `results/smoke_ppo/` are gone, and `tests/test_gym_env.py` passes on CPU.
  - Footprint invariant: Tracked repository scan finds zero `.stl`, `.obj`, `.exe`, `.dll`, `.npz` in root, or `.venv*` paths.
  - Edge case: `git rev-parse --verify archive/ppo-baseline` still resolves even after removing the `Evolution-1-colab` checkout directory.
- **Verification:** Full `pytest` and `ruff check` succeed cleanly on CPU, `git worktree list` shows one active workspace, and `pyproject.toml` parses cleanly.

### U5. Refresh documentation for two-track layout

- **Goal:** Bring all README, strategy, roadmap, learning guide, and agent instructions into agreement with the restructured two-track repository and leave `feat/knees-v2` PR-ready.
- **Requirements:** R9, R11, KTD1, KTD2, KTD3
- **Dependencies:** U2, U3, U4
- **Files:**
  - Modify: `README.md`
  - Modify: `docs/STRATEGY.md`
  - Modify: `.agents/AGENTS.md`
  - Modify: `docs/evolving-virtual-creatures/README.md`
  - Modify: `docs/LEARNING.md` (clean broken `mujoco/evolution/` or deleted PPO links while preserving study modules)
- **Approach:**
  1. Update `README.md` project layout, quickstart, 3D MJX section (linking `mjx/README.md` and `notebooks/colab_mjx.ipynb`), and archived `ppo-baseline` reference (`archive/ppo-baseline` tag / `ppo-baseline` branch).
  2. Update `docs/STRATEGY.md` and `.agents/AGENTS.md` directory descriptions so `mjx/` and `notebooks/colab_mjx.ipynb` are explicitly documented alongside `src/`, `web/`, `scripts/`, `tests/`, `docs/`, and `data/`.
  3. Update `docs/evolving-virtual-creatures/README.md` rows 15 and 19 (`PPO baseline` -> archived to `ppo-baseline`; `MuJoCo 3D port` -> standalone GPU MJX track) and remove broken `mujoco/evolution/` or `src/rl/` links in `docs/LEARNING.md` while keeping all study modules intact.
- **Test scenarios:**
  - Link/reference audit: Grep across active tracked markdown files confirms zero dangling references to removed `src/rl/`, `docs/RL-BASELINE.md`, `notebooks/colab_ppo.ipynb`, `experiments/exp6_ppo.json`, `mujoco/evolution/c/`, `berkerly model assets/`, or `boston_dynamics_spot/` (excluding historical `docs/log/` and `docs/plans/` records).
- **Verification:** `ruff` and `pytest` stay green after final doc edits, and every documented relative file path resolves on disk.

---

## Verification Contract

| Gate | Command / Check | Applies To | Expected Outcome |
|---|---|---|---|
| Full CPU test suite | `.\.venv-mujoco\Scripts\python.exe -m pytest -q` (and base Python env with 2D/gym deps) | U1, U2, U3, U4, U5 | All remaining 2D, research determinism/integrity, API, Gym, and MJX structural tests pass with zero failures or `torch`/`mujoco` skips |
| Lint check | `.\.venv-mujoco\Scripts\ruff.exe check src/ tests/ scripts/ mjx/ main.py app.py notebooks/colab_mjx.ipynb` | U1, U2, U3, U4, U5 | Zero lint errors or warnings |
| MJX CPU check | `.\.venv-mujoco\Scripts\python.exe mjx/smoke.py --check` | U3 | Exits zero verifying 3D quickstart readiness / decoupled imports |
| PPO archive integrity | `git rev-parse --verify archive/ppo-baseline` and `git show archive/ppo-baseline:notebooks/colab_ppo.ipynb` | U1, U4 | Resolves committed resumable PPO baseline intact |
| Binary/bloat & worktree audit | `git ls-files` scan for `.stl`, `.obj`, `.exe`, `.dll`, `.venv`, `src/rl`, `mujoco/`; `git worktree list` | U1, U3, U4 | Zero banned tracked files; single active workspace; only intended result dirs on disk |

---

## Definition of Done

1. Every implementation unit (`U1`–`U5`) satisfies its acceptance checks and passes the full Verification Contract after the final edit.
2. `src/environment.py` knee physics (`clamp_knees`), `web/static/replays/`, `data/models/`, `results/exp3_knees/`, and GoatCounter analytics in `web/templates/index.html` remain intact.
3. No temporary scripts, root `.npz`/`.log` artifacts, orphaned experimental edits, stale `results/exp6_ppo/`/`results/smoke_ppo/` directories, or redundant local worktrees remain in the repository.
4. `archive/ppo-baseline` tag and `ppo-baseline` branch safely hold the pre-removal SB3 PPO baseline before active-branch cleanup completes.
