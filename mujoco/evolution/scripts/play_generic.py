"""Watch a brain trained by ``ga_train_generic.py`` walk in the MuJoCo viewer.

This is the connector between the generic GA and the screen: it rebuilds the
same env the trainer used, loads the saved weights, and plays episodes back in
real time.

    # train first (writes mujoco/evolution/models/best_generic.npz)
    python mujoco/evolution/scripts/ga_train_generic.py --xml <scene.xml> --generations 200 --pop 50

    # then watch
    python mujoco/evolution/scripts/play_generic.py --xml <scene.xml>
    python mujoco/evolution/scripts/play_generic.py --xml <scene.xml> --episodes 5 --speed 1.0
    python mujoco/evolution/scripts/play_generic.py --xml <scene.xml> --headless

Press Esc or close the window to stop.  ``--episodes 0`` loops forever.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from generic_env import GenericMujocoEnv  # noqa: E402

from src.model import CreatureBrain  # noqa: E402

DEFAULT_XML = ROOT / "mujoco" / "evolution" / "models" / "boston_dynamics_spot" / "scene.xml"
DEFAULT_MODEL = ROOT / "mujoco" / "evolution" / "models" / "best_generic.npz"


def load_brain(path: Path, env: GenericMujocoEnv) -> CreatureBrain:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found.\n"
            "Train one first:\n"
            f'  python mujoco/evolution/scripts/ga_train_generic.py --xml "{env.xml_path}" '
            "--generations 200 --pop 50 --workers 6"
        )
    with np.load(path) as weights:
        state_dict = {key: weights[key] for key in weights.files}

    brain = CreatureBrain(input_size=env.obs_size, output_size=env.act_size)
    brain.load_state_dict(state_dict)
    return brain


def rollout(env: GenericMujocoEnv, brain: CreatureBrain):
    state = env.reset()
    total = 0.0
    steps = 0
    fallen = False
    for _ in range(env.max_steps):
        state, reward, done, fallen = env.step(brain.get_action(state))
        total += reward
        steps += 1
        if done:
            break
    return total, float(env.data.qpos[env.free_qpos] - env.start_x), fallen, steps


def run_headless(env, brain, episodes):
    for i in range(episodes):
        reward, distance, fallen, steps = rollout(env, brain)
        print(
            f"Episode {i + 1}: reward {reward:9.2f} | distance {distance:6.2f} m "
            f"| {steps:4d} steps | {'fell' if fallen else 'stayed up'}"
        )


def run_viewer(env, brain, episodes, speed, distance):
    import mujoco.viewer

    state = env.reset()
    episode = 0
    steps_done = 0
    last = time.perf_counter()

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        with viewer.lock():
            viewer.cam.distance = distance
            viewer.cam.elevation = -18.0
            viewer.cam.azimuth = 140.0

        print("viewer open - close the window to stop")

        while viewer.is_running():
            state, _reward, done, _fallen = env.step(brain.get_action(state))
            steps_done += 1

            viewer.cam.lookat[:] = env.data.qpos[env.free_qpos:env.free_qpos + 3]
            viewer.sync()

            # real-time throttle: one sim step takes timestep/speed wall seconds
            target = env.model.opt.timestep / max(speed, 1e-6)
            elapsed = time.perf_counter() - last
            if elapsed < target:
                time.sleep(target - elapsed)
            last = time.perf_counter()

            if done:
                episode += 1
                print(
                    f"Episode {episode}: distance {float(env.data.qpos[env.free_qpos] - env.start_x):6.2f} m "
                    f"| {steps_done:4d} steps | {'fell' if env.data.qpos[env.free_qpos + 2] < env.fall_height else 'stayed up'}"
                )
                steps_done = 0
                if episodes and episode >= episodes:
                    break
                state = env.reset()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--xml", default=str(DEFAULT_XML), help="same model the brain was trained on")
    p.add_argument("--model", default=str(DEFAULT_MODEL), help="weights file (.npz)")
    p.add_argument("--episodes", type=int, default=0, help="0 = loop forever")
    p.add_argument("--max-steps", type=int, default=2000, help="steps per episode (2000 = 4 s at 2 ms)")
    p.add_argument("--action-scale", type=float, default=0.5, help="must match training")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed")
    p.add_argument("--distance", type=float, default=2.5, help="camera distance")
    p.add_argument("--headless", action="store_true", help="no window, just print scores")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    env = GenericMujocoEnv(args.xml, max_steps=args.max_steps, action_scale=args.action_scale)
    brain = load_brain(Path(args.model), env)

    print(f"model: {env.xml_path}")
    print(f"obs {env.obs_size} -> 16 -> act {env.act_size} | brain: {args.model}")

    if args.headless:
        run_headless(env, brain, args.episodes or 1)
    else:
        run_viewer(env, brain, args.episodes, args.speed, args.distance)


if __name__ == "__main__":
    main()
