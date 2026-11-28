import pytest

gymnasium = pytest.importorskip("gymnasium")
from gymnasium.utils.env_checker import check_env  # noqa: E402

import src  # noqa: E402,F401  (registers the env)


def test_check_env():
    check_env(gymnasium.make("Evolution1-Quadruped-v0").unwrapped)


def test_random_rollout():
    env = gymnasium.make("Evolution1-Quadruped-v0")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (15,)
    for _ in range(50):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        if term or trunc:
            break
    assert "distance" in info and "fallen" in info


def test_gym_env_splits_terminated_and_truncated():
    import numpy as np
    from src.gym_env import QuadrupedGymEnv

    env = QuadrupedGymEnv(max_episode_steps=3)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (15,)
    terminated = truncated = False
    for _ in range(3):
        obs, _, terminated, truncated, info = env.step(np.zeros(4, dtype=np.float32))
    assert truncated and not terminated
    assert info["steps"] == 3


def test_gym_env_terminates_on_fall_with_penalty():
    import numpy as np
    from src.gym_env import QuadrupedGymEnv

    env = QuadrupedGymEnv(max_episode_steps=10, fall_penalty=100.0)
    env.reset(seed=0)
    env.env.torso.angle = 2.0
    _, reward, terminated, truncated, info = env.step(np.zeros(4, dtype=np.float32))
    assert terminated and not truncated and info["fallen"]
    assert reward < -90.0
