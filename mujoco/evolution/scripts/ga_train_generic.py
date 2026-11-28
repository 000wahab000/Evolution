"""Train any Menagerie-style MuJoCo model with the repo's genetic algorithm.

The dog trainer (``ga_train.py``) hard-codes an 8-motor quadruped and a
position-integral reward.  This one discovers the joints and actuators from the
MJCF, so it works for Berkeley Humanoid, Spot, or anything with a free joint
and actuators.

    python mujoco/evolution/scripts/ga_train_generic.py --generations 30 --pop 20
    python mujoco/evolution/scripts/ga_train_generic.py --xml <path> --workers 4

Outputs:
    mujoco/evolution/results/generic_history.csv
    mujoco/evolution/models/best_generic.npz
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from generic_env import GenericMujocoEnv  # noqa: E402

from src.evolution import Population  # noqa: E402
from src.model import CreatureBrain  # noqa: E402

DEFAULT_XML = ROOT / "mujoco" / "evolution" / "models" / "berkerly model.xml"
DEFAULT_OUT = ROOT / "mujoco" / "evolution" / "results"
DEFAULT_MODEL = ROOT / "mujoco" / "evolution" / "models" / "best_generic.npz"


def evaluate_genome(task):
    """Roll one genome out in its own MuJoCo world.  Returns (fitness, distance, fallen, steps)."""
    state_dict, xml_path, max_steps, action_scale, fall_penalty = task

    env = GenericMujocoEnv(xml_path, max_steps=max_steps, action_scale=action_scale)
    brain = CreatureBrain(input_size=env.obs_size, output_size=env.act_size)
    brain.load_state_dict(state_dict)

    state = env.reset()
    total = 0.0
    steps = 0
    fallen = False
    for _ in range(max_steps):
        state, reward, done, fallen = env.step(brain.get_action(state))
        total += reward
        steps += 1
        if done:
            break

    if fallen:
        total -= fall_penalty
    distance = float(env.data.qpos[env.free_qpos] - env.start_x)
    return total, distance, fallen, steps


class GenericPopulation(Population):
    def __init__(self, model_class, pop_size, mutation_rate, mutation_scale,
                 xml_path, action_scale, fall_penalty):
        super().__init__(model_class, pop_size, mutation_rate, mutation_scale)
        self.xml_path = str(xml_path)
        self.action_scale = float(action_scale)
        self.fall_penalty = float(fall_penalty)

    def evaluate(self, max_steps=1000, pool=None):
        tasks = [
            (model.state_dict(), self.xml_path, max_steps, self.action_scale, self.fall_penalty)
            for model in self.models
        ]
        results = pool.map(evaluate_genome, tasks) if pool is not None else [
            evaluate_genome(task) for task in tasks
        ]
        self.fitnesses = [result[0] for result in results]
        return results

    def evolve(self):
        """Elite/crossover/mutation, with an elite count that works for tiny populations."""
        order = np.argsort(self.fitnesses)[::-1]
        elite_count = min(5, max(1, self.pop_size // 5))
        elites = [self.models[i] for i in order[:elite_count]]

        new_models = [self.clone_model(m) for m in elites]
        while len(new_models) < self.pop_size:
            if random.random() < 0.15:
                new_models.append(self.mutate(random.choice(elites)))
            else:
                if len(elites) >= 2:
                    parent1, parent2 = random.sample(elites, 2)
                else:
                    parent1 = parent2 = elites[0]
                child = self.crossover(parent1, parent2)
                new_models.append(self.mutate(child, in_place=True))

        self.models = new_models
        self.fitnesses = [0.0] * self.pop_size


def train(
    generations=30,
    pop_size=20,
    workers=1,
    max_steps=1000,
    mutation_rate=0.15,
    mutation_scale=0.35,
    seed=0,
    xml_path=DEFAULT_XML,
    action_scale=0.5,
    fall_penalty=0.0,
    out_dir=DEFAULT_OUT,
    model_path=DEFAULT_MODEL,
):
    random.seed(seed)
    np.random.seed(seed)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history_path = out_dir / "generic_history.csv"

    probe = GenericMujocoEnv(xml_path, max_steps=1, action_scale=action_scale)
    info = probe.summary()
    print(f"Model: {xml_path}")
    print(
        f"Obs {info['obs']} -> 16 -> act {info['act']} | joints {info['joints']} "
        f"| ctrl {info['ctrl_mode']} | home z {info['home_height']} | fall z {info['fall_height']}"
    )
    print(f"Params per brain: {info['obs'] * 16 + 16 + info['act'] * 16 + info['act']}")

    population = GenericPopulation(
        model_class=lambda: CreatureBrain(input_size=info["obs"], output_size=info["act"]),
        pop_size=pop_size,
        mutation_rate=mutation_rate,
        mutation_scale=mutation_scale,
        xml_path=xml_path,
        action_scale=action_scale,
        fall_penalty=fall_penalty,
    )

    pool = multiprocessing.Pool(processes=workers) if workers > 1 else None
    best_fitness = -float("inf")
    best_model = None

    try:
        with open(history_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["generation", "best_fitness", "mean_fitness", "best_distance", "best_steps"])

            for gen in range(generations):
                results = population.evaluate(max_steps=max_steps, pool=pool)

                best_idx = int(np.argmax(population.fitnesses))
                gen_best = float(population.fitnesses[best_idx])
                gen_mean = float(np.mean(population.fitnesses))
                best_distance = float(results[best_idx][1])
                best_steps = int(results[best_idx][3])

                if gen_best > best_fitness:
                    best_fitness = gen_best
                    best_model = population.models[best_idx]
                    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
                    np.savez(model_path, **best_model.state_dict())

                print(
                    f"Gen {gen:3d} | best {gen_best:9.2f} | mean {gen_mean:9.2f} "
                    f"| distance {best_distance:6.2f} m | steps {best_steps:4d}"
                )
                writer.writerow([gen, gen_best, gen_mean, best_distance, best_steps])

                population.evolve()
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    if best_model is None:
        best_model = population.models[0]
        np.savez(model_path, **best_model.state_dict())

    print(f"\nSaved best model to {model_path} (fitness {best_fitness:.2f})")
    return best_model


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generations", type=int, default=30)
    p.add_argument("--pop", type=int, default=20)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--mutation-rate", type=float, default=0.15)
    p.add_argument("--mutation-scale", type=float, default=0.35)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--xml", default=str(DEFAULT_XML))
    p.add_argument("--action-scale", type=float, default=0.5,
                   help="fraction of each joint's half-range the brain can command around home")
    p.add_argument("--fall-penalty", type=float, default=0.0,
                   help="extra one-time penalty when the episode ends in a fall")
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    train(
        generations=args.generations,
        pop_size=args.pop,
        workers=args.workers,
        max_steps=args.max_steps,
        mutation_rate=args.mutation_rate,
        mutation_scale=args.mutation_scale,
        seed=args.seed,
        xml_path=args.xml,
        action_scale=args.action_scale,
        fall_penalty=args.fall_penalty,
        out_dir=args.out,
        model_path=args.model,
    )


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
