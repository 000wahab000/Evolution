import csv
import multiprocessing
import os
import random

import numpy as np

# pyrefly: ignore [missing-import]
from src.environment import CreatureEnv, run_episode

# pyrefly: ignore [missing-import]
from src.model import CreatureBrain
from src.utils import (
    LOGS_DIR,
    MODELS_DIR,
    atomic_save,
    load_universal_best_meta,
    save_universal_best,
)

HISTORY_HEADER = ["Generation", "Best_Fitness", "Average_Fitness", "Worst_Fitness", "Diversity_Score"]


def mutate_arrays(params, mutation_rate, mutation_scale, rand_fn, randn_fn):
    """Apply element-wise Gaussian mask mutation across parameter arrays in-place."""
    for param in params:
        mutation_mask = rand_fn(*param.shape) < mutation_rate
        mutation_noise = randn_fn(*param.shape) * mutation_scale
        param += mutation_mask * mutation_noise


def crossover_arrays(child_params, parent2_params, rand_fn):
    """Overwrite child parameter arrays in-place via 50/50 uniform parent mask."""
    for p_child, p2 in zip(child_params, parent2_params):
        mask = rand_fn(*p_child.shape) < 0.5
        p_child[:] = np.where(mask, p_child, p2)


def evolve_generation(
    items,
    fitnesses,
    *,
    elites=5,
    mutate_only=0.15,
    clone_fn,
    mutate_fn,
    crossover_fn,
    uniform_fn,
    choice_fn,
    pair_fn,
):
    """Select top elites and fill the next generation via mutation-only or crossover+mutation."""
    order = np.argsort(fitnesses)[::-1]
    elite_pool = [items[i] for i in order[: min(elites, len(items))]]
    new_items = [clone_fn(e) for e in elite_pool]

    while len(new_items) < len(items):
        if uniform_fn() < mutate_only:
            new_items.append(mutate_fn(choice_fn(elite_pool)))
        else:
            parent1, parent2 = pair_fn(elite_pool) if len(elite_pool) >= 2 else (elite_pool[0], elite_pool[0])
            new_items.append(crossover_fn(parent1, parent2))
    return new_items


def train_generations(
    generations=100,
    pop_size=50,
    fitness_mode="baseline",
    mutation_rate=0.15,
    workers=4,
    *,
    history_mode="truncate",
    gen_index_base=0,
    round_history=False,
    save_best_always=False,
    reload_universal_meta=False,
    before_generation=None,
    on_generation=None,
):
    """Run the 2D GA generation loop with checkpointing and CSV history logging."""
    if pop_size < 1:
        raise ValueError(f"pop_size must be >= 1, got {pop_size}")
    if history_mode not in ("truncate", "append_if_missing"):
        raise ValueError(f"Unknown history_mode: {history_mode!r}")

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)

    history_path = os.path.join(LOGS_DIR, "history.csv")
    if history_mode == "truncate" or not os.path.exists(history_path):
        with open(history_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(HISTORY_HEADER)

    universal_best_fitness = float(load_universal_best_meta().get("best_fitness", -float("inf")))
    best_overall_fitness = -float("inf")
    population = Population(CreatureBrain, pop_size=pop_size, mutation_rate=mutation_rate)
    pool = multiprocessing.Pool(processes=workers) if workers > 1 else None

    try:
        for gen in range(generations):
            if before_generation is not None and not before_generation(gen, population):
                break

            population.evaluate(fitness_mode=fitness_mode, pool=pool)
            fitnesses = np.asarray(population.fitnesses)
            gen_best_idx = int(np.argmax(fitnesses))
            best_fit = float(fitnesses[gen_best_idx])
            avg_fit = float(np.mean(fitnesses))
            worst_fit = float(np.min(fitnesses))

            param_matrix = np.stack([np.concatenate([p.ravel() for p in m.parameters()]) for m in population.models])
            diversity = float(param_matrix.std(axis=0, ddof=1).mean()) if len(population.models) > 1 else 0.0

            if save_best_always or best_fit > best_overall_fitness:
                best_overall_fitness = max(best_overall_fitness, best_fit)
                atomic_save(population.models[gen_best_idx].state_dict(), os.path.join(MODELS_DIR, "best_model.npz"))

            sorted_indices = np.argsort(fitnesses)[::-1]
            for idx_rank in range(min(5, len(population.models))):
                atomic_save(
                    population.models[sorted_indices[idx_rank]].state_dict(),
                    os.path.join(MODELS_DIR, f"top_{idx_rank}.npz"),
                )

            if reload_universal_meta:
                universal_best_fitness = float(load_universal_best_meta().get("best_fitness", -float("inf")))
            gen_num = gen + gen_index_base
            is_new_universal = best_fit > universal_best_fitness
            if is_new_universal:
                universal_best_fitness = best_fit
                save_universal_best(
                    model=population.models[gen_best_idx],
                    fitness=best_fit,
                    generation=gen_num,
                    fitness_mode=fitness_mode,
                    pop_size=pop_size,
                    mutation_rate=population.mutation_rate,
                )

            row = (
                [gen_num, round(best_fit, 2), round(avg_fit, 2), round(worst_fit, 2), round(diversity, 4)]
                if round_history
                else [gen_num, best_fit, avg_fit, worst_fit, diversity]
            )
            with open(history_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(row)

            if on_generation is not None:
                on_generation(
                    {
                        "generation": gen_num,
                        "best_fitness": best_fit,
                        "avg_fitness": avg_fit,
                        "worst_fitness": worst_fit,
                        "diversity": diversity,
                        "is_new_universal": is_new_universal,
                        "universal_best_fitness": universal_best_fitness,
                    }
                )

            population.evolve()
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    return universal_best_fitness


def evaluate_genome(args):
    """
    Picklable rollout worker function for multi-core multiprocessing.
    args: tuple of (state_dict, fitness_mode, max_steps)
    returns: tuple of (total_reward, distance, fallen, steps)
    """
    state_dict, fitness_mode, max_steps = args
    brain = CreatureBrain()
    brain.load_state_dict(state_dict)
    env = CreatureEnv(fitness_mode=fitness_mode)
    total_reward, step_count, fallen = run_episode(env, brain, max_steps)
    distance = float(env.torso.position.x - 400.0)
    return total_reward, distance, fallen, step_count


class Population:
    def __init__(self, model_class=CreatureBrain, pop_size=50, mutation_rate=0.15, mutation_scale=0.35):
        self.model_class = model_class
        self.pop_size = pop_size
        self.mutation_rate = mutation_rate
        self.mutation_scale = mutation_scale
        self.models = [model_class() for _ in range(pop_size)]
        self.fitnesses = [0.0] * pop_size

    def clone_model(self, source):
        child = self.model_class()
        child.load_state_dict(source.state_dict())  # load_state_dict copies the arrays
        return child

    def evaluate(self, fitness_mode="baseline", max_steps=600, pool=None):
        tasks = [(m.state_dict(), fitness_mode, max_steps) for m in self.models]
        if pool is not None:
            results = pool.map(evaluate_genome, tasks)
        else:
            results = [evaluate_genome(task) for task in tasks]

        self.fitnesses = [r[0] for r in results]
        return results

    def mutate(self, model, in_place=False):
        child = model if in_place else self.clone_model(model)
        mutate_arrays(child.parameters(), self.mutation_rate, self.mutation_scale, np.random.rand, np.random.randn)
        return child

    def crossover(self, parent1, parent2):
        child = self.clone_model(parent1)
        crossover_arrays(child.parameters(), parent2.parameters(), np.random.rand)
        return child

    def evolve(self):
        self.models = evolve_generation(
            self.models,
            self.fitnesses,
            elites=5,
            mutate_only=0.15,
            clone_fn=self.clone_model,
            mutate_fn=self.mutate,
            crossover_fn=lambda p1, p2: self.mutate(self.crossover(p1, p2), in_place=True),
            uniform_fn=random.random,
            choice_fn=random.choice,
            pair_fn=lambda pool: random.sample(pool, 2),
        )
        self.fitnesses = [0.0] * self.pop_size

