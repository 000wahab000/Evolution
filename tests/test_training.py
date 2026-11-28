import csv
import os

from main import train
from src.evolution import train_generations


def test_train_integration(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train(generations=1, pop_size=2, fitness_mode="baseline")

    assert os.path.exists(os.path.join("data", "models", "best_model.npz"))
    assert os.path.exists(os.path.join("data", "models", "universal_best.npz"))
    assert os.path.exists(os.path.join("data", "models", "universal_best_meta.json"))
    assert os.path.exists(os.path.join("data", "logs", "history.csv"))


def test_train_generations_web_hooks_and_stop(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen = []

    def before_gen(gen, pop):
        if gen == 1:
            return False  # simulate mid-run stop request
        pop.mutation_rate = 0.25
        return True

    train_generations(
        generations=3,
        pop_size=2,
        fitness_mode="baseline",
        mutation_rate=0.15,
        workers=1,
        history_mode="append_if_missing",
        gen_index_base=1,
        round_history=True,
        save_best_always=True,
        reload_universal_meta=True,
        before_generation=before_gen,
        on_generation=lambda s: seen.append(s),
    )

    assert len(seen) == 1
    assert seen[0]["generation"] == 1
    with open(os.path.join("data", "logs", "history.csv"), newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0][0] == "Generation" and rows[1][0] == "1"
