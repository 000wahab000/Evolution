import csv
import json
import math
import os

import pytest

from main import train
from src.evolution import HISTORY_HEADER, train_generations


def test_train_integration(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train(generations=1, pop_size=2, fitness_mode="baseline")

    assert os.path.exists(os.path.join("data", "models", "best_model.npz"))
    assert os.path.exists(os.path.join("data", "models", "universal_best.npz"))
    assert os.path.exists(os.path.join("data", "models", "universal_best_meta.json"))
    assert os.path.exists(os.path.join("data", "logs", "history.csv"))


def test_train_generations_web_hooks_and_append(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.makedirs(os.path.join("data", "logs"), exist_ok=True)
    os.makedirs(os.path.join("data", "models"), exist_ok=True)
    with open(os.path.join("data", "logs", "history.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HISTORY_HEADER)
        w.writerow([0, 10.0, 5.0, 1.0, 0.25])
    # Pre-seed an unbeatable universal record so is_new_universal=False branch is tested.
    with open(os.path.join("data", "models", "universal_best_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"best_fitness": 1e9}, f)

    seen = []

    def before_gen(gen, pop):
        if gen == 2:
            return False  # run 2 full generations then stop early
        pop.mutation_rate = 0.25
        return True

    train_generations(
        generations=4,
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

    assert [s["generation"] for s in seen] == [1, 2]
    assert all(not s["is_new_universal"] for s in seen)
    with open(os.path.join("data", "logs", "history.csv"), newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    # Header + pre-seeded gen 0 + 2 appended rows
    assert len(rows) == 4 and rows[0] == HISTORY_HEADER
    assert [rows[2][0], rows[3][0]] == ["1", "2"]


def test_train_generations_single_genome_and_validation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen = []
    train_generations(generations=1, pop_size=1, workers=1, on_generation=lambda s: seen.append(s))
    assert len(seen) == 1 and not math.isnan(seen[0]["diversity"]) and seen[0]["diversity"] == 0.0

    with pytest.raises(ValueError):
        train_generations(generations=1, pop_size=0, workers=1)
    with pytest.raises(ValueError):
        train_generations(generations=1, pop_size=2, workers=1, history_mode="invalid")
