"""
Tests for scripts/experiments/hpo.py

_make_folds: unit-tested directly (pure Python, no deps).
run_hpo: smoke-tested with tiny synthetic tasks.
"""

from __future__ import annotations

import torch

from scripts.experiments.hpo import _make_folds, run_hpo, _build_search_space


# ---------------------------------------------------------------------------
# Fixtures (same format as test_methods.py)
# ---------------------------------------------------------------------------

INPUT_DIM  = 4
HIDDEN_DIM = 8
BATCH      = 1
SEQ_TRAIN  = 6
SEQ_VAL    = 4
N_CLASSES  = 2

# Search space config in the same format as train_config.yml hpo_search_space
TEST_SPACE_CFG = {
    "meta_lr":      {"dist": "loguniform", "low": 1e-4, "high": 1e-1},
    "inner_lr":     {"dist": "loguniform", "low": 1e-4, "high": 1e-1},
    "hidden_dim":   {"dist": "choice",     "values": [8, 16, 32, 64]},
    "dropout":      {"dist": "uniform",    "low": 0.1,  "high": 0.5},
    "weight_decay": {"dist": "loguniform", "low": 1e-4, "high": 1e-1},
}
TEST_SEARCH_SPACE = _build_search_space(TEST_SPACE_CFG)


def make_task(seed=0) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "x_train": torch.randn(BATCH, SEQ_TRAIN, INPUT_DIM, generator=g),
        "y_train": torch.randint(0, N_CLASSES, (BATCH, SEQ_TRAIN), generator=g),
        "x_val":   torch.randn(BATCH, SEQ_VAL,   INPUT_DIM, generator=g),
        "y_val":   torch.randint(0, N_CLASSES, (BATCH, SEQ_VAL),   generator=g),
    }


def make_tasks(n, seed_offset=0) -> list[dict]:
    return [make_task(seed=seed_offset + i) for i in range(n)]


# ---------------------------------------------------------------------------
# _make_folds
# ---------------------------------------------------------------------------

def test_make_folds_count():
    tasks = make_tasks(10)
    folds = _make_folds(tasks, n_folds=5, seed=42)
    assert len(folds) == 5


def test_make_folds_val_size():
    tasks = make_tasks(10)
    folds = _make_folds(tasks, n_folds=5, seed=42)
    for train_tasks, val_tasks in folds:
        assert len(val_tasks) == 2  # 10 // 5


def test_make_folds_no_overlap():
    tasks = make_tasks(10)
    folds = _make_folds(tasks, n_folds=5, seed=42)
    for train_tasks, val_tasks in folds:
        val_ids = {id(t) for t in val_tasks}
        train_ids = {id(t) for t in train_tasks}
        assert val_ids.isdisjoint(train_ids)


def test_make_folds_deterministic():
    tasks = make_tasks(10)
    assert _make_folds(tasks, seed=42) == _make_folds(tasks, seed=42)


def test_make_folds_different_seeds():
    tasks = make_tasks(10)
    folds_a = _make_folds(tasks, seed=42)
    folds_b = _make_folds(tasks, seed=99)
    val_a = [id(t) for _, val in folds_a for t in val]
    val_b = [id(t) for _, val in folds_b for t in val]
    assert val_a != val_b


# ---------------------------------------------------------------------------
# run_hpo
# ---------------------------------------------------------------------------

def make_nonlinear_task(seed=0, seq_len=30) -> dict:
    """
    Task with a 2-layer nonlinear rule: y = (W2 @ relu(W1 @ x) > 0).
    Requires sufficient hidden_dim to fit — makes HPO over hidden_dim meaningful.
    """
    torch.manual_seed(seed)
    true_hidden = 16
    W1 = torch.randn(true_hidden, INPUT_DIM)
    W2 = torch.randn(1, true_hidden)
    x  = torch.randn(BATCH, seq_len, INPUT_DIM)
    h  = torch.relu(x @ W1.T)        # (batch, seq_len, true_hidden)
    y  = ((h @ W2.T).squeeze(-1) > 0).long()
    n_train = seq_len // 2
    return {
        "x_train": x[:, :n_train],
        "y_train": y[:, :n_train],
        "x_val":   x[:, n_train:],
        "y_val":   y[:, n_train:],
    }


def make_nonlinear_tasks(n, seed_offset=0, seq_len=30) -> list[dict]:
    return [make_nonlinear_task(seed=seed_offset + i, seq_len=seq_len) for i in range(n)]


def test_run_hpo_returns_valid_config():
    tasks = make_tasks(10, seed_offset=0)
    cfg = run_hpo(
        method="adam_scratch",
        model_type="gru",
        meta_train_tasks=tasks,
        input_dim=INPUT_DIM,
        search_space=TEST_SEARCH_SPACE,
        max_t=2,
        n_trials=2,
        n_folds=2,
        tune_seed=42,
    )
    assert "meta_lr" in cfg
    assert "hidden_dim" in cfg
    assert "dropout" in cfg
    assert "weight_decay" in cfg


def _eval_config(cfg, test_tasks):
    """Evaluate a config on test_tasks using adam_scratch. Returns mean AUC."""
    from alcoholmaml.experiments.methods import run_adam_scratch
    results, _, _ = run_adam_scratch(
        test_tasks,
        input_dim=INPUT_DIM,
        hidden_dim=cfg["hidden_dim"],
        train_steps=300,
        lr=cfg["meta_lr"],
        weight_decay=cfg["weight_decay"],
        dropout_p=cfg["dropout"],
    )
    aucs = [r["auc"] for r in results if not torch.isnan(torch.tensor(r["auc"]))]
    return sum(aucs) / len(aucs) if aucs else float("nan")


def test_run_hpo_beats_dumb_baseline():
    """HPO config should outperform a deliberately bad config on the nonlinear task."""
    hpo_tasks  = make_nonlinear_tasks(10, seed_offset=0)
    test_tasks = make_nonlinear_tasks(5,  seed_offset=100)

    best_cfg = run_hpo(
        method="adam_scratch",
        model_type="gru",
        meta_train_tasks=hpo_tasks,
        input_dim=INPUT_DIM,
        search_space=TEST_SEARCH_SPACE,
        max_t=200,
        n_trials=10,
        n_folds=2,
        tune_seed=42,
    )

    # Dumb baseline: hidden_dim too small to fit the true_hidden=16 rule, lr too low
    dumb_cfg = {"hidden_dim": 8, "meta_lr": 1e-4, "dropout": 0.5, "weight_decay": 0.1}

    hpo_auc  = _eval_config(best_cfg,  test_tasks)
    dumb_auc = _eval_config(dumb_cfg,  test_tasks)
    assert hpo_auc > dumb_auc, (
        f"HPO config (AUC={hpo_auc:.4f}) did not beat dumb baseline (AUC={dumb_auc:.4f})"
    )


def test_run_hpo_reproducible(tmp_path):
    """
    Same seed should return identical configs across separate process invocations.
    On first run this test generates a golden file and skips; re-run to verify.
    """
    import json
    from pathlib import Path
    import pytest

    golden_path = Path(__file__).parent / "fixtures" / "hpo_golden_cfg.json"
    tasks = make_nonlinear_tasks(10, seed_offset=0)
    kwargs = dict(
        method="adam_scratch",
        model_type="gru",
        meta_train_tasks=tasks,
        input_dim=INPUT_DIM,
        search_space=TEST_SEARCH_SPACE,
        max_t=50,
        n_trials=10,
        n_folds=2,
        tune_seed=42,
    )
    cfg = run_hpo(**kwargs)

    if not golden_path.exists():
        golden_path.parent.mkdir(parents=True, exist_ok=True)
        with open(golden_path, "w") as f:
            json.dump(cfg, f, indent=2, sort_keys=True)
        pytest.skip(f"Golden file created at {golden_path} — re-run tests to verify reproducibility")

    with open(golden_path) as f:
        golden_cfg = json.load(f)

    assert cfg == golden_cfg, (
        f"HPO not reproducible across runs:\n  this run={cfg}\n  golden={golden_cfg}\n"
        f"If the environment changed intentionally, delete {golden_path} and re-run."
    )
