"""
Tests for src/alcoholmaml/experiments/methods.py

Each run_* function is smoke-tested with tiny synthetic tasks:
  - Returns a list of metrics dicts (one per test task) with accuracy in [0, 1]
  - Does not raise on valid input
  - Handles -100 sentinel targets (ignored in accuracy)
  - Correctly returns one result per test task when given multiple test tasks
"""

from __future__ import annotations

import torch

from alcoholmaml.experiments.methods import (
    _build_model,
    run_adam_scratch,
    run_joint,
    run_maml,
    run_pretrained_0step,
    run_pretrained_1step,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

INPUT_DIM  = 4
HIDDEN_DIM = 8
BATCH      = 1
SEQ_TRAIN  = 6
SEQ_VAL    = 4
N_CLASSES  = 2
N_TEST     = 3  # number of test tasks used in multi-task tests


def make_task(seq_train=SEQ_TRAIN, seq_val=SEQ_VAL, seed=0) -> dict:
    """Minimal task dict with binary labels."""
    g = torch.Generator().manual_seed(seed)
    return {
        "x_train": torch.randn(BATCH, seq_train, INPUT_DIM, generator=g),
        "y_train": torch.randint(0, N_CLASSES, (BATCH, seq_train), generator=g),
        "x_val":   torch.randn(BATCH, seq_val,   INPUT_DIM, generator=g),
        "y_val":   torch.randint(0, N_CLASSES, (BATCH, seq_val),   generator=g),
    }


def make_tasks(n=3, seed_offset=0) -> list[dict]:
    return [make_task(seed=seed_offset + i) for i in range(n)]


def check_results(results, n):
    """Assert results is a list of n valid metrics dicts."""
    assert len(results) == n
    for m in results:
        assert 0.0 <= m["accuracy"] <= 1.0
        assert isinstance(m["f1"], float)


# ---------------------------------------------------------------------------
# run_maml
# ---------------------------------------------------------------------------

def test_run_maml_returns_valid_accuracy():
    meta_train_tasks = make_tasks(3, seed_offset=0)
    meta_test_tasks  = make_tasks(N_TEST, seed_offset=100)
    results, _, losses = run_maml(meta_train_tasks, meta_test_tasks,
                               input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM,
                               meta_steps=2, meta_lr=0.01, inner_lr=0.01, inner_steps=1)
    check_results(results, N_TEST)
    assert len(losses) == 2 + 1


def test_run_maml_both_model_types_with_time_limit():
    """Regression: run_maml must accept time_limit_s for BOTH gru and mlp.

    MLPSeqModel.meta_fit was missing the time_limit_s param, so maml+mlp crashed
    with TypeError while maml+gru worked. Guard both model types here.
    """
    meta_train_tasks = make_tasks(3, seed_offset=0)
    meta_test_tasks  = make_tasks(N_TEST, seed_offset=100)
    for mt in ("gru", "mlp"):
        results, _, losses = run_maml(meta_train_tasks, meta_test_tasks,
                                   input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM,
                                   meta_steps=2, meta_lr=0.01, inner_lr=0.01,
                                   inner_steps=1, model_type=mt, time_limit_s=60)
        check_results(results, N_TEST)


def test_run_maml_sentinel_targets():
    """Accuracy is computed only over non-sentinel timesteps."""
    meta_train_tasks = make_tasks(2, seed_offset=0)
    meta_test_tasks  = make_tasks(N_TEST, seed_offset=100)
    for t in meta_test_tasks:
        t["y_val"][:, ::2] = -100
    results, _, losses = run_maml(meta_train_tasks, meta_test_tasks,
                               input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM,
                               meta_steps=2, meta_lr=0.01, inner_lr=0.01, inner_steps=1)
    check_results(results, N_TEST)
    assert len(losses) == 2 + 1


# ---------------------------------------------------------------------------
# run_joint
# ---------------------------------------------------------------------------

def test_run_joint_returns_valid_accuracy():
    meta_train_tasks = make_tasks(3, seed_offset=0)
    meta_test_tasks  = make_tasks(N_TEST, seed_offset=100)
    results, _, losses = run_joint(meta_train_tasks, meta_test_tasks,
                                input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM,
                                train_steps=2, lr=0.01)
    check_results(results, N_TEST)
    assert len(losses) == 2 + 1


def test_run_joint_sentinel_targets():
    meta_train_tasks = make_tasks(2, seed_offset=0)
    meta_test_tasks  = make_tasks(N_TEST, seed_offset=100)
    for t in meta_test_tasks:
        t["y_val"][:, ::2] = -100
    results, _, losses = run_joint(meta_train_tasks, meta_test_tasks,
                                input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM,
                                train_steps=2, lr=0.01)
    check_results(results, N_TEST)
    assert len(losses) == 2 + 1


# ---------------------------------------------------------------------------
# run_pretrained_1step
# ---------------------------------------------------------------------------

def test_run_pretrained_1step_returns_valid_accuracy():
    meta_train_tasks = make_tasks(3, seed_offset=0)
    meta_test_tasks  = make_tasks(N_TEST, seed_offset=100)
    results, _, losses = run_pretrained_1step(meta_train_tasks, meta_test_tasks,
                                           input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM,
                                           train_steps=2, lr=0.01, inner_lr=0.01)
    check_results(results, N_TEST)
    assert len(losses) == 2 + 1


def test_run_pretrained_1step_sentinel_targets():
    meta_train_tasks = make_tasks(2, seed_offset=0)
    meta_test_tasks  = make_tasks(N_TEST, seed_offset=100)
    for t in meta_test_tasks:
        t["y_val"][:, ::2] = -100
    results, _, losses = run_pretrained_1step(meta_train_tasks, meta_test_tasks,
                                           input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM,
                                           train_steps=2, lr=0.01, inner_lr=0.01)
    check_results(results, N_TEST)
    assert len(losses) == 2 + 1


# ---------------------------------------------------------------------------
# run_pretrained_0step
# ---------------------------------------------------------------------------

def test_run_pretrained_0step_returns_valid_accuracy():
    meta_train_tasks = make_tasks(3, seed_offset=0)
    meta_test_tasks  = make_tasks(N_TEST, seed_offset=100)
    results, _, losses = run_pretrained_0step(meta_train_tasks, meta_test_tasks,
                                           input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM,
                                           train_steps=2, lr=0.01)
    check_results(results, N_TEST)
    assert len(losses) == 2 + 1


def test_run_pretrained_0step_sentinel_targets():
    meta_train_tasks = make_tasks(2, seed_offset=0)
    meta_test_tasks  = make_tasks(N_TEST, seed_offset=100)
    for t in meta_test_tasks:
        t["y_val"][:, ::2] = -100
    results, _, losses = run_pretrained_0step(meta_train_tasks, meta_test_tasks,
                                           input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM,
                                           train_steps=2, lr=0.01)
    check_results(results, N_TEST)
    assert len(losses) == 2 + 1


# ---------------------------------------------------------------------------
# run_adam_scratch
# ---------------------------------------------------------------------------

def test_run_adam_scratch_returns_valid_accuracy():
    meta_test_tasks = make_tasks(N_TEST, seed_offset=100)
    results, _, all_losses = run_adam_scratch(meta_test_tasks,
                                           input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM,
                                           train_steps=2, lr=0.01)
    check_results(results, N_TEST)
    assert len(all_losses) == N_TEST
    for losses in all_losses:
        assert len(losses) == 2 + 1


def test_run_adam_scratch_sentinel_targets():
    meta_test_tasks = make_tasks(N_TEST, seed_offset=100)
    for t in meta_test_tasks:
        t["y_val"][:, ::2] = -100
    results, _, all_losses = run_adam_scratch(meta_test_tasks,
                                           input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM,
                                           train_steps=2, lr=0.01)
    check_results(results, N_TEST)
    assert len(all_losses) == N_TEST


# ---------------------------------------------------------------------------
# Seeded initialization
# ---------------------------------------------------------------------------

def test_build_model_same_seed_same_weights():
    """Same seed must produce identical initial weights regardless of prior RNG state."""
    device = torch.device("cpu")
    m1 = _build_model(INPUT_DIM, HIDDEN_DIM, 2, 0.0, device, "gru", seed=7)
    _ = torch.randn(1000)  # mess up global RNG between builds
    m2 = _build_model(INPUT_DIM, HIDDEN_DIM, 2, 0.0, device, "gru", seed=7)
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p1, p2)


def test_build_model_different_seeds_different_weights():
    """Different seeds must produce different initial weights."""
    device = torch.device("cpu")
    m1 = _build_model(INPUT_DIM, HIDDEN_DIM, 2, 0.0, device, "gru", seed=7)
    m2 = _build_model(INPUT_DIM, HIDDEN_DIM, 2, 0.0, device, "gru", seed=99)
    any_differ = any(not torch.equal(p1, p2)
                     for p1, p2 in zip(m1.parameters(), m2.parameters()))
    assert any_differ


def test_run_adam_scratch_learns_linear_function():
    """Model should achieve high accuracy on a linearly separable rule."""
    torch.manual_seed(0)
    seq_len = 20
    x = torch.randn(BATCH, seq_len, INPUT_DIM)
    w = torch.tensor([1.0, -1.0, 0.5, -0.5])
    y = ((x @ w) > 0).long()
    task = {"x_train": x, "y_train": y, "x_val": x, "y_val": y}
    results, _, _ = run_adam_scratch([task],
                                   input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM,
                                   train_steps=500, lr=0.01)
    acc = results[0]["accuracy"]
    assert acc > 0.9, f"Expected accuracy > 0.9 on linear rule, got {acc:.4f}"
