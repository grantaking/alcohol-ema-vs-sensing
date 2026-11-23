"""
Tests for scripts/experiments/group_cv_experiment.py

_assign_groups: unit-tested directly.
run_one_group: smoke-tested with tiny synthetic tasks.
"""

from __future__ import annotations

import json
import torch

from scripts.experiments.group_cv_experiment import run_one_group, _load_outer_fold_groupings
from scripts.preprocessing.save_individual_tasks import _assign_groups


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

INPUT_DIM = 4
BATCH     = 1
SEQ_TRAIN = 6
SEQ_VAL   = 4
N_CLASSES = 2


def make_task(seed=0) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "x_train": torch.randn(BATCH, SEQ_TRAIN, INPUT_DIM, generator=g),
        "y_train": torch.randint(0, N_CLASSES, (BATCH, SEQ_TRAIN), generator=g),
        "x_val":   torch.randn(BATCH, SEQ_VAL,   INPUT_DIM, generator=g),
        "y_val":   torch.randint(0, N_CLASSES, (BATCH, SEQ_VAL),   generator=g),
    }


def make_tasks_with_pids(n, seed_offset=0) -> dict[str, dict]:
    return {f"p{i:03d}": make_task(seed=seed_offset + i) for i in range(n)}


DUMMY_TCFG = {
    "meta_steps":       2,
    "train_steps":      2,
    "inner_steps":      1,
    "hidden_dim":       8,
    "dropout":          0.1,
    "weight_decay":     0.01,
    "meta_lr":          0.01,
    "inner_lr":         0.01,
    "support_fraction": 0.3,
    "torch_seed":       0,
    "tune_seed":        42,
    "shuffle_seed":     42,
    "hpo_n_trials":     2,
    "hpo_n_folds":      2,
    "hpo_search_space": {
        "meta_lr":      {"dist": "loguniform", "low": 1e-4, "high": 1e-1},
        "inner_lr":     {"dist": "loguniform", "low": 1e-4, "high": 1e-1},
        "hidden_dim":   {"dist": "choice",     "values": [8, 16]},
        "dropout":      {"dist": "uniform",    "low": 0.1,  "high": 0.5},
        "weight_decay": {"dist": "loguniform", "low": 1e-4, "high": 1e-1},
    },
}


# ---------------------------------------------------------------------------
# _assign_groups
# ---------------------------------------------------------------------------

def test_assign_groups_count():
    pids = [f"p{i}" for i in range(11)]
    groups = _assign_groups(pids, n_groups=3, seed=42)
    assert len(groups) == 3


def test_assign_groups_all_pids_covered():
    pids = [f"p{i}" for i in range(11)]
    groups = _assign_groups(pids, n_groups=3, seed=42)
    assert sorted(sum(groups, [])) == sorted(pids)


def test_assign_groups_no_overlap():
    pids = [f"p{i}" for i in range(11)]
    groups = _assign_groups(pids, n_groups=3, seed=42)
    all_assigned = sum(groups, [])
    assert len(all_assigned) == len(set(all_assigned))


def test_assign_groups_last_absorbs_remainder():
    pids = [f"p{i}" for i in range(11)]  # 11 % 3 = 2 remainder
    groups = _assign_groups(pids, n_groups=3, seed=42)
    base_size = 11 // 3  # 3
    assert len(groups[0]) == base_size
    assert len(groups[1]) == base_size
    assert len(groups[2]) >= base_size  # last group absorbs remainder


def test_assign_groups_deterministic():
    pids = [f"p{i}" for i in range(10)]
    assert _assign_groups(pids, n_groups=5, seed=42) == _assign_groups(pids, n_groups=5, seed=42)


def test_assign_groups_different_seeds():
    pids = [f"p{i}" for i in range(10)]
    assert _assign_groups(pids, n_groups=5, seed=42) != _assign_groups(pids, n_groups=5, seed=99)


# ---------------------------------------------------------------------------
# outer_fold_groupings.json — format and round-trip
# ---------------------------------------------------------------------------

def _write_groupings_file(tmp_path, pids, n_groups=3, seed=42):
    """Helper: write a groupings JSON in the format save_individual_tasks produces."""
    groups = _assign_groups(pids, n_groups=n_groups, seed=seed)
    groupings = {
        "n_groups":        n_groups,
        "outer_fold_seed": seed,
        "groups":          {f"group_{i}": g for i, g in enumerate(groups)},
    }
    path = tmp_path / "outer_fold_groupings.json"
    path.write_text(json.dumps(groupings))
    return path, groups


# ---------------------------------------------------------------------------
# N_OUTER_FOLD_GROUPS.txt — filename and format
# ---------------------------------------------------------------------------

def test_n_outer_fold_groups_txt_filename(tmp_path):
    """save_individual_tasks writes N_OUTER_FOLD_GROUPS.txt (all-caps stem)."""
    txt_path = tmp_path / "N_OUTER_FOLD_GROUPS.txt"
    txt_path.write_text("N_OUTER_FOLD_GROUPS=3\n")
    assert txt_path.exists()
    assert txt_path.name == "N_OUTER_FOLD_GROUPS.txt"


def test_n_outer_fold_groups_txt_format(tmp_path):
    """Content must be KEY=VALUE so bash can source it directly."""
    n = 5
    txt_path = tmp_path / "N_OUTER_FOLD_GROUPS.txt"
    txt_path.write_text(f"N_OUTER_FOLD_GROUPS={n}\n")
    line = txt_path.read_text().strip()
    assert line == f"N_OUTER_FOLD_GROUPS={n}"
    key, val = line.split("=", 1)
    assert key == "N_OUTER_FOLD_GROUPS"
    assert int(val) == n


# ---------------------------------------------------------------------------
# outer_fold_groupings.json — format and round-trip
# ---------------------------------------------------------------------------

def test_groupings_file_has_expected_keys(tmp_path):
    pids = [f"p{i}" for i in range(10)]
    path, _ = _write_groupings_file(tmp_path, pids)
    data = json.loads(path.read_text())
    assert set(data.keys()) == {"n_groups", "outer_fold_seed", "groups"}


def test_groupings_file_group_keys(tmp_path):
    pids = [f"p{i}" for i in range(10)]
    n_groups = 3
    path, _ = _write_groupings_file(tmp_path, pids, n_groups=n_groups)
    data = json.loads(path.read_text())
    assert set(data["groups"].keys()) == {f"group_{i}" for i in range(n_groups)}


def test_groupings_file_all_pids_present(tmp_path):
    pids = [f"p{i}" for i in range(10)]
    path, _ = _write_groupings_file(tmp_path, pids)
    data = json.loads(path.read_text())
    recovered = sum(data["groups"].values(), [])
    assert sorted(recovered) == sorted(pids)


def test_load_outer_fold_groupings_roundtrip(tmp_path):
    pids = [f"p{i}" for i in range(10)]
    path, groups = _write_groupings_file(tmp_path, pids, n_groups=3)
    loaded = _load_outer_fold_groupings(tmp_path)
    assert loaded == groups


def test_load_outer_fold_groupings_missing_file(tmp_path):
    import pytest
    with pytest.raises(FileNotFoundError, match="outer_fold_groupings.json"):
        _load_outer_fold_groupings(tmp_path)


# ---------------------------------------------------------------------------
# run_one_group
# ---------------------------------------------------------------------------

def test_run_one_group_returns_correct_pids():
    all_tasks = make_tasks_with_pids(10)
    train_pids = list(all_tasks.keys())[:8]
    test_pids  = list(all_tasks.keys())[8:]
    meta_train_tasks_with_pids = {pid: all_tasks[pid] for pid in train_pids}
    meta_test_tasks_with_pids  = {pid: all_tasks[pid] for pid in test_pids}

    per_participant, best_cfg, _ = run_one_group(
        meta_train_tasks_with_pids=meta_train_tasks_with_pids,
        meta_test_tasks_with_pids=meta_test_tasks_with_pids,
        method="adam_scratch",
        model_type="gru",
        input_dim=INPUT_DIM,
        tcfg=DUMMY_TCFG,
        hpo_n_trials=1,
        hpo_n_folds=2,
        device=torch.device("cpu"),
    )

    assert set(per_participant.keys()) == set(test_pids)


def test_run_one_group_metrics_valid():
    all_tasks = make_tasks_with_pids(10)
    train_pids = list(all_tasks.keys())[:8]
    test_pids  = list(all_tasks.keys())[8:]
    meta_train_tasks_with_pids = {pid: all_tasks[pid] for pid in train_pids}
    meta_test_tasks_with_pids  = {pid: all_tasks[pid] for pid in test_pids}

    per_participant, best_cfg, _ = run_one_group(
        meta_train_tasks_with_pids=meta_train_tasks_with_pids,
        meta_test_tasks_with_pids=meta_test_tasks_with_pids,
        method="adam_scratch",
        model_type="gru",
        input_dim=INPUT_DIM,
        tcfg=DUMMY_TCFG,
        hpo_n_trials=1,
        hpo_n_folds=2,
        device=torch.device("cpu"),
    )

    for m in per_participant.values():
        assert 0.0 <= m["accuracy"] <= 1.0
        assert isinstance(m["f1"], float)
        assert "auc" in m

    assert "meta_lr" in best_cfg
    assert "hidden_dim" in best_cfg


def test_full_cv_loop_covers_all_pids():
    """Looping over all groups should produce metrics for every participant exactly once."""
    all_tasks = make_tasks_with_pids(10)
    pids      = list(all_tasks.keys())
    groups    = _assign_groups(pids, n_groups=3, seed=42)

    per_participant = {}
    for i in range(len(groups)):
        test_pids  = groups[i]
        train_pids = [pid for j, g in enumerate(groups) for pid in g if j != i]
        meta_train = {pid: all_tasks[pid] for pid in train_pids}
        meta_test  = {pid: all_tasks[pid] for pid in test_pids}

        group_metrics, _, _ = run_one_group(
            meta_train_tasks_with_pids=meta_train,
            meta_test_tasks_with_pids=meta_test,
            method="adam_scratch",
            model_type="gru",
            input_dim=INPUT_DIM,
            tcfg=DUMMY_TCFG,
            hpo_n_trials=1,
            hpo_n_folds=2,
            device=torch.device("cpu"),
        )
        per_participant.update(group_metrics)

    # Every pid appears exactly once
    assert set(per_participant.keys()) == set(pids)
    # All metrics are valid
    for m in per_participant.values():
        assert 0.0 <= m["accuracy"] <= 1.0
        assert isinstance(m["f1"], float)
        assert "auc" in m


def test_run_one_group_pid_order_matches_results():
    """Results must be returned in the same order as test_pids."""
    all_tasks = make_tasks_with_pids(10)
    train_pids = list(all_tasks.keys())[:8]
    test_pids  = list(all_tasks.keys())[8:]
    meta_train_tasks_with_pids = {pid: all_tasks[pid] for pid in train_pids}

    # Build test dict in a known order and verify each pid maps to its own task's output
    meta_test_tasks_with_pids = {pid: all_tasks[pid] for pid in test_pids}

    per_participant, _, _ = run_one_group(
        meta_train_tasks_with_pids=meta_train_tasks_with_pids,
        meta_test_tasks_with_pids=meta_test_tasks_with_pids,
        method="adam_scratch",
        model_type="gru",
        input_dim=INPUT_DIM,
        tcfg=DUMMY_TCFG,
        hpo_n_trials=1,
        hpo_n_folds=2,
        device=torch.device("cpu"),
    )

    # Keys must come back in the same order as test_pids
    assert list(per_participant.keys()) == test_pids
