"""
Adaptation method wrappers for the LOO experiment.

Each run_* function accepts a list of meta-train task dicts and a single
meta-test task dict, trains / adapts a model, and returns a dict of held-out
metrics (accuracy, f1) on the meta-test query set.
"""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from alcoholmaml.maml_ts.models.gru_cell import GRUCellSeqModel
from alcoholmaml.maml_ts.models.mlp import MLPSeqModel


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _build_model(input_dim: int, hidden_dim: int, num_classes: int,
                 dropout_p: float, device: torch.device,
                 model_type: str = "gru", seed: int = 0):
    """Build a GRU or MLP model. model_type: 'gru' | 'mlp'"""
    torch.manual_seed(seed)
    if model_type == "mlp":
        return MLPSeqModel(input_dim=input_dim, hidden_dim=hidden_dim,
                           num_classes=num_classes, dropout_p=dropout_p).to(device)
    return GRUCellSeqModel(input_dim=input_dim, hidden_dim=hidden_dim,
                           num_classes=num_classes, dropout_p=dropout_p).to(device)


def _metrics(logits: torch.Tensor, targets: torch.Tensor,
             ignore_index: int = -100) -> dict:
    """
    Compute accuracy, F1 for class 1 (drinking), and ROC-AUC over valid timesteps.
    Only implemented for binary classification (num_classes == 2).

    logits:  (batch, seq_len, num_classes)
    targets: (batch, seq_len) — ignore_index marks missing labels
    """
    if logits.shape[-1] != 2:
        raise NotImplementedError("_metrics only supports binary classification (num_classes=2)")

    valid = (targets != ignore_index).flatten()
    t     = targets.flatten()[valid]
    preds = logits.argmax(dim=-1).flatten()[valid]
    probs = torch.softmax(logits.flatten(0, 1)[valid], dim=-1)[:, 1]

    accuracy = (preds == t).float().mean().item()

    # F1 for class 1
    tp = ((preds == 1) & (t == 1)).sum().float()
    fp = ((preds == 1) & (t == 0)).sum().float()
    fn = ((preds == 0) & (t == 1)).sum().float()
    precision = tp / (tp + fp) if (tp + fp) > 0 else torch.tensor(0.0)
    recall    = tp / (tp + fn) if (tp + fn) > 0 else torch.tensor(0.0)
    denom = precision + recall
    f1 = (2 * precision * recall / denom).item() if denom > 0 else 0.0

    # ROC-AUC: explicit loop over unique thresholds
    # nan if only one class present (AUC undefined)
    t_np = t.cpu().numpy()
    p_np = probs.cpu().detach().numpy()
    if len(np.unique(t_np)) < 2:
        auc = float("nan")
    else:
        n_pos = t_np.sum()
        n_neg = len(t_np) - n_pos
        thresholds = np.unique(p_np)[::-1]  # descending: high threshold first
        tpr_list = [0.0]
        fpr_list = [0.0]
        for thresh in thresholds:
            pred_pos = p_np >= thresh
            tpr_list.append((pred_pos & (t_np == 1)).sum() / n_pos)
            fpr_list.append((pred_pos & (t_np == 0)).sum() / n_neg)
        tpr_list.append(1.0)
        fpr_list.append(1.0)
        auc = float(np.trapezoid(tpr_list, fpr_list))

    return {"accuracy": accuracy, "f1": f1, "auc": auc}


def _collect_preds(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
) -> dict[str, np.ndarray]:
    """Per-timestep predictions for all timesteps, mirroring _metrics signature.

    logits:  (batch, seq_len, num_classes)  — same as _metrics
    targets: (batch, seq_len)               — same as _metrics; ignore_index marks missing/padded

    Returns arrays of length batch*seq_len (all timesteps, including ignore_index rows).
    Rows where y_true == ignore_index are genuine missing labels or chunk-padding phantoms;
    phantoms appear as extra rows beyond y_query.csv length and can be dropped by row count."""
    flat_probs = torch.softmax(logits.flatten(0, 1), dim=-1).cpu().detach().numpy()
    return {
        "y_true":   targets.flatten().cpu().numpy(),
        "y_pred":   flat_probs.argmax(axis=-1),
        "y_prob_0": flat_probs[:, 0],
        "y_prob_1": flat_probs[:, 1],
    }


def _to_device(task: dict, device: torch.device) -> dict:
    return {k: v.to(device) for k, v in task.items()}


def _chunk_task(task: dict, chunk_size: int) -> dict:
    """
    Reshape (1, T, D) / (1, T) sequences into (n_chunks, chunk_size, ...).
    A partial final chunk is padded: zeros in x, -100 in y, False in y_valid.
    If T < chunk_size the task is returned unchanged.
    """
    out = {k: v for k, v in task.items()}
    for x_key, y_key, yv_key in (
        ("x_train", "y_train", "y_train_valid"),
        ("x_val",   "y_val",   "y_val_valid"),
    ):
        x, y, yv = task[x_key], task[y_key], task[yv_key]
        T = x.shape[1]
        if T < chunk_size:
            continue
        n_full    = T // chunk_size
        remainder = T % chunk_size
        chunks_x  = [x[:,  i*chunk_size:(i+1)*chunk_size, :] for i in range(n_full)]
        chunks_y  = [y[:,  i*chunk_size:(i+1)*chunk_size]    for i in range(n_full)]
        chunks_yv = [yv[:, i*chunk_size:(i+1)*chunk_size]    for i in range(n_full)]
        if remainder > 0:
            pad = chunk_size - remainder
            chunks_x.append( F.pad(x[:,  n_full*chunk_size:, :], (0, 0, 0, pad)))
            chunks_y.append( F.pad(y[:,  n_full*chunk_size:],    (0, pad), value=-100))
            chunks_yv.append(F.pad(yv[:, n_full*chunk_size:],    (0, pad), value=False))
        out[x_key]  = torch.cat(chunks_x,  dim=0)
        out[y_key]  = torch.cat(chunks_y,  dim=0)
        out[yv_key] = torch.cat(chunks_yv, dim=0)
    return out


def _check_converged(losses: list[float], label: str,
                     window_frac: float = 0.2, tol: float = 1e-3) -> bool:
    """Return True if loss has stabilized, False otherwise. Prints a warning if not converged.
    Returns False without warning if fewer than 5 loss values (not assessable)."""
    if len(losses) < 5:
        return False
    n = max(2, int(len(losses) * window_frac))
    tail = losses[-n:]
    spread = max(tail) - min(tail)
    converged = spread <= tol
    if not converged:
        print(
            f"  [convergence] WARNING ({label}): loss range in last {n} steps "
            f"= {spread:.4f} > tol={tol} (final={losses[-1]:.4f}). "
            "Consider increasing train_steps / meta_steps."
        )
    return converged


# ---------------------------------------------------------------------------
# MAML
# ---------------------------------------------------------------------------

def run_maml(
    meta_train_tasks: list[dict],
    meta_test_tasks: list[dict],
    input_dim: int,
    hidden_dim: int = 32,
    num_classes: int = 2,
    meta_steps: int = 200,
    meta_lr: float = 0.01,
    inner_lr: float = 0.01,
    inner_steps: int = 1,
    weight_decay: float = 0.01,
    dropout_p: float = 0.5,
    model_type: str = "gru",
    device: torch.device = torch.device("cpu"),
    seed: int = 0,
    chunk_size: int | None = None,
    time_limit_s: float | None = None,
) -> list[dict]:
    """
    Meta-train with MAML on meta_train_tasks, then adapt and evaluate on each
    task in meta_test_tasks. Returns one metrics dict per test task.

    time_limit_s: wall-clock cap (seconds) on meta-training; None = no limit.
    """
    model = _build_model(input_dim, hidden_dim, num_classes, dropout_p, device, model_type, seed)
    train_tasks = [_to_device(t, device) for t in meta_train_tasks]
    if chunk_size is not None:
        train_tasks = [_chunk_task(t, chunk_size) for t in train_tasks]

    model.train()
    loss_history = model.meta_fit(
        train_tasks,
        meta_steps=meta_steps,
        meta_lr=meta_lr,
        inner_lr=inner_lr,
        inner_steps=inner_steps,
        weight_decay=weight_decay,
        time_limit_s=time_limit_s,
    )
    converged = _check_converged(loss_history.tolist(), label="maml")

    results = []
    preds_list = []
    model.eval()
    for task in meta_test_tasks:
        test = _to_device(task, device)
        if chunk_size is not None:
            test = _chunk_task(test, chunk_size)
        adapted_params = model.inner_loop(test["x_train"], test["y_train"],
                                          lr=inner_lr, steps=inner_steps)
        with torch.no_grad():
            logits, _ = model(test["x_val"], params=adapted_params)
        metrics = _metrics(logits, test["y_val"])
        metrics["converged"] = converged
        results.append(metrics)
        preds_list.append(_collect_preds(logits, test["y_val"]))
    return results, preds_list, loss_history.tolist()


# ---------------------------------------------------------------------------
# Joint GRU (pretrain on all meta-train data, then fine-tune on test support)
# ---------------------------------------------------------------------------

def run_joint(
    meta_train_tasks: list[dict],
    meta_test_tasks: list[dict],
    input_dim: int,
    hidden_dim: int = 32,
    num_classes: int = 2,
    train_steps: int = 200,
    lr: float = 0.01,
    weight_decay: float = 0.01,
    dropout_p: float = 0.5,
    model_type: str = "gru",
    device: torch.device = torch.device("cpu"),
    seed: int = 0,
    chunk_size: int | None = None,
    time_limit_s: float | None = None,
) -> list[dict]:
    """
    Train jointly on all meta-train participants (full sequences) plus all
    meta-test support sets, then evaluate on each meta-test query set.
    No separate fine-tuning step.
    model_type: 'gru' (temporal) | 'mlp' (non-temporal, per-timestep independent)
    """
    model = _build_model(input_dim, hidden_dim, num_classes, dropout_p, device, model_type, seed)
    train_tasks = [_to_device(t, device) for t in meta_train_tasks]
    test_tasks  = [_to_device(t, device) for t in meta_test_tasks]
    if chunk_size is not None:
        train_tasks = [_chunk_task(t, chunk_size) for t in train_tasks]
        test_tasks  = [_chunk_task(t, chunk_size) for t in test_tasks]

    all_sequences = []
    for task in train_tasks:
        cat_dim = 0 if chunk_size is not None else 1
        x = torch.cat([task["x_train"], task["x_val"]], dim=cat_dim)
        y = torch.cat([task["y_train"], task["y_val"]], dim=cat_dim)
        all_sequences.append((x, y))
    for test in test_tasks:
        all_sequences.append((test["x_train"], test["y_train"]))

    model.train()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    losses = []
    t0 = time.perf_counter()
    for _ in range(train_steps):
        if time_limit_s is not None and (time.perf_counter() - t0) > time_limit_s:
            break
        optimizer.zero_grad()
        loss = sum(
            model.compute_loss(model(x)[0], y) for x, y in all_sequences
        ) / len(all_sequences)
        losses.append(loss.item())
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        final_loss = sum(
            model.compute_loss(model(x)[0], y) for x, y in all_sequences
        ) / len(all_sequences)
        losses.append(final_loss.item())
    converged = _check_converged(losses, label=f"joint/{model_type}")

    results = []
    preds_list = []
    model.eval()
    for test in test_tasks:
        with torch.no_grad():
            logits, _ = model(test["x_val"])
        metrics = _metrics(logits, test["y_val"])
        metrics["converged"] = converged
        results.append(metrics)
        preds_list.append(_collect_preds(logits, test["y_val"]))
    return results, preds_list, losses


# ---------------------------------------------------------------------------
# Pretrained + 0 steps (no adaptation)
# ---------------------------------------------------------------------------

def run_pretrained_0step(
    meta_train_tasks: list[dict],
    meta_test_tasks: list[dict],
    input_dim: int,
    hidden_dim: int = 32,
    num_classes: int = 2,
    train_steps: int = 200,
    lr: float = 0.01,
    weight_decay: float = 0.01,
    dropout_p: float = 0.5,
    model_type: str = "gru",
    device: torch.device = torch.device("cpu"),
    seed: int = 0,
    chunk_size: int | None = None,
    time_limit_s: float | None = None,
) -> list[dict]:
    """
    Pretrain jointly on meta-train full sequences (no test support), then
    evaluate directly on each meta-test query set without any adaptation step.
    model_type: 'gru' (temporal) | 'mlp' (non-temporal, per-timestep independent)
    """
    model = _build_model(input_dim, hidden_dim, num_classes, dropout_p, device, model_type, seed)
    train_tasks = [_to_device(t, device) for t in meta_train_tasks]
    test_tasks  = [_to_device(t, device) for t in meta_test_tasks]
    if chunk_size is not None:
        train_tasks = [_chunk_task(t, chunk_size) for t in train_tasks]
        test_tasks  = [_chunk_task(t, chunk_size) for t in test_tasks]

    all_sequences = []
    for task in train_tasks:
        cat_dim = 0 if chunk_size is not None else 1
        x = torch.cat([task["x_train"], task["x_val"]], dim=cat_dim)
        y = torch.cat([task["y_train"], task["y_val"]], dim=cat_dim)
        all_sequences.append((x, y))

    model.train()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    losses = []
    t0 = time.perf_counter()
    for _ in range(train_steps):
        if time_limit_s is not None and (time.perf_counter() - t0) > time_limit_s:
            break
        optimizer.zero_grad()
        loss = sum(
            model.compute_loss(model(x)[0], y) for x, y in all_sequences
        ) / len(all_sequences)
        losses.append(loss.item())
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        final_loss = sum(
            model.compute_loss(model(x)[0], y) for x, y in all_sequences
        ) / len(all_sequences)
        losses.append(final_loss.item())
    converged = _check_converged(losses, label=f"pretrained_0step/{model_type}")

    results = []
    preds_list = []
    model.eval()
    for test in test_tasks:
        with torch.no_grad():
            logits, _ = model(test["x_val"])
        metrics = _metrics(logits, test["y_val"])
        metrics["converged"] = converged
        results.append(metrics)
        preds_list.append(_collect_preds(logits, test["y_val"]))
    return results, preds_list, losses


# ---------------------------------------------------------------------------
# Pretrained + 1 step
# ---------------------------------------------------------------------------

def run_pretrained_1step(
    meta_train_tasks: list[dict],
    meta_test_tasks: list[dict],
    input_dim: int,
    hidden_dim: int = 32,
    num_classes: int = 2,
    train_steps: int = 200,
    lr: float = 0.01,
    inner_lr: float = 0.01,
    weight_decay: float = 0.01,
    dropout_p: float = 0.5,
    model_type: str = "gru",
    device: torch.device = torch.device("cpu"),
    seed: int = 0,
    chunk_size: int | None = None,
    time_limit_s: float | None = None,
) -> list[dict]:
    """
    Pretrain jointly on meta-train full sequences (no test support), then for
    each test task take exactly 1 vanilla gradient step on its support set and
    evaluate on its query set. Each fine-tune is on a fresh copy of the pretrained
    model so tasks don't interfere with each other.
    model_type: 'gru' (temporal) | 'mlp' (non-temporal, per-timestep independent)
    """
    model = _build_model(input_dim, hidden_dim, num_classes, dropout_p, device, model_type, seed)
    train_tasks = [_to_device(t, device) for t in meta_train_tasks]
    test_tasks  = [_to_device(t, device) for t in meta_test_tasks]
    if chunk_size is not None:
        train_tasks = [_chunk_task(t, chunk_size) for t in train_tasks]
        test_tasks  = [_chunk_task(t, chunk_size) for t in test_tasks]

    all_sequences = []
    for task in train_tasks:
        cat_dim = 0 if chunk_size is not None else 1
        x = torch.cat([task["x_train"], task["x_val"]], dim=cat_dim)
        y = torch.cat([task["y_train"], task["y_val"]], dim=cat_dim)
        all_sequences.append((x, y))

    model.train()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    losses = []
    t0 = time.perf_counter()
    for _ in range(train_steps):
        if time_limit_s is not None and (time.perf_counter() - t0) > time_limit_s:
            break
        optimizer.zero_grad()
        loss = sum(
            model.compute_loss(model(x)[0], y) for x, y in all_sequences
        ) / len(all_sequences)
        losses.append(loss.item())
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        final_loss = sum(
            model.compute_loss(model(x)[0], y) for x, y in all_sequences
        ) / len(all_sequences)
        losses.append(final_loss.item())
    converged = _check_converged(losses, label=f"pretrained_1step/{model_type}")

    results = []
    preds_list = []
    for test in test_tasks:
        # deep-copy so each test task's fine-tune doesn't affect the others
        m = copy.deepcopy(model)
        m.eval()
        logits, _ = m(test["x_train"])
        loss = m.compute_loss(logits, test["y_train"])
        grads = torch.autograd.grad(loss, m.parameters())
        with torch.no_grad():
            for p, g in zip(m.parameters(), grads):
                p -= inner_lr * g
        with torch.no_grad():
            logits, _ = m(test["x_val"])
        metrics = _metrics(logits, test["y_val"])
        metrics["converged"] = converged
        results.append(metrics)
        preds_list.append(_collect_preds(logits, test["y_val"]))
    return results, preds_list, losses


# ---------------------------------------------------------------------------
# Method dispatcher
# ---------------------------------------------------------------------------

VALID_MODEL_TYPES = {"gru", "mlp"}


def run_method(
    method: str,
    model_type: str,
    meta_train_tasks: list[dict],
    meta_test_tasks: list[dict],
    input_dim: int,
    cfg: dict,
    device: torch.device,
) -> list[dict]:
    """
    Dispatch to the appropriate run_* function.

    meta_test_tasks is a list of task dicts; returns one metrics dict per task.
    For a single test participant, pass [task] and index result[0].

    cfg must contain: hidden_dim, dropout, weight_decay, meta_lr, and either
    meta_steps (for maml) or train_steps (for all other methods). inner_lr is
    required for maml and pretrained_1step.
    """
    if model_type not in VALID_MODEL_TYPES:
        raise ValueError(f"Invalid model_type '{model_type}'. Must be one of {VALID_MODEL_TYPES}.")

    common = dict(
        input_dim=input_dim,
        hidden_dim=cfg["hidden_dim"],
        weight_decay=cfg["weight_decay"],
        dropout_p=cfg["dropout"],
        model_type=model_type,
        device=device,
        seed=cfg["torch_seed"],
        chunk_size=cfg.get("chunk_size", None) if model_type == "gru" else None,
        time_limit_s=cfg.get("time_limit_s", None),
    )
    if method == "maml":
        results, preds_list, _ = run_maml(
            meta_train_tasks, meta_test_tasks,
            meta_steps=cfg["meta_steps"],
            meta_lr=cfg["meta_lr"],
            inner_lr=cfg["inner_lr"],
            inner_steps=cfg.get("inner_steps", 1),
            **common,
        )
    elif method == "joint":
        results, preds_list, _ = run_joint(
            meta_train_tasks, meta_test_tasks,
            train_steps=cfg["train_steps"],
            lr=cfg["meta_lr"],
            **common,
        )
    elif method == "pretrained_0step":
        results, preds_list, _ = run_pretrained_0step(
            meta_train_tasks, meta_test_tasks,
            train_steps=cfg["train_steps"],
            lr=cfg["meta_lr"],
            **common,
        )
    elif method == "pretrained_1step":
        results, preds_list, _ = run_pretrained_1step(
            meta_train_tasks, meta_test_tasks,
            train_steps=cfg["train_steps"],
            lr=cfg["meta_lr"],
            inner_lr=cfg["inner_lr"],
            **common,
        )
    elif method == "adam_scratch":
        results, preds_list, _ = run_adam_scratch(
            meta_test_tasks,
            train_steps=cfg["train_steps"],
            lr=cfg["meta_lr"],
            **common,
        )
    else:
        raise ValueError(f"Unknown method '{method}'.")
    return results, preds_list


# ---------------------------------------------------------------------------
# Adam from scratch (no meta-learning baseline)
# ---------------------------------------------------------------------------

def run_adam_scratch(
    meta_test_tasks: list[dict],
    input_dim: int,
    hidden_dim: int = 32,
    num_classes: int = 2,
    train_steps: int = 200,
    lr: float = 0.01,
    weight_decay: float = 0.01,
    dropout_p: float = 0.5,
    model_type: str = "gru",
    device: torch.device = torch.device("cpu"),
    seed: int = 0,
    chunk_size: int | None = None,
    time_limit_s: float | None = None,
) -> list[dict]:
    """
    For each test task, train from scratch on its support set using Adam and
    evaluate on its query set. No meta-learning; each task gets its own model.
    model_type: 'gru' (temporal) | 'mlp' (non-temporal, per-timestep independent)
    """
    results = []
    preds_list = []
    all_losses = []
    # Split the wall-clock cap evenly across test tasks so each task trains for a
    # bounded, equal share (total stays ~time_limit_s).
    per_task_limit = time_limit_s / len(meta_test_tasks) if time_limit_s and meta_test_tasks else None
    for task in meta_test_tasks:
        model = _build_model(input_dim, hidden_dim, num_classes, dropout_p, device, model_type, seed)
        test = _to_device(task, device)
        if chunk_size is not None:
            test = _chunk_task(test, chunk_size)

        model.train()
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        losses = []
        t0 = time.perf_counter()
        for _ in range(train_steps):
            if per_task_limit is not None and (time.perf_counter() - t0) > per_task_limit:
                break
            optimizer.zero_grad()
            logits, _ = model(test["x_train"])
            loss = model.compute_loss(logits, test["y_train"])
            losses.append(loss.item())
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            logits, _ = model(test["x_train"])
            final_loss = model.compute_loss(logits, test["y_train"])
            losses.append(final_loss.item())
        converged = _check_converged(losses, label=f"adam_scratch/{model_type}")
        all_losses.append(losses)

        model.eval()
        with torch.no_grad():
            logits, _ = model(test["x_val"])
        metrics = _metrics(logits, test["y_val"])
        metrics["converged"] = converged
        results.append(metrics)
        preds_list.append(_collect_preds(logits, test["y_val"]))
    return results, preds_list, all_losses
