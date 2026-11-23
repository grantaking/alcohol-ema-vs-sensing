import argparse
import copy
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim

from alcoholmaml.maml_ts.models.gru_cell import GRUCellSeqModel
from alcoholmaml.utils.adapt import adapt_to_ts
from alcoholmaml.utils.toy_data_models import generate_multi_sine_sequence


parser = argparse.ArgumentParser()
parser.add_argument('--output-dir', default='outputs')
parser.add_argument('--n-relevant',  type=int, default=None)
parser.add_argument('--history-min', type=int, default=None)
parser.add_argument('--history-max', type=int, default=None)
parser.add_argument('--meta-steps',  type=int, default=None)
args = parser.parse_args()
os.makedirs(args.output_dir, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# ---- Parameters ---- #

SEQ_LEN       = 200
NUM_TASKS     = 50
N_SINES       = 5        # input dimension
HIDDEN_DIM    = 3
VAL_FRACTION  = 0.7
SEED_START    = 1000

META_STEPS    = 50
META_LR       = 0.1
INNER_LR      = 0.01

HISTORY_MIN   = 3        # per-task history window range
HISTORY_MAX   = 20
N_RELEVANT    = 4        # number of features that determine labels per task

# CLI overrides
if args.n_relevant  is not None: N_RELEVANT  = args.n_relevant
if args.history_min is not None: HISTORY_MIN = args.history_min
if args.history_max is not None: HISTORY_MAX = args.history_max
if args.meta_steps  is not None: META_STEPS  = args.meta_steps

NOADAPT_STEPS = 1000     # inner-loop steps for the no-MAML baseline
NOADAPT_LR    = 0.01

ADAM_LR       = 1e-2
ADAM_EPOCHS   = 1000


# ---- Helper functions and classes ---- #

def meta_task_generator(seq_len=SEQ_LEN, seed_start=SEED_START):
    """
    Infinite generator of meta tasks. Each task has a randomly sampled history
    window, a randomly sampled subset of relevant features, and a random
    changepoint where amplitudes are re-drawn to induce non-stationarity.
    """
    task_i = 0
    while True:
        rng = np.random.default_rng(seed_start + task_i)
        history = int(rng.integers(HISTORY_MIN, HISTORY_MAX + 1))
        relevant_features = rng.choice(N_SINES, size=N_RELEVANT, replace=False).tolist()
        changepoint = int(rng.integers(int(seq_len * 0.1), int(seq_len * 0.9)))
        x, y = generate_multi_sine_sequence(
            seq_len=seq_len,
            n_sines=N_SINES,
            seed=seed_start + task_i,
            amplitude_var=1.2,
            freq_dev_bound=10,
            history=history,
            relevant_features=relevant_features,
            changepoint=changepoint,
        )
        yield x, y
        task_i += 1


def split_tasks_train_val_batch(tasks, val_fraction=VAL_FRACTION):
    """
    Split each task dict into train/val along the time axis and add a batch dimension.

    Args:
        tasks: list of dicts {'x': (T, n_sines), 'y': (T,)}
        val_fraction: fraction of timesteps reserved for validation

    Returns:
        list of dicts with keys 'x_train', 'y_train', 'x_val', 'y_val',
        each of shape (1, seq_len, n_sines) or (1, seq_len).
    """
    tasks_split = []
    for task in tasks:
        x, y = task['x'], task['y']
        split_idx = int(x.shape[0] * (1 - val_fraction))
        tasks_split.append({
            'x_train': x[:split_idx, :].unsqueeze(0),
            'y_train': y[:split_idx].unsqueeze(0),
            'x_val':   x[split_idx:, :].unsqueeze(0),
            'y_val':   y[split_idx:].unsqueeze(0),
        })
    return tasks_split


class BinaryGRU(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.gru = nn.GRU(input_size=input_dim, hidden_size=hidden_dim, batch_first=True)
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        h, _ = self.gru(x)              # (batch, T, hidden)
        logits = self.classifier(h)     # (batch, T, 1)
        return logits.squeeze(-1)       # (batch, T)

    def adapt(self, x, y, lr=ADAM_LR, epochs=ADAM_EPOCHS, label='GRU', print_every=200):
        """Train in-place on (x, y) using Adam. Modifies model weights directly."""
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(self.parameters(), lr=lr)
        for epoch in range(epochs):
            optimizer.zero_grad()
            loss = criterion(self(x), y.float())
            loss.backward()
            optimizer.step()
            if epoch % print_every == 0:
                print(f"[{label}] Epoch {epoch} | Loss {loss.item():.4f}")

    def adapt_multi(self, datasets, lr=ADAM_LR, epochs=ADAM_EPOCHS, label='GRU', print_every=200):
        """Train in-place on multiple (x, y) datasets using Adam.

        Loss is averaged across datasets, computed independently per dataset so
        that datasets with different time lengths are handled correctly.

        Args:
            datasets: list of (x, y) pairs — each x is (batch, T_i, input_dim),
                      each y is (batch, T_i); T_i may differ across datasets.
        """
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(self.parameters(), lr=lr)
        for epoch in range(epochs):
            optimizer.zero_grad()
            loss = sum(criterion(self(x), y.float()) for x, y in datasets) / len(datasets)
            loss.backward()
            optimizer.step()
            if epoch % print_every == 0:
                print(f"[{label}] Epoch {epoch} | Loss {loss.item():.4f}")


def plot_heatmap(labeled_rows, title, save_path):
    """
    labeled_rows: list of (label, tensor) pairs, each tensor shape (1, seq_len) or (seq_len,)
    """
    if not isinstance(labeled_rows, list) or not all(isinstance(r, tuple) and len(r) == 2 for r in labeled_rows):
        raise ValueError("labeled_rows must be a list of (label, tensor) tuples")
    data, labels = [], []
    for label, t in labeled_rows:
        if t.ndim == 1:
            t = t.unsqueeze(0)
        data.append(t)
        labels.append(label)

    heatmap = torch.cat(data, dim=0).numpy()
    heatmap[heatmap == 1.0] = np.nan  # show label-1 entries as black

    cmap = plt.cm.bwr.copy()
    cmap.set_bad(color="black")
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(heatmap, cmap=cmap, center=0, cbar=True, ax=ax)
    plt.yticks([i + 0.5 for i in range(len(labels))], labels)
    plt.xlabel("Time step")
    plt.title(title)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()


# ---- Generate meta-training tasks ---- #

meta_task_gen = meta_task_generator()

tasks = []
for _ in range(NUM_TASKS):
    x, y = next(meta_task_gen)
    tasks.append({'x': x, 'y': y})

train_tasks = split_tasks_train_val_batch(tasks)
train_tasks   = [{k: v.to(device) for k, v in t.items()} for t in train_tasks]

# List of individual (x, y) pairs for meta-training tasks
meta_datasets = [(t['x'].unsqueeze(0).to(device), t['y'].unsqueeze(0).to(device)) for t in tasks]


# ---- Meta-training ---- #

meta_GRU         = GRUCellSeqModel(N_SINES, HIDDEN_DIM, 2).to(device)
meta_GRU_no_maml = copy.deepcopy(meta_GRU)

meta_GRU.meta_fit(tasks=train_tasks, meta_steps=META_STEPS, meta_lr=META_LR, inner_lr=INNER_LR)


# ---- Pre-train BinaryGRU on all meta-training data ---- #

pretrained_gru = BinaryGRU(N_SINES, HIDDEN_DIM).to(device)
pretrained_gru.adapt_multi(meta_datasets, lr=ADAM_LR, epochs=ADAM_EPOCHS, label='Pretrain')


# ---- Adapt to meta-test task ---- #

adapt_len = train_tasks[0]['x_train'].shape[1]
meta_test_x, meta_test_y = next(meta_task_gen)

# Shared adapt / eval split (unbatched)
adapt_x = meta_test_x[:adapt_len, :].to(device)   # (adapt_len, N_SINES)
adapt_y = meta_test_y[:adapt_len].to(device)        # (adapt_len,)
eval_x  = meta_test_x[adapt_len:, :].to(device)    # (eval_len, N_SINES)
eval_y  = meta_test_y[adapt_len:].to(device)        # (eval_len,)

# --- MAML / no-MAML (inner-loop adaptation) --- #
std_model = BinaryGRU(N_SINES, HIDDEN_DIM).to(device)

maml_result    = adapt_to_ts(meta_GRU,         [(adapt_x, adapt_y)], lr=INNER_LR)[0]
noadapt_result = adapt_to_ts(meta_GRU_no_maml, [(adapt_x, adapt_y)],
                             steps=NOADAPT_STEPS, lr=NOADAPT_LR)[0]
std_result     = adapt_to_ts(std_model,         [(adapt_x, adapt_y)])[0]

# --- (a) Joint GRU: trained on all meta-training data + adapt set together --- #
joint_gru = BinaryGRU(N_SINES, HIDDEN_DIM).to(device)
joint_gru.adapt_multi(
    meta_datasets + [(adapt_x.unsqueeze(0), adapt_y.unsqueeze(0))],
    lr=ADAM_LR, epochs=ADAM_EPOCHS, label='Joint GRU',
)

# --- (b1) Pretrained GRU + 1-step adaptation --- #
onestep_gru = copy.deepcopy(pretrained_gru)
onestep_gru.adapt(adapt_x.unsqueeze(0), adapt_y.unsqueeze(0), lr=ADAM_LR, epochs=1,
                  label='Pretrain+1-step', print_every=1)

# --- (b2) Pretrained GRU + full Adam adaptation --- #
adam_pretrained_gru = copy.deepcopy(pretrained_gru)
adam_pretrained_gru.adapt(adapt_x.unsqueeze(0), adapt_y.unsqueeze(0), lr=ADAM_LR,
                          epochs=ADAM_EPOCHS, label='Pretrain+Adam')


# ---- Inference on eval set ---- #

theta_maml    = maml_result['theta']
theta_no_maml = noadapt_result['theta']

eval_logits_maml,    _ = meta_GRU(eval_x.unsqueeze(0),        params=theta_maml)
eval_logits_no_maml, _ = meta_GRU_no_maml(eval_x.unsqueeze(0), params=theta_no_maml)

with torch.no_grad():
    std_train_probs     = torch.sigmoid(std_model(adapt_x.unsqueeze(0)))
    std_eval_probs      = torch.sigmoid(std_model(eval_x.unsqueeze(0)))
    joint_train_probs   = torch.sigmoid(joint_gru(adapt_x.unsqueeze(0)))
    joint_eval_probs    = torch.sigmoid(joint_gru(eval_x.unsqueeze(0)))
    onestep_train_probs = torch.sigmoid(onestep_gru(adapt_x.unsqueeze(0)))
    onestep_eval_probs  = torch.sigmoid(onestep_gru(eval_x.unsqueeze(0)))
    adampre_train_probs = torch.sigmoid(adam_pretrained_gru(adapt_x.unsqueeze(0)))
    adampre_eval_probs  = torch.sigmoid(adam_pretrained_gru(eval_x.unsqueeze(0)))


# ---- Plot: adaptation set ---- #

adapt_logits_maml,    _ = meta_GRU(adapt_x.unsqueeze(0),        params=theta_maml)
adapt_logits_no_maml, _ = meta_GRU_no_maml(adapt_x.unsqueeze(0), params=theta_no_maml)

plot_heatmap([
    ("y_true",          adapt_y.detach().cpu()),
    ("MAML",            torch.softmax(adapt_logits_maml.detach().cpu(), dim=2)[:, :, 1].float()),
    ("No MAML",         torch.softmax(adapt_logits_no_maml.detach().cpu(), dim=2)[:, :, 1].float()),
    ("Adam (scratch)",  std_train_probs.detach().cpu()),
    ("Joint GRU",       joint_train_probs.detach().cpu()),
    ("Pretrain+1-step", onestep_train_probs.detach().cpu()),
    ("Pretrain+Adam",   adampre_train_probs.detach().cpu()),
], title="Meta-ADAPTATION predictions vs true y",
   save_path=os.path.join(args.output_dir, "adaptation.png"))


# ---- Plot: evaluation set ---- #

plot_heatmap([
    ("y_true",          eval_y.detach().cpu()),
    ("MAML",            torch.softmax(eval_logits_maml.detach().cpu(), dim=2)[:, :, 1].float()),
    ("No MAML",         torch.softmax(eval_logits_no_maml.detach().cpu(), dim=2)[:, :, 1].float()),
    ("Adam (scratch)",  std_eval_probs.detach().cpu()),
    ("Joint GRU",       joint_eval_probs.detach().cpu()),
    ("Pretrain+1-step", onestep_eval_probs.detach().cpu()),
    ("Pretrain+Adam",   adampre_eval_probs.detach().cpu()),
], title="Meta-EVALUATION predictions vs true y",
   save_path=os.path.join(args.output_dir, "evaluation.png"))
