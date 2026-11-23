"""
Benchmark: does 7-day chunking reduce GRU training time?

Compares wall-clock training time for:
  - MLP  (no chunking — baseline)
  - GRU  chunk_size=None (full BPTT)
  - GRU  chunk_size=7

Uses synthetic data — no real data files needed.

Usage:
    conda run -n alcoholmaml --no-capture-output \\
        python tests/benchmark_chunking.py

    # more realistic scale
    python tests/benchmark_chunking.py --n-ppts 20 --train-steps 100 --seq-len 100
"""

from __future__ import annotations

import argparse
import time

import torch

from alcoholmaml.experiments.methods import run_joint


def make_tasks(n: int, seq_len: int, input_dim: int,
               support_frac: float = 0.3, seed: int = 0) -> list[dict]:
    """
    Synthetic tasks with a learnable weekly drinking pattern.
    The first feature encodes day-of-week (0..6) as a sine wave.
    Each participant has a random per-person bias.
    Labels: drink on Friday/Saturday (indices 4/5) + per-person bias + noise.
    """
    rng = torch.Generator().manual_seed(seed)
    n_support = max(1, int(seq_len * support_frac))
    n_query   = seq_len - n_support

    def _make_sequence(length: int, day_offset: int, bias: float) -> tuple[torch.Tensor, torch.Tensor]:
        days = torch.arange(day_offset, day_offset + length) % 7
        # first feature: sine of day-of-week (captures weekly rhythm)
        dow_signal = torch.sin(2 * 3.14159 * days.float() / 7).unsqueeze(1)
        # remaining features: random noise
        noise = torch.randn(length, input_dim - 1, generator=rng) * 0.5
        x = torch.cat([dow_signal, noise], dim=1).unsqueeze(0)  # (1, T, D)
        # label: 1 on Friday(4) or Saturday(5), modulated by per-person bias
        is_weekend = ((days == 4) | (days == 5)).float()
        prob = torch.sigmoid(is_weekend * 3.0 + bias + torch.randn(length, generator=rng) * 0.5)
        y = torch.bernoulli(prob, generator=rng).long().unsqueeze(0)  # (1, T)
        return x, y

    tasks = []
    for i in range(n):
        bias = torch.randn(1, generator=rng).item() * 0.5   # per-person drinking tendency
        x_tr, y_tr = _make_sequence(n_support, day_offset=0,         bias=bias)
        x_val, y_val = _make_sequence(n_query,  day_offset=n_support, bias=bias)
        tasks.append({
            "x_train":       x_tr,
            "y_train":       y_tr,
            "y_train_valid": torch.ones(1, n_support, dtype=torch.bool),
            "x_val":         x_val,
            "y_val":         y_val,
            "y_val_valid":   torch.ones(1, n_query, dtype=torch.bool),
        })
    return tasks


def time_run(label: str, **kwargs) -> float:
    print(f"  {label}...", end=" ", flush=True)
    t0 = time.perf_counter()
    run_joint(**kwargs)
    elapsed = time.perf_counter() - t0
    print(f"{elapsed:.1f}s")
    return elapsed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--n-ppts",      type=int, default=5,   help="Number of synthetic participants")
    p.add_argument("--seq-len",     type=int, default=100, help="Sequence length per participant")
    p.add_argument("--input-dim",   type=int, default=32,  help="Number of input features")
    p.add_argument("--hidden-dim",  type=int, default=8)
    p.add_argument("--train-steps", type=int, default=20)
    p.add_argument("--chunk-size",  type=int, default=7)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    tasks = make_tasks(args.n_ppts, args.seq_len, args.input_dim, seed=42)
    print(f"n_ppts={args.n_ppts}  seq_len={args.seq_len}  "
          f"input_dim={args.input_dim}  train_steps={args.train_steps}")
    print()

    common = dict(
        meta_train_tasks=tasks,
        meta_test_tasks=tasks[:1],
        input_dim=args.input_dim,
        hidden_dim=args.hidden_dim,
        train_steps=args.train_steps,
        lr=0.01,
        weight_decay=0.0,
        dropout_p=0.0,
        device=torch.device("cpu"),
        seed=42,
    )

    print("Timing:")
    t_mlp       = time_run("MLP (no chunking)          ", model_type="mlp", chunk_size=None,            **common)
    t_gru_full  = time_run("GRU (full BPTT)            ", model_type="gru", chunk_size=None,            **common)
    t_gru_chunk = time_run(f"GRU (chunk_size={args.chunk_size})          ", model_type="gru", chunk_size=args.chunk_size, **common)

    print()
    print(f"{'Model':<32}  {'Time':>8}  {'vs MLP':>8}  {'vs GRU full':>11}")
    print("-" * 64)
    print(f"{'MLP':<32}  {t_mlp:>7.1f}s  {'1.0×':>8}")
    print(f"{'GRU (full BPTT)':<32}  {t_gru_full:>7.1f}s  {t_gru_full/t_mlp:>7.1f}×")
    print(f"{'GRU (chunk='+str(args.chunk_size)+')':<32}  {t_gru_chunk:>7.1f}s  {t_gru_chunk/t_mlp:>7.1f}×  {t_gru_chunk/t_gru_full:>10.1f}×")


if __name__ == "__main__":
    main()
