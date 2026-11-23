import torch
import torch.distributions as dist
import math

def generate_multi_sine_sequence(
    seq_len=200,
    n_sines=3,
    amplitude_var=1.0,
    freq_dev_bound=1.0,
    history=5,
    relevant_features=None,
    changepoint=None,
    threshold=0.0,
    seed=None
):
    """
    Generate a long sequence where each input dimension is a sine wave.
    Labels depend on the sum across all features over the previous 'history' steps
    plus the current timestep.

    Args:
        seq_len (int): number of timesteps
        n_sines (int): number of sine waves (input dimensions)
        n_cycles (float): number of cycles per sine wave
        amplitude_var (float): maximum amplitude for the sine waves
        history (int): number of previous timesteps to include in label
        relevant_features (list of int, optional): indices of features that
            contribute to the label; defaults to all features
        changepoint (int, optional): timestep at which amplitudes are re-drawn,
            inducing non-stationarity; None means stationary
        threshold (float): threshold for labeling
        seed (int, optional): random seed for reproducibility

    Returns:
        x: (seq_len, n_sines) tensor
        y: (seq_len,) tensor of 0/1 labels
    """
    if seed is not None:
        torch.manual_seed(seed)

    t = torch.linspace(0, 2 * math.pi, seq_len)
    x = torch.zeros(seq_len, n_sines)

    # Random frequencies
    base_freq = 1.0
    freqs = base_freq + (torch.rand(n_sines) * freq_dev_bound)

    # Generate sine waves with random amplitude and phase
    phases = []
    for i in range(n_sines):
        amp = torch.randn(1) * amplitude_var
        phase = torch.rand(1) * 2 * math.pi
        phases.append(phase)
        x[:, i] = amp * torch.sin(freqs[i] * t + phase)

    # Non-stationarity: re-draw amplitudes from changepoint onward
    if changepoint is not None:
        for i in range(n_sines):
            new_amp = torch.randn(1) * amplitude_var
            x[changepoint:, i] = new_amp * torch.sin(freqs[i] * t[changepoint:] + phases[i])

    # Compute labels using previous 'history' steps plus current
    feat_idx = list(range(n_sines)) if relevant_features is None else relevant_features
    y = torch.zeros(seq_len, dtype=torch.long)
    for i in range(seq_len):
        start = max(0, i - history)                        # start of history window
        window_sum = x[start:(i+1), :][:, feat_idx].sum() # sum over relevant features only
        window_bern = dist.Bernoulli(logits = window_sum)
        y[i] = window_bern.sample()
        # y[i] = 1 if window_sum > threshold else 0

    # Check proportion of 1s
    prop_ones = y.float().mean().item()
    if prop_ones < 0.05 or prop_ones > 0.95:
        warnings.warn(
            f"Proportion of 1s in generated sequence is {prop_ones:.2f}, "
            f"outside recommended range [{min_prop}, {max_prop}]"
        )

    return x, y