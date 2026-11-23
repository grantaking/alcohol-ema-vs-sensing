import torch
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from matplotlib import cm
from alcoholmaml.utils.toy_data_models import generate_multi_sine_sequence  # adjust import if needed

# Generate sequence
x, y = generate_multi_sine_sequence(seq_len=200, n_sines=5, seed=301,
                                    amplitude_var=1.2, threshold = 0.2,
                                    freq_dev_bound = 10,
                                    history = 10)

# ------ Plot ------- # 
# x: (T, n_sines), y: (T,)
T, n_sines = x.shape

# stack x and y
data = torch.cat([x.T, y.unsqueeze(0).float()], dim=0).numpy()

# treat y == 1 as NaN
data[-1, data[-1] == 1] = np.nan

# plot
fig, ax = plt.subplots(figsize=(12, 4))
cmap = plt.cm.bwr.copy()
cmap.set_bad(color="black")
sns.heatmap(
    data,
    cmap=cmap,
    cbar=True,
    ax=ax
)

ax.set_yticks(np.arange(n_sines + 1) + 0.5)
ax.set_yticklabels([f"x{i}" for i in range(n_sines)] + ["y"])
ax.set_xlabel("Time")
ax.set_title("Single heatmap: x + y (1s hidden as NaN)")

plt.show()