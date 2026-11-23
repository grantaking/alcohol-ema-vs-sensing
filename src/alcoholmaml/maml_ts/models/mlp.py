import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPSeqModel(nn.Module):
    """Non-temporal 2-layer MLP applied independently to each timestep.

    Mirrors the GRUCellSeqModel interface: forward() accepts an optional params
    dict for functional evaluation (required for MAML), and exposes inner_loop()
    and meta_fit() with identical signatures.

    Unlike GRUCellSeqModel, there is no recurrence — each timestep's prediction
    depends only on that timestep's features.
    """

    def __init__(self, input_dim, hidden_dim, num_classes=2, dropout_p=0.0):
        """
        Args:
            input_dim:   Number of input features per timestep.
            hidden_dim:  Hidden layer width.
            num_classes: Number of output classes.
            dropout_p:   Dropout probability applied after the hidden layer.
        """
        super().__init__()
        self.hidden_dim  = hidden_dim
        self.num_classes = num_classes
        self.dropout_p   = dropout_p

        # Two-layer MLP
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, params=None, return_logits=True):
        """
        Forward pass through the MLP, producing logits at each timestep.

        Args:
            x:             Tensor of shape (batch_size, seq_len, input_dim).
            params:        Optional dict of parameters to use instead of self.*.
                           Keys: fc1.weight, fc1.bias, fc2.weight, fc2.bias.
            return_logits: If True, returns raw logits; else softmax probabilities.

        Returns:
            outputs: Tensor of shape (batch_size, seq_len, num_classes).
            None:    Placeholder to match GRUCellSeqModel interface (no hidden state).
        """
        # MLP parameters — use own weights or externally supplied params (for MAML)
        if params is None:
            w1, b1 = self.fc1.weight, self.fc1.bias
            w2, b2 = self.fc2.weight, self.fc2.bias
        else:
            w1, b1 = params["fc1.weight"], params["fc1.bias"]
            w2, b2 = params["fc2.weight"], params["fc2.bias"]

        # Functional MLP: Linear → ReLU → Dropout → Linear
        def functional_mlp(x, w1, b1, w2, b2):
            h = F.dropout(F.relu(F.linear(x, w1, b1)), p=self.dropout_p, training=self.training)
            return F.linear(h, w2, b2)

        logits = functional_mlp(x, w1, b1, w2, b2)

        if not return_logits:
            logits = F.softmax(logits, dim=-1)

        return logits, None

    def adapt(self, x, y, **kwargs):
        """Adapt the model to a task by running inner_loop. Returns updated theta dict."""
        return self.inner_loop(x_task=x, y_task=y, **kwargs)

    def inner_loop(self, x_task, y_task, lr=0.001, steps=1):
        """
        Performs task-specific adaptation via gradient descent on the support set.

        Args:
            x_task: Task-specific inputs of shape (batch, seq_len, input_dim).
            y_task: Task-specific labels of shape (batch, seq_len).
            lr:     Learning rate for inner loop updates.
            steps:  Number of gradient steps in the inner loop.

        Returns:
            theta: Dictionary of task-adapted parameters.
        """
        theta = {name: p.clone() for name, p in self.named_parameters()}
        for _ in range(steps):
            logits, _ = self.forward(x_task, params=theta)
            inner_loss = self.compute_loss(logits, y_task)
            grads = torch.autograd.grad(inner_loss, list(theta.values()), create_graph=True)
            theta = {k: theta[k] - lr * g for k, g in zip(theta.keys(), grads)}  # Update
        return theta

    def get_parameters_dict(self):
        """
        Returns a dictionary of parameter names to cloned tensors.
        Useful for functional inner-loop updates in MAML.
        """
        return {name: p.clone() for name, p in self.named_parameters()}

    def compute_loss(self, logits, targets, ignore_index: int = -100):
        """
        Compute cross-entropy loss for sequence data.

        Args:
            logits:       (batch, seq_len, num_classes)
            targets:      (batch, seq_len) with class indices
            ignore_index: Label value to ignore (default -100).

        Returns:
            loss: Scalar tensor.
        """
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1).long(),
            ignore_index=ignore_index,
        )

    def meta_fit(self,
                 tasks,
                 meta_optimizer=None,
                 inner_lr=0.01,
                 inner_steps=1,
                 meta_steps=100,
                 meta_lr=0.001,
                 weight_decay=0.01,
                 print_every=10,
                 time_limit_s=None):
        """
        Meta-training loop for MAML with flexible optimizer.

        Args:
            tasks:          List of dicts with keys: x_train, y_train, x_val, y_val.
            meta_optimizer: Optimizer for updating meta-parameters.
                            If None, Adam with learning rate meta_lr is created internally.
            inner_lr:       Learning rate for inner-loop adaptation.
            inner_steps:    Number of inner-loop gradient steps per task.
            meta_steps:     Number of meta-training iterations.
            meta_lr:        Learning rate for internal optimizer (used only if meta_optimizer is None).
            print_every:    Frequency of printing meta-loss progress.
            time_limit_s:   Wall-clock cap in seconds. If set, the meta-training loop
                            breaks early (at a step boundary) once exceeded, returning
                            the partial loss history. None = no limit.

        Returns:
            loss_history: Tensor of meta-loss values over training.
        """
        # Create default optimizer if none supplied
        if meta_optimizer is None:
            meta_optimizer = torch.optim.Adam(self.parameters(), lr=meta_lr,
                                              weight_decay=weight_decay)

        # Container for loss
        loss_history = []

        # Loop through steps
        t0 = time.perf_counter()
        for step in range(meta_steps):

            # Stop early if the wall-clock cap is exceeded (checked at step boundary).
            if time_limit_s is not None and (time.perf_counter() - t0) > time_limit_s:
                print(f"[Meta-Step {step}/{meta_steps}] time_limit_s={time_limit_s}s exceeded; stopping early.")
                break

            # Initialize
            meta_loss = 0.0

            # Loop through tasks
            for task in tasks:
                # Inner-loop adaptation
                theta = self.inner_loop(task["x_train"], task["y_train"],
                                        lr=inner_lr, steps=inner_steps)

                # Forward on validation data
                logits, _ = self.forward(task["x_val"], params=theta)

                # Compute validation loss
                meta_loss += self.compute_loss(logits, task["y_val"])

            # Average over tasks
            meta_loss /= len(tasks)

            # Record pre-update loss (loss_history[0] is the initial pre-training loss)
            loss_history.append(meta_loss.item())

            # Print to output
            if step % print_every == 0:
                print(f"[Meta-Step {step}/{meta_steps}] Meta Loss: {meta_loss.item():.6f}")

            # Meta-update
            meta_optimizer.zero_grad()
            meta_loss.backward()
            meta_optimizer.step()

        # Record loss after the final update
        final_loss = 0.0
        for task in tasks:
            theta = self.inner_loop(task["x_train"], task["y_train"],
                                    lr=inner_lr, steps=inner_steps)
            logits, _ = self.forward(task["x_val"], params=theta)
            final_loss += self.compute_loss(logits, task["y_val"])
        loss_history.append((final_loss / len(tasks)).detach().item())

        return torch.tensor(loss_history)
