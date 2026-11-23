# GRU cell model for MAML
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

class GRUCellSeqModel(nn.Module):

    def __init__(self, input_dim, hidden_dim, num_classes=2, dropout_p=0.0):
        """
        GRUCell-based model for time-series MAML with prediction at every time step.
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.dropout_p = dropout_p

        # GRU cell
        self.gru = nn.GRUCell(input_dim, hidden_dim)

        # Linear head to output logits per timestep
        self.head = nn.Linear(hidden_dim, num_classes)


    def forward(self, x, params=None, h0=None, return_logits=True):
        """
        Forward pass through GRUCell sequence, producing logits at each timestep.

        Args:
            x: tensor of shape (batch_size, seq_len, input_dim)
            params: OrderedDict of parameters to use instead of self.*
            h0: initial hidden state, shape (batch_size, hidden_dim)
            return_logits: if True, returns raw logits; else softmax probabilities

        Returns:
            outputs: tensor of shape (batch_size, seq_len, num_classes)
            h: final hidden state, shape (batch_size, hidden_dim)
        """
        batch_size, seq_len, _ = x.size()
        device = x.device

        # Initialize hidden state
        if h0 is None:
            h = torch.zeros(batch_size, self.hidden_dim, device=device)
        else:
            h = h0

        # Functional GRUCell parameters
        if params is None:
            gru_weight_ih = self.gru.weight_ih
            gru_weight_hh = self.gru.weight_hh
            gru_bias_ih   = self.gru.bias_ih
            gru_bias_hh   = self.gru.bias_hh
            head_weight   = self.head.weight
            head_bias     = self.head.bias
        else:
            gru_weight_ih = params['gru.weight_ih']
            gru_weight_hh = params['gru.weight_hh']
            gru_bias_ih   = params['gru.bias_ih']
            gru_bias_hh   = params['gru.bias_hh']
            head_weight   = params['head.weight']
            head_bias     = params['head.bias']

        # Store outputs for each timestep
        outputs = []

        # Manual Functional GRU implementation 
        def functional_gru_cell(x, h_prev,
                                weight_ih, weight_hh,
                                bias_ih, bias_hh):

            # Dimension checks
            batch_size, input_dim = x.shape
            _, hidden_dim = h_prev.shape
            assert weight_ih.shape == (3 * hidden_dim, input_dim), f"weight_ih shape mismatch: {weight_ih.shape}"
            assert weight_hh.shape == (3 * hidden_dim, hidden_dim), f"weight_hh shape mismatch: {weight_hh.shape}"
            assert bias_ih.shape == (3 * hidden_dim,), f"bias_ih shape mismatch: {bias_ih.shape}"
            assert bias_hh.shape == (3 * hidden_dim,), f"bias_hh shape mismatch: {bias_hh.shape}"
            assert h_prev.shape[0] == batch_size, f"batch size mismatch: h_prev {h_prev.shape}, x {x.shape}"

            # compute input-hidden and hidden-hidden contributions
            gi = F.linear(x, weight_ih, bias_ih)  # (B, 3*H)
            gh = F.linear(h_prev, weight_hh, bias_hh)  # (B, 3*H)

            # split into gates in the PyTorch order [reset, update, new]
            i_r, i_z, i_n = gi.chunk(3, dim=1)
            h_r, h_z, h_n = gh.chunk(3, dim=1)

            # compute gates
            r = torch.sigmoid(i_r + h_r)
            z = torch.sigmoid(i_z + h_z)
            n = torch.tanh(i_n + r * h_n)

            # final hidden state
            h = (1 - z) * n + z * h_prev

            return h


        # Iterate over sequence
        for t in range(seq_len):
            x_t = F.dropout(x[:, t, :], p=self.dropout_p, training=self.training)
            h = functional_gru_cell(
                x_t, h,
                weight_ih=gru_weight_ih,
                weight_hh=gru_weight_hh,
                bias_ih=gru_bias_ih,
                bias_hh=gru_bias_hh
            )
            # Apply dropout to hidden state before linear head
            h_drop = F.dropout(h, p=self.dropout_p, training=self.training)
            logits_t = F.linear(h_drop, head_weight, head_bias)
            outputs.append(logits_t.unsqueeze(1))  # keep seq dimension

        # Stack outputs over time
        outputs = torch.cat(outputs, dim=1)  # (batch_size, seq_len, num_classes)

        if not return_logits:
            outputs = F.softmax(outputs, dim=-1)

        return outputs, h


    def adapt(self, x, y, **kwargs):
        """Adapt the model to a task by running inner_loop. Returns updated theta dict."""
        return self.inner_loop(x_task=x, y_task=y, **kwargs)

    def inner_loop(self, x_task, y_task, lr=0.001, steps=1):
        """
        Performs task-specific adaptation via gradient descent on the support set.
        
        Args:
            x_task (torch.Tensor): task-specific set inputs of shape (batch, seq_len, input_dim).
            y_task (torch.Tensor): task-specific set labels of shape (batch, seq_len).
            lr (float): Learning rate for inner loop updates.
            steps (int): Number of gradient steps in the inner loop.
        
        Returns:
            theta (dict): Dictionary of task-adapted parameters.
        """
        theta = {name: p.clone() for name, p in self.named_parameters()}
        for _ in range(steps):
            logits, _ = self.forward(x_task, params = theta)
            inner_loss = self.compute_loss(logits, y_task)
            grads = torch.autograd.grad(inner_loss, list(theta.values()), create_graph=True)
            theta = {k: theta[k] - lr * g for k, g in zip(theta.keys(), grads)}     # Update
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
            logits: (batch, seq_len, num_classes)
            targets: (batch, seq_len) with class indices
            ignore_index: label value to ignore (default -100)

        Returns:
            loss: scalar tensor
        """

        # Shape checks
        assert logits.ndim == 3, f"logits must be 3D (batch, seq_len, num_classes), got {logits.shape}"
        assert targets.ndim == 2, f"targets must be 2D (batch, seq_len), got {targets.shape}"
        batch_l, seq_l, num_classes = logits.shape
        batch_t, seq_t = targets.shape
        assert batch_l == batch_t, f"batch size mismatch: logits {batch_l} vs targets {batch_t}"
        assert seq_l == seq_t, f"sequence length mismatch: logits {seq_l} vs targets {seq_t}"

        # Flatten and compute loss
        logits_flat = logits.flatten(start_dim=0, end_dim=1)  # collapse batch + seq
        targets_flat = targets.flatten()                       # collapse batch + seq
        return F.cross_entropy(logits_flat, targets_flat, ignore_index=ignore_index)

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
            tasks (list of dict): Each dict must have keys: 'x_train', 'y_train', 'x_val', 'y_val'.
            meta_optimizer (torch.optim.Optimizer, optional): Optimizer for updating meta-parameters.
                If None, Adam with learning rate `meta_lr` is created internally.
            inner_lr (float): Learning rate for inner-loop adaptation.
            inner_steps (int): Number of inner-loop gradient steps per task.
            meta_steps (int): Number of meta-training iterations.
            meta_lr (float): Learning rate for internal optimizer (used only if meta_optimizer is None).
            print_every (int): Frequency of printing meta-loss progress.
            time_limit_s (float, optional): Wall-clock cap in seconds. If set, the
                meta-training loop breaks early (at a step boundary) once exceeded,
                returning the partial loss history. None = no limit.

        Returns:
            loss_history (list of float): Meta-loss trajectory over training.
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
            for task_i in tasks:
                x_train, y_train = task_i['x_train'], task_i['y_train']
                x_val, y_val = task_i['x_val'], task_i['y_val']

                # Inner-loop adaptation
                theta_prime = self.inner_loop(
                    x_train, y_train,
                    lr=inner_lr,
                    steps=inner_steps
                )

                # Forward on validation data
                logits_val, _ = self.forward(x_val, h0=None, params=theta_prime)

                # Compute validation loss
                meta_loss += self.compute_loss(logits_val, y_val)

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
        for task_i in tasks:
            theta_prime = self.inner_loop(
                task_i['x_train'], task_i['y_train'], lr=inner_lr, steps=inner_steps
            )
            logits_val, _ = self.forward(task_i['x_val'], h0=None, params=theta_prime)
            final_loss += self.compute_loss(logits_val, task_i['y_val'])
        loss_history.append((final_loss / len(tasks)).detach().item())

        return torch.tensor(loss_history)