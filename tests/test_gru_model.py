import pytest
import torch
from alcoholmaml.maml_ts.models.gru_cell import GRUCellSeqModel

@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_gru_forward_shapes(device):

    # Reproducibility
    torch.manual_seed(42)

    # Hyperparameters
    B, T, D, H, C = 2, 5, 3, 4, 3  # batch, seq_len, input_dim, hidden_dim, num_classes
    x = torch.randn(B, T, D, device=device)

    # Make model 
    model = GRUCellSeqModel(D, H, C).to(device)

    # Forward pass: logits
    outputs, h_final = model(x, return_logits=True)
    assert outputs.shape == (B, T, C), f"Output shape mismatch: {outputs.shape}"
    assert h_final.shape == (B, H), f"Final hidden shape mismatch: {h_final.shape}"

    # Forward pass: probabilities
    outputs_prob, _ = model(x, return_logits=False)
    probs_sum = outputs_prob.sum(dim=-1)
    assert torch.allclose(probs_sum, torch.ones(B, T, device=device)), \
        "Probabilities do not sum to 1"

    # Functional parameters
    params = {
        'gru.weight_ih': model.gru.weight_ih.clone(),
        'gru.weight_hh': model.gru.weight_hh.clone(),
        'gru.bias_ih': model.gru.bias_ih.clone(),
        'gru.bias_hh': model.gru.bias_hh.clone(),
        'head.weight': model.head.weight.clone(),
        'head.bias': model.head.bias.clone(),
    }
    outputs_func, h_func = model(x, params=params)
    assert torch.allclose(outputs, outputs_func), "Functional outputs mismatch"

    # Hidden state dimension mismatch should raise
    wrong_h0 = torch.randn(B, H + 1, device=device)
    with pytest.raises(AssertionError):
        model(x, h0=wrong_h0)

    pass



def test_inner_loop_small_input():

    # Reproducibility
    torch.manual_seed(42)

    # Tiny model: small hidden dim, 2 classes
    input_dim = 5
    hidden_dim = 3
    num_classes = 3
    model = GRUCellSeqModel(input_dim=input_dim,
                            hidden_dim=hidden_dim,
                            num_classes=num_classes)

    # Create toy data
    batch_size = 5
    seq_len = 10
    x_task = torch.randn(batch_size, seq_len, input_dim, dtype=torch.float32)
    y_task = ((x_task.sum(dim=-1) * 10).long() % num_classes)

    # Save original parameters
    theta_orig = model.get_parameters_dict()

    # Run 1-step inner loop
    theta_prime = model.inner_loop(x_task, y_task, lr = 1e-2, steps = 1)

    # Check output types
    assert isinstance(theta_prime, dict), "inner_loop should return a dict"
    assert set(theta_prime.keys()) == set(theta_orig.keys()), "Keys mismatch after inner loop"

    # Check shapes are preserved
    for k in theta_prime.keys():
        assert theta_prime[k].shape == theta_orig[k].shape, f"Shape mismatch for {k}"

    # Forward pass with updated / original parameters
    logits_prime, _ = model(x_task, params=theta_prime)
    logits_orig, _ = model(x_task, params=theta_orig)

    # Check that loss decreased
    new_loss = model.compute_loss(logits_prime, y_task)
    orig_loss = model.compute_loss(logits_orig, y_task)

    # Check the loss decreased
    assert new_loss.item() < orig_loss.item(), "Loss did not decrease after inner-loop step"

    pass 


def make_valid_tasks(num_tasks=3, seq_len=30, input_dim=2):
    """
    Binary classification tasks with a fixed linear rule y = (x[:,0] > 0).
    Deterministic and learnable — the model can fit this with a linear head.
    Each task uses a different fixed seed for x so tasks are distinct.
    """
    w = torch.tensor([1.0, 0.0])  # only first feature matters
    tasks = []
    for i in range(num_tasks):
        torch.manual_seed(i * 17)
        x_train = torch.randn(1, seq_len, input_dim)
        y_train = ((x_train @ w) > 0).long()
        x_val   = torch.randn(1, seq_len, input_dim)
        y_val   = ((x_val @ w) > 0).long()
        tasks.append({"x_train": x_train, "y_train": y_train,
                      "x_val":   x_val,   "y_val":   y_val})
    return tasks


def test_meta_fit_runs_successfully():
    META_STEPS = 20
    torch.manual_seed(0)
    model = GRUCellSeqModel(input_dim=2, hidden_dim=16, num_classes=2)
    tasks = make_valid_tasks()

    loss_history = model.meta_fit(
        tasks=tasks,
        inner_lr=0.05,
        inner_steps=1,
        meta_lr=0.01,
        meta_steps=META_STEPS,
        print_every=999,
    )

    assert isinstance(loss_history, torch.Tensor)
    assert loss_history.ndim == 1
    assert loss_history.shape[-1] == META_STEPS + 1
    assert loss_history[-1] < loss_history[0], "Meta-loss did not decrease overall"



def test_meta_fit_fails_with_invalid_inputs():

    # Model
    model = GRUCellSeqModel(input_dim=10, hidden_dim=8, num_classes=3)
    batch, seq_len, input_dim, num_classes = 5, 10, 10, 3

    # Case 1: invalid labels (one-hot instead of class indices)
    x_train = torch.randn(batch, seq_len, input_dim)
    x_val   = torch.randn(batch, seq_len, input_dim)
    y_train = torch.zeros(batch, seq_len, num_classes)  # ❌ invalid
    y_val   = torch.zeros(batch, seq_len, num_classes)  # ❌ invalid

    tasks_invalid_labels = [{"x_train": x_train, "y_train": y_train,
                             "x_val": x_val, "y_val": y_val}]

    with pytest.raises(AssertionError):
        model.meta_fit(
            tasks=tasks_invalid_labels,
            inner_lr=0.01,
            inner_steps=1,
            meta_lr=0.01,
            meta_steps=1,
            print_every=0,
        )

    # Case 2: missing key ('x_val')
    y_train = (x_train.sum(-1) * 10).long() % num_classes
    y_val   = y_train
    tasks_missing_key = [{"x_train": x_train, "y_train": y_train,
                          "y_val": y_val}]  # ❌ missing x_val

    with pytest.raises(KeyError):
        model.meta_fit(
            tasks=tasks_missing_key,
            inner_lr=0.01,
            inner_steps=1,
            meta_lr=0.01,
            meta_steps=1,
            print_every=0,
        )

    # Case 3: invalid x_train size 
    x_train = torch.randn(batch, seq_len, 5)
    x_val   = torch.randn(batch, seq_len, 5)

    tasks_invalid_size = [{"x_train": x_train, "y_train": y_train,
                           "x_val": x_val, "y_val": y_val}]

    with pytest.raises(AssertionError):
        model.meta_fit(
            tasks=tasks_invalid_size,
            inner_lr=0.01,
            inner_steps=1,
            meta_lr=0.01,
            meta_steps=1,
            print_every=0,
        )

    pass