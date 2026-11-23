def adapt_to_ts(model, tasks, **adapt_kwargs):
    """
    Adapt a model to one or more tasks.

    Args:
        model: must implement an adapt(x, y, **kwargs) method
        tasks: list of (adapt_x, adapt_y) tuples — unbatched tensors,
               adapt_x: (T, input_dim), adapt_y: (T,)
        **adapt_kwargs: forwarded to model.adapt (e.g. steps, lr)

    Returns:
        list of dicts with key 'theta' (the adapted parameters, or None for
        in-place models like BinaryGRU)
    """
    if not hasattr(model, 'adapt'):
        raise AttributeError(f"{type(model).__name__} does not implement an adapt() method")
    if not isinstance(tasks, list) or not all(isinstance(t, tuple) and len(t) == 2 for t in tasks):
        raise ValueError("tasks must be a list of (adapt_x, adapt_y) tuples")

    results = []
    for adapt_x, adapt_y in tasks:
        if adapt_x.ndim != 2:
            raise ValueError(f"Expected adapt_x to be 2D (T, input_dim), got shape {adapt_x.shape}")
        if adapt_y.ndim != 1:
            raise ValueError(f"Expected adapt_y to be 1D (T,), got shape {adapt_y.shape}")
        if adapt_x.shape[0] != adapt_y.shape[0]:
            raise ValueError(
                f"adapt_x and adapt_y must have the same sequence length, "
                f"got {adapt_x.shape[0]} vs {adapt_y.shape[0]}"
            )
        theta = model.adapt(adapt_x.unsqueeze(0), adapt_y.unsqueeze(0), **adapt_kwargs)
        results.append({'theta': theta})
    return results
