def shift_targets(targets):
    """Return decoder inputs and the next-token labels from complete sequences."""
    return targets[:, :-1], targets[:, 1:]
