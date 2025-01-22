import torch
from torch.nn import functional as F


def shift_targets(targets):
    """Return decoder inputs and the next-token labels from complete sequences."""
    return targets[:, :-1], targets[:, 1:]


@torch.no_grad()
def calculate_validation_loss(model, validation_dataloader, loss_function):
    model.eval()
    device = next(model.parameters()).device
    total_loss = 0.0
    token_count = 0

    for batch in validation_dataloader:
        sources = batch["sources"].to(device)
        decoder_inputs, labels = shift_targets(batch["targets"].to(device))
        logits = model(sources, decoder_inputs)
        labels = labels.reshape(-1)
        total_loss += F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            labels,
            weight=loss_function.weight,
            ignore_index=loss_function.ignore_index,
            label_smoothing=loss_function.label_smoothing,
            reduction="sum",
        ).item()
        token_count += labels.ne(loss_function.ignore_index).sum().item()

    if token_count == 0:
        raise ValueError("validation data must contain at least one non-padding target token")
    return total_loss / token_count
