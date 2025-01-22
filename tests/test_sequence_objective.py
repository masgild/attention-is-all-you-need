import unittest

import torch

from training.sequence_objective import calculate_validation_loss, shift_targets


class TeacherForcingTests(unittest.TestCase):
    def test_decoder_inputs_and_labels_are_offset_by_one_token(self):
        targets = torch.tensor([[1, 4, 5, 2]])

        decoder_inputs, labels = shift_targets(targets)

        torch.testing.assert_close(decoder_inputs, torch.tensor([[1, 4, 5]]))
        torch.testing.assert_close(labels, torch.tensor([[4, 5, 2]]))



class ValidationLossTests(unittest.TestCase):
    def test_validation_loss_is_independent_of_batch_partition(self):
        class FixedLogits(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.logits = torch.nn.Parameter(torch.tensor([
                    [[0., 0., 0., 0.], [1., 0., 0., 0.]],
                    [[3., 0., 0., 0.], [10., 0., 0., 0.]],
                ]), requires_grad=False)

            def forward(self, sources, decoder_inputs):
                return self.logits[sources[:, 0], :decoder_inputs.size(1)]

        model = FixedLogits()
        criterion = torch.nn.CrossEntropyLoss(ignore_index=3, label_smoothing=0.1)
        batch = {
            "sources": torch.tensor([[0], [1]]),
            "targets": torch.tensor([[1, 2, 2], [1, 2, 3]]),
        }
        split = [{name: values[i:i + 1] for name, values in batch.items()} for i in range(2)]
        expected = criterion(model.logits.reshape(-1, 4), torch.tensor([2, 2, 2, 3])).item()

        self.assertAlmostEqual(calculate_validation_loss(model, [batch], criterion), expected, places=6)
        self.assertAlmostEqual(calculate_validation_loss(model, split, criterion), expected, places=6)
        empty = dict(batch, targets=torch.tensor([[1, 3, 3], [1, 3, 3]]))
        self.assertAlmostEqual(calculate_validation_loss(model, [empty, batch], criterion), expected, places=6)
        with self.assertRaisesRegex(ValueError, "non-padding"):
            calculate_validation_loss(model, [empty], criterion)
