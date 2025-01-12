import unittest

import torch

from training.sequence_objective import shift_targets


class TeacherForcingTests(unittest.TestCase):
    def test_decoder_inputs_and_labels_are_offset_by_one_token(self):
        targets = torch.tensor([[1, 4, 5, 2]])

        decoder_inputs, labels = shift_targets(targets)

        torch.testing.assert_close(decoder_inputs, torch.tensor([[1, 4, 5]]))
        torch.testing.assert_close(labels, torch.tensor([[4, 5, 2]]))
