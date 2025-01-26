import unittest

import torch

from training.models.transformer import Transformer


class GreedyEvaluationTests(unittest.TestCase):
    @torch.no_grad()
    def test_generation_matches_full_forward_and_encodes_the_source_once(self):
        model = Transformer(vocab_size=16, d_model=8, d_ff=16, num_heads=2, N=1).cpu().eval()
        for module in model.modules():
            if hasattr(module, "device"):
                module.device = torch.device("cpu")
        source = torch.tensor([[1, 5, 2]])
        model.linear.bias[2] = -100  # Force more than one decoding step.
        reference = torch.tensor([[1]])
        for _ in range(4):
            scores = model(source, reference)
            reference = torch.cat((reference, scores[:, -1].argmax(dim=-1, keepdim=True)), dim=-1)

        encoder_calls = []

        def record_encoder_call(_module, _inputs, _output):
            encoder_calls.append(1)

        handle = model.encoder_stack[0].register_forward_hook(record_encoder_call)
        try:
            generated = model.generate(source, max_length=4, start_token=1, end_token=2)
        finally:
            handle.remove()

        torch.testing.assert_close(generated, reference)
        self.assertEqual(len(encoder_calls), 1)
