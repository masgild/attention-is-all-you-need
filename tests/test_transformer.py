import unittest

import torch

from training.models.transformer import MultiHeadAttention, Transformer


class TransformerAttentionTests(unittest.TestCase):
    def setUp(self):
        self.model = Transformer(vocab_size=16, d_model=8, d_ff=16, num_heads=2, N=2, pad_token=3).cpu().eval()

    @torch.no_grad()
    def test_source_padding_does_not_change_logits(self):
        source = torch.tensor([[1, 5, 2]])
        padded_source = torch.tensor([[1, 5, 2, 3, 3]])
        target = torch.tensor([[1, 6, 7, 8]])

        torch.testing.assert_close(self.model(source, target), self.model(padded_source, target))

    @torch.no_grad()
    def test_future_target_token_does_not_change_prefix_logits(self):
        source = torch.tensor([[1, 5, 2, 3]])
        target = torch.tensor([[1, 6, 7]])
        changed_target = torch.tensor([[1, 6, 8]])

        torch.testing.assert_close(self.model(source, target)[:, :2], self.model(source, changed_target)[:, :2])

    def test_all_padding_keys_produce_zero_attention_and_finite_gradients(self):
        attention = MultiHeadAttention(d_model=8, num_heads=2)
        queries = torch.randn(1, 2, 8, requires_grad=True)
        keys = torch.randn(1, 3, 8, requires_grad=True)
        padding_mask = torch.ones(1, 3, dtype=torch.bool)

        output = attention(queries, keys, keys, key_padding_mask=padding_mask)
        torch.testing.assert_close(output, torch.zeros_like(output))
        output.sum().backward()
        self.assertTrue(torch.isfinite(queries.grad).all())
        self.assertTrue(torch.isfinite(keys.grad).all())
