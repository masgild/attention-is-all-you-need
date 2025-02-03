import unittest

import torch

from training.models.transformer import Embedding, MultiHeadAttention, Transformer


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


class TransformerGenerationTests(unittest.TestCase):
    @torch.no_grad()
    def test_batch_rows_stop_at_different_steps(self):
        class ScriptedProjection(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.tokens = iter(([2, 4], [5, 6], [7, 2]))

            def forward(self, hidden):
                next_tokens = torch.tensor(next(self.tokens), device=hidden.device).unsqueeze(1)
                return hidden.new_zeros(hidden.size(0), 16).scatter_(1, next_tokens, 1)

        model = Transformer(vocab_size=16, d_model=8, d_ff=16, num_heads=2, N=1, pad_token=3).cpu()
        model.linear = ScriptedProjection()
        source = torch.tensor([[1, 5, 2], [1, 2, 3]])

        generated = model.generate(source, max_length=5, start_token=1, end_token=2)

        torch.testing.assert_close(generated, torch.tensor([[1, 2, 3, 3], [1, 4, 6, 2]]))


class TransformerEmbeddingTests(unittest.TestCase):
    @torch.no_grad()
    def test_zero_dropout_matches_between_training_and_evaluation(self):
        embedding = Embedding(vocab_size=16, d_model=8, dropout_rate=0.0)
        tokens = torch.tensor([[1, 5, 6, 7, 8, 2]])

        embedding.train()
        training_output = embedding(tokens)
        embedding.eval()
        eval_output = embedding(tokens)

        torch.testing.assert_close(training_output, eval_output, rtol=0, atol=0)
