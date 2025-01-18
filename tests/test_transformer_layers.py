import math
import unittest

import torch
from torch.nn import functional as F

from training.models.transformer import MultiHeadAttention


class AttentionGeometryTests(unittest.TestCase):
    def test_head_dimensions_are_validated_at_construction(self):
        for d_model, heads in [(10, 3), (8, 0), (8, -2), (0, 2)]:
            with self.subTest(d_model=d_model, heads=heads):
                with self.assertRaises(ValueError):
                    MultiHeadAttention(d_model, heads)

    def test_vectorized_attention_matches_independent_heads(self):
        for causal, query_length, key_length in [(False, 3, 5), (True, 4, 4)]:
            with self.subTest(causal=causal):
                attention = MultiHeadAttention(d_model=8, num_heads=2, use_mask=causal).double()
                attention.device = torch.device("cpu")
                generator = torch.Generator().manual_seed(7)
                query, key, value = [
                    torch.randn(2, length, 8, generator=generator, dtype=torch.float64, requires_grad=True)
                    for length in (query_length, key_length, key_length)
                ]

                heads = []
                for head in range(2):
                    rows = slice(head * 4, (head + 1) * 4)
                    head_query = F.linear(query, attention.w_q.weight[rows])
                    head_key = F.linear(key, attention.w_k.weight[rows])
                    head_value = F.linear(value, attention.w_v.weight[rows])
                    scores = torch.einsum("bqd,bkd->bqk", head_query, head_key) / math.sqrt(4)
                    if causal:
                        future = torch.arange(key_length) > torch.arange(query_length)[:, None]
                        scores = scores.masked_fill(future, float("-inf"))
                    heads.append(torch.einsum("bqk,bkd->bqd", scores.softmax(dim=-1), head_value))

                expected = F.linear(torch.cat(heads, dim=-1), attention.w_o.weight)
                result = attention(query, key, value)
                torch.testing.assert_close(result, expected)
                inputs = (query, key, value)
                expected_grads = torch.autograd.grad(expected.square().sum(), inputs)
                actual_grads = torch.autograd.grad(result.square().sum(), inputs)
                for actual, expected in zip(actual_grads, expected_grads):
                    torch.testing.assert_close(actual, expected)
