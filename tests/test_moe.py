import unittest

import mlx.core as mx
import mlx.nn as nn

from llada_live_mlx.weights import Weights, quantize


class TestExperts(unittest.TestCase):
    def test_active_only_quantized_projection(self):
        model = Weights.__new__(Weights)
        p = "layer.mlp.experts"
        model.w = quantize({p + "." + op + "_proj.weight":
                            (mx.random.normal((4, 64, 64)) * 0.05).astype(mx.bfloat16)
                            for op in ("gate", "up", "down")})
        x = mx.random.normal((3, 1, 1, 64)).astype(mx.bfloat16)
        ids = mx.array([[0, 2], [3, 1], [2, 3]], dtype=mx.uint32)
        actual = model.mlp(p, x, ids)

        def reference(name, h):
            key = p + "." + name + "_proj."
            w = mx.dequantize(*(model.w[key + s] for s in ("weight", "scales", "biases")), bits=8)
            return h @ w[ids].swapaxes(-1, -2)

        expected = reference("down", nn.silu(reference("gate", x)) * reference("up", x))
        self.assertTrue(mx.allclose(actual, expected, atol=0.004, rtol=0.02))
