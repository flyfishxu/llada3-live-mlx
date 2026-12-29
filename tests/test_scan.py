import unittest

import mlx.core as mx
from llada_live_mlx.kda import scan


class TestScan(unittest.TestCase):
    def test_nonempty_prefix_and_incremental_decode(self):
        shape = (5, 16, 128)
        q, k, v = [mx.random.normal(shape) * 0.08 for _ in range(3)]
        d, b = mx.random.uniform(shape=shape), mx.random.uniform(shape=shape[:2])
        s = mx.random.normal((16, 128, 128))
        start = s
        expected = []
        for i in range(len(q)):
            s = s * d[i, :, None, :]
            err = v[i] - (s * k[i, :, None, :]).sum(-1)
            s = s + (b[i, :, None] * err)[:, :, None] * k[i, :, None, :]
            expected.append((s * q[i, :, None, :]).sum(-1))
        args = (q, k, v, d, b)
        first, cache = scan(*(x[:-1] for x in args), start)
        last, cache = scan(*(x[-1:] for x in args), cache)
        self.assertTrue(mx.allclose(mx.stack(expected), mx.concatenate([first, last]), atol=2e-6))
        self.assertTrue(mx.allclose(s, cache, atol=2e-6))
