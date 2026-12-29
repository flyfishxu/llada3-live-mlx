"""Whisper-compatible 128-band features and the left-eight audio encoder."""
from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn
import numpy as np


@lru_cache(maxsize=1)
def filters():
    # Slaney mel scale and area normalization. FFT bins are spaced by 40 Hz.
    step = np.log(6.4) / 27
    mel = np.linspace(0, 15 + np.log(8) / step, 130)
    hz = np.where(mel < 15, mel * (200 / 3), 1000 * np.exp(step * (mel - 15)))
    ramp = hz[:, None] - np.arange(201) * 40
    slope = ramp / np.diff(hz, append=hz[-1] + 1)[:, None]
    triangles = np.maximum(0, np.minimum(-slope[:-2], ramp[2:] / np.diff(hz)[1:, None]))
    return (triangles * (2 / (hz[2:] - hz[:-2]))[:, None]).astype(np.float32)


def log_mel(wave):
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(wave, 200, mode="reflect"), 400)[::160][:-1]
    power = np.abs(np.fft.rfft(frames * np.hanning(401)[:-1], axis=-1)) ** 2
    m = np.log10(np.maximum(filters() @ power.T, 1e-10))
    m = (np.maximum(m, m.max() - 8) + 4) / 4
    return mx.array(np.pad(m, ((0, 0), (0, 60))), dtype=mx.bfloat16)


def encode(model, wave, history):
    p = "thinker.audio_encoder."
    x = log_mel(wave)[None, :, :, None]
    for i in range(1, 4):
        key = p + f"conv{i}."
        weight = model.w[key + "weight"].transpose(0, 2, 3, 1)
        x = nn.gelu(mx.conv2d(x, weight, stride=2, padding=1) + model.w[key + "bias"])
    x = model.linear(p + "conv_out", x[0, :, :5].transpose(1, 2, 0).reshape(5, -1))
    phase = mx.arange(5)[:, None] * mx.exp(mx.arange(640) * (-np.log(10000.).item() / 639))
    cur = x + mx.concatenate([mx.sin(phase), mx.cos(phase)], -1).astype(x.dtype)
    x = mx.concatenate([*history, cur])
    history.append(cur)
    for i in range(32):
        layer = p + f"layers.{i}."
        a = layer + "self_attn."
        h = model.norm(layer + "self_attn_layer_norm", x)
        q, k, v = [model.linear(a + name + "_proj", h).reshape(-1, 20, 64).transpose(1, 0, 2)[None]
                   for name in "qkv"]
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125)
        x = x + model.linear(a + "out_proj", y[0].transpose(1, 0, 2).reshape(len(x), -1))
        h = model.norm(layer + "final_layer_norm", x)
        x = x + model.linear(layer + "fc2", nn.gelu(model.linear(layer + "fc1", h)))
    x = model.norm(p + "layer_norm", x[-5:])
    p = "thinker.multi_modal_projector.projector."
    return model.linear(p + "2", nn.gelu(model.linear(p + "0", x)))
