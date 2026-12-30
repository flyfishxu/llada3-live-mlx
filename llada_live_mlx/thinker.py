"""Greedy duplex inference for LLaDA3.0-Live."""
from collections import deque

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import Tokenizer

from . import encoder
from .kda import scan
from .protocol import DuplexProtocol, MAX_DUPLEX_TOKENS
from .system_prompt import session_prompt
from .weights import Weights

LM = "thinker.language_model."


class Vocabulary:
    def __init__(self, path):
        self.tok = Tokenizer.from_file(str(path))
        self.all_special_ids = [i for i, t in self.tok.get_added_tokens_decoder().items() if t.special]
        self.eos_token_id = self.tok.token_to_id("<|im_end|>")
        self.get_vocab = self.tok.get_vocab
        self.decode = self.tok.decode

    def encode(self, text, add_special_tokens=False):
        return self.tok.encode(text, add_special_tokens=add_special_tokens).ids


class Thinker(Weights):
    def __init__(self, root):
        super().__init__(root / "thinker")
        self.tokenizer = Vocabulary(root / "thinker/tokenizer.json")

    def kda(self, p, x, cache):
        n = len(x)
        raw = mx.stack([self.linear(p + t + "_proj", x) for t in "qkv"])
        if p in cache:
            state, prefix = cache[p]
        else:
            state = mx.zeros((16, 128, 128))
            prefix = mx.zeros((3, 3, 2048), x.dtype)
        hist = mx.concatenate([prefix, raw], 1)
        weight = mx.stack([self.w[p + t + "_conv1d.weight"][:, 0, :] for t in "qkv"])
        conv = sum(hist[:, i:i+n].astype(mx.float32) * weight[:, None, :, i] for i in range(4))
        q, k, v = nn.silu(conv).astype(x.dtype).astype(mx.float32).reshape(3, n, 16, 128)
        q = q * mx.rsqrt(mx.sum(q * q, -1, keepdims=True) + 1e-6) * (128**-0.5)
        k = k * mx.rsqrt(mx.sum(k * k, -1, keepdims=True) + 1e-6)
        logits = self.linear(p + "f_proj", x).astype(mx.float32) + self.w[p + "dt_bias"]
        decay = mx.exp(-5 * mx.sigmoid(mx.exp(self.w[p + "A_log"])[:, None] * logits.reshape(q.shape)))
        beta = mx.sigmoid(self.linear(p + "b_proj", x).astype(mx.float32))
        y, state = scan(q, k, v, decay, beta, state)
        cache[p] = state, mx.contiguous(hist[:, -3:])
        y = self.rms(p + "o_norm", y.astype(x.dtype).astype(mx.float32))
        g = mx.sigmoid(self.linear(p + "g_proj", x).astype(mx.float32))
        return self.linear(p + "o_proj", (y.reshape(n, -1) * g).astype(x.dtype))

    def mla(self, p, x, cache):
        q = self.rms(p + "q_a_layernorm", self.linear(p + "q_a_proj", x))
        q, qr = mx.split(self.linear(p + "q_b_proj", q).reshape(-1, 16, 192), [128], -1)
        latent, kr = mx.split(self.linear(p + "kv_a_proj_with_mqa", x), [512], -1)
        latent = self.rms(p + "kv_a_layernorm", latent)
        k, v = mx.split(self.linear(p + "kv_b_proj", latent).reshape(-1, 16, 256), 2, -1)
        offset = cache[p][0].shape[2] if p in cache else 0

        def rotate(a):
            # Identical permutation on Q and K leaves the dot products unchanged.
            return mx.fast.rope(a.transpose(1, 0, 2), 64, traditional=True, base=6e6,
                                scale=1., offset=offset).transpose(1, 0, 2)

        q = mx.concatenate([q, rotate(qr)], -1)
        k = mx.concatenate([k, mx.broadcast_to(rotate(kr[:, None, :]), qr.shape)], -1)
        q, k, v = [a.transpose(1, 0, 2)[None] for a in (q, k, v)]
        if offset:
            k, v = [mx.concatenate([old, cur], 2) for old, cur in zip(cache[p], (k, v))]
        cache[p] = k, v
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=192**-0.5,
                                                  mask="causal" if len(x) > 1 else None)
        g = mx.sigmoid(self.linear(p + "g_proj", x).astype(mx.float32)).astype(x.dtype)
        y = out[0].transpose(1, 0, 2) * g[:, :, None]
        return self.linear(p + "dense", y.reshape(len(x), -1))

    def moe(self, p, x):
        scores = mx.sigmoid(x.astype(mx.float32) @ self.w[p + ".gate.weight"].astype(mx.float32).T)
        grouped = (scores + self.w[p + ".gate.expert_bias"]).reshape(-1, 8, 16)
        best = mx.topk(grouped, 2).sum(-1)
        groups = mx.argpartition(-best, 3, axis=-1)[:, :4]
        mask = mx.any(groups[:, :, None] == mx.arange(8), axis=1)
        ranked = mx.where(mask[:, :, None], grouped, -mx.inf).reshape(-1, 128)
        ids = mx.argpartition(-ranked, 7, axis=-1)[:, :8]
        weights = mx.take_along_axis(scores, ids, -1)
        weights = 2.5 * weights / mx.maximum(weights.sum(-1, keepdims=True), 1e-20)
        y = self.mlp(p + ".experts", x[:, None, None, :], ids).squeeze(2)
        return self.mlp(p + ".shared_experts", x) + (y * weights[:, :, None]).sum(1).astype(x.dtype)

    def forward(self, x, cache, predict=True):
        for i in range(24):
            p = LM + f"model.layers.{i}."
            attn = self.mla if i % 4 == 3 else self.kda
            x = x + attn(p + "attention.", self.rms(p + "input_layernorm", x), cache)
            h = self.rms(p + "post_attention_layernorm", x)
            x = x + (self.moe(p + "mlp", h) if i else self.mlp(p + "mlp", h))
        if predict:
            return mx.argmax(self.linear(LM + "lm_head", self.rms(LM + "model.norm", x[-1:])))
        mx.eval(cache)


class Session:
    """One stream, with separate audio history, protocol, recurrent and KV state."""
    def __init__(self, model, prompt=None, *, expressive=False):
        self.model = model
        cfg = model.cfg["duplex"]
        self.expressive = expressive
        if expressive:
            prompt = cfg["additional_system_prompts"]["para"]
        self.protocol = DuplexProtocol(model.tokenizer, cfg["protocol"])
        self.history = deque(maxlen=8)
        self.cache = {}
        self.pending = []
        ids = self.protocol.system_ids(session_prompt(prompt, cfg["system_prompt"])["text"])
        self.length = len(ids)
        model.forward(model.embed(LM + "model.word_embeddings", ids), self.cache, False)

    def step(self, wave, prefix="", *, force_silence=False):
        wave = np.asarray(wave, dtype=np.float32)
        if wave.shape != (6400,) or not np.isfinite(wave).all():
            raise ValueError("Expected 6400 finite mono samples at 16 kHz")
        ids, start = self.protocol.chunk_ids(first=not self.history, prefix=prefix)
        if self.length + len(ids) + MAX_DUPLEX_TOKENS > 32768:
            raise ValueError("Session full. Start a new session.")
        vectors = encoder.encode(self.model, wave, self.history)
        # Commit the previous terminator together with the next user chunk.
        start += len(self.pending)
        x = self.model.embed(LM + "model.word_embeddings", self.pending + ids)
        x = mx.concatenate([x[:start], vectors, x[start+5:]])
        reply = []
        if force_silence:
            # Advance the audio history and KV cache without opening an unprompted turn.
            reply = [self.protocol.ids["silence"], self.protocol.im_end]
            marker = self.model.embed(LM + "model.word_embeddings", reply[:1])
            self.model.forward(mx.concatenate([x, marker]), self.cache, predict=False)
        else:
            for _ in range(MAX_DUPLEX_TOKENS):
                token = self.model.forward(x, self.cache).item()
                reply.append(token)
                if token == self.protocol.im_end:
                    break
                x = self.model.embed(LM + "model.word_embeddings", [token])
        self.length += len(ids) + len(reply)
        self.pending = reply[-1:]
        return self._parse_reply(reply)

    def _parse_reply(self, reply):
        protocol = self.protocol
        in_task = bool(protocol.tags.depth)
        event = protocol.parse(reply)
        errors = set(event["protocol_errors"])
        if not errors:
            return event

        # The Talker buffers speech IDs and consumes them at its own frame rate.
        # A complete speech block can therefore overflow the five-token target
        # without dropping text or rewriting tokens already in the model cache.
        recoverable = {"more_than_5_body_tokens"}
        if self.expressive:
            recoverable.add("duplicate_attribute")
        if (errors - recoverable or event["state"] not in ("response", "backchannel")
                or not event["chunk_eos"] or in_task or event["delegation_started"]):
            raise ValueError(f"Invalid speech event: {event['protocol_errors']}")
        event["attributes"] = list(dict.fromkeys(event["attributes"]))
        return event
