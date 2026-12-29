"""Native MLX loading and grouped affine quantization for the matched release."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import mlx.core as mx
import mlx.nn as nn

REPO = "inclusionAI/LLaDA3.0-Live"
REV = "a6f6eff27417e24a8f90dd04bc9e58ec5f2a55e5"
HASHES = {
    "talker": "a26e94305c53343ce392ff1a4c4ed78a232a9c9fe5b0a2fe528d59bd98e3fc6d",
    "thinker": "9d5763673ca1294a3f8bef503757e187ac946c5349253afe876206a76d9aff9e",
}
QUANT = dict(bits=8, group_size=64, mode="affine")


def stack_experts(w):
    # Stacking once allows gather_qmm to read just the eight active experts.
    for layer in range(1, 24):
        for proj in ("gate", "up", "down"):
            p = f"thinker.language_model.model.layers.{layer}.mlp.experts."
            suffix = f".{proj}_proj.weight"
            if p + "0" + suffix in w:
                key = p[:-1] + suffix
                w[key] = mx.stack([w.pop(p + str(i) + suffix) for i in range(128)])
                mx.eval(w[key])
    return w


def quantize(w):
    for key in list(w):
        x = w[key]
        if (key.endswith(".weight") and x.ndim in (2, 3)
                and (x.ndim == 2 or ".experts." in key)
                and x.dtype == mx.bfloat16 and x.shape[-1] % 64 == 0
                and not key.endswith(".mlp.gate.weight") and x.shape[-2] >= 64):
            p = key.removesuffix("weight")
            packed, scales, biases = mx.quantize(x, **QUANT)
            mx.eval(packed, scales, biases)
            w[key], w[p + "scales"], w[p + "biases"] = packed, scales, biases
    return w


def write_component_config(src, out):
    cfg = json.loads((src / "config.json").read_text())
    for key in ("auto_map", "architectures", "transformers_version"):
        cfg.pop(key, None)
    cfg["quantization"] = QUANT
    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")


def convert(src, dest, component):
    path = src / component / "model.safetensors"
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != HASHES[component]:
            raise ValueError(f"SHA-256 mismatch for {path}, expected {REV}")
    print(f"{component} verified. Packing weights...", flush=True)
    out = dest / component
    out.mkdir(parents=True, exist_ok=True)
    w = quantize(stack_experts(mx.load(str(path))))
    print(f"{component} packed {sum(k.endswith('.scales') for k in w)} matrices", flush=True)
    temp = out / "partial.safetensors"
    mx.save_safetensors(str(temp), w, metadata={"format": "mlx", "revision": REV})
    temp.replace(out / path.name)
    write_component_config(src / component, out)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(src / component / name, out / name)
    config = json.loads((src / "config.json").read_text())
    config.update(model_type="llada3_live_mlx", base_model=REPO, revision=REV, quantization=QUANT)
    (dest / "router").mkdir(exist_ok=True)
    for name in ("mapping.json", "stream_config.json"):
        shutil.copyfile(src / "router" / name, dest / "router" / name)
    (dest / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    shutil.copyfile(src / "LEGAL.md", dest / "LEGAL.md")
    shutil.copyfile(src / "thinker/LICENSE-APACHE-2.0", dest / "LICENSE-APACHE-2.0")


class Weights:
    def __init__(self, directory):
        self.cfg = json.loads((directory / "config.json").read_text())
        self.w = stack_experts(mx.load(str(directory / "model.safetensors")))

    def linear(self, p, x, indices=None):
        w = self.w[p + ".weight"]
        if p + ".scales" in self.w:
            args = (x, w, self.w[p + ".scales"], self.w[p + ".biases"])
            if indices is not None:
                return mx.gather_qmm(*args, rhs_indices=indices, transpose=True, **QUANT)
            y = mx.quantized_matmul(*args, transpose=True, **QUANT)
        elif indices is not None:
            return mx.gather_mm(x, w.swapaxes(-1, -2), rhs_indices=indices)
        else:
            y = x @ w.T
        bias = self.w.get(p + ".bias")
        return y if bias is None else y + bias

    def embed(self, p, ids):
        if isinstance(ids, list):
            ids = mx.array(ids)
        w = self.w[p + ".weight"][ids]
        if p + ".scales" in self.w:
            w = mx.dequantize(w, self.w[p + ".scales"][ids], self.w[p + ".biases"][ids], **QUANT)
        return w

    def rms(self, p, x, eps=1e-6):
        return mx.fast.rms_norm(x, self.w[p + ".weight"], eps)

    def norm(self, p, x, eps=1e-5):
        return mx.fast.layer_norm(x, self.w[p + ".weight"], self.w[p + ".bias"], eps)

    def mlp(self, p, x, indices=None):
        g = self.linear(p + ".gate_proj", x, indices)
        u = self.linear(p + ".up_proj", x, indices)
        return self.linear(p + ".down_proj", nn.silu(g) * u, indices)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=Path("upstream"))
    ap.add_argument("--output", type=Path, default=Path("models/LLaDA3.0-Live-MLX-8bit"))
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--component", choices=HASHES)
    args = ap.parse_args()
    if args.output.resolve() == args.source.resolve():
        ap.error("Choose a separate output directory")
    if args.download:
        from huggingface_hub import snapshot_download
        snapshot_download(REPO, revision=REV, local_dir=args.source,
                          allow_patterns=["*.json", "*.safetensors", "LEGAL.md", "thinker/LICENSE-APACHE-2.0"])
    for component in ([args.component] if args.component else HASHES):
        convert(args.source, args.output, component)
        mx.clear_cache()


if __name__ == "__main__":
    main()
