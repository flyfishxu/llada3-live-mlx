---
base_model: inclusionAI/LLaDA3.0-Live
base_model_relation: quantized
library_name: mlx
pipeline_tag: text-to-speech
language:
- zh
- en
tags:
- mlx
- apple-silicon
- 8-bit
- speech-to-speech
- full-duplex
- mixture-of-experts
- safetensors
---

# LLaDA3.0-Live · MLX 8-bit

Independent Apple silicon conversion of [inclusionAI/LLaDA3.0-Live](https://huggingface.co/inclusionAI/LLaDA3.0-Live/tree/a6f6eff27417e24a8f90dd04bc9e58ec5f2a55e5). Includes Thinker, Talker, the speech ID mapping and a standalone MLX runtime. The two weight files total 11.94 GB. Use the included runtime for this custom model layout.

## Run locally

From a complete download of this repository, review the Python sources in `runtime/` before installation. Use a native Apple silicon Python. The demo was tested with Python 3.13 and MLX 0.33.0 on an M4 Pro.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./runtime
llada-live --model . tts '你好，很高兴见到你。' -o hello.wav
llada-live --model . reply question.wav -o reply.wav
llada-live --model . serve
```

For the live demo, open [127.0.0.1:8765](http://127.0.0.1:8765). 中文用户可点击“开始通话”，或输入文本生成 24 kHz 语音。通话只在本机处理。建议戴耳机。

## Conversion

| Component | Stored size | Packed matrices |
| --- | ---: | ---: |
| Thinker with audio encoder | 9,086,067,712 bytes | 476 |
| Talker with temporal MTP and waveform decoder | 2,857,448,668 bytes | 366 |

Large BF16 matrices use MLX affine 8-bit packing with group size 64. Experts are stacked per projection. Small gates, MoE routers, convolution and normalization weights retain original precision. The waveform decoder remains FP32. See `runtime/llada_live_mlx/weights.py` for the pinned revision, original hashes and conversion rule. To check the package run `shasum -a 256 -c SHA256SUMS` before installing.

## Scope and evaluation

The runtime processes mono 16 kHz audio in 400 ms chunks and synthesizes 24 kHz audio in 80 ms frames. It supports greedy AR duplex inference and short-form text-to-speech. It does not include self-speculative decoding, long-form KV reindexing or external task execution. See [the runtime guide](runtime/README.md) for details.

One Mandarin question about China’s capital produced the correct spoken answer with 12.22 GB peak MLX allocation on an M4 Pro. A scripted interruption and English speech synthesis were also tested locally. These checks do not establish benchmark parity, real microphone latency or general accuracy. The model can mishear speech, mispronounce words and interrupt incorrectly. Obtain consent for audio processing and validate responses before relying on them.

## Attribution and terms

Original model by Inclusion AI and contributors. See the [project](https://github.com/inclusionAI/LLaDA3.0-Live), [paper](https://arxiv.org/abs/2612.44721) and [model card](https://huggingface.co/inclusionAI/LLaDA3.0-Live). The included Apache 2.0 license applies to inference source code. The conversion makes no additional grant of rights to weights, tokenizers or voice.
