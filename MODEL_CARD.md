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

8-bit MLX conversion of [inclusionAI/LLaDA3.0-Live](https://huggingface.co/inclusionAI/LLaDA3.0-Live) for English and Chinese speech on Apple silicon. The Thinker and Talker weights total 11.94 GB.

## Run with Python

From the downloaded model directory, install the [MLX runtime from GitHub](https://github.com/flyfishxu/llada3-live-mlx) using Python 3.11 or later.

```sh
python -m pip install git+https://github.com/flyfishxu/llada3-live-mlx.git
python -m llada_live_mlx --model . serve
```

Open [the local demo](http://127.0.0.1:8765).
