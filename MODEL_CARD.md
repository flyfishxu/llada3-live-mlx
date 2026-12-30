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

# mlx-community/LLaDA3.0-Live-8bit

This is an 8-bit MLX conversion of [inclusionAI/LLaDA3.0-Live](https://huggingface.co/inclusionAI/LLaDA3.0-Live) for full-duplex voice conversations and text-to-speech in English and Chinese on Apple silicon.

The [llada3-live-mlx](https://github.com/flyfishxu/llada3-live-mlx) converter uses MLX 0.33.0 with 8-bit affine quantization and a group size of 64. The waveform decoder stays in FP32.

| Component | Weights | Function |
| --- | ---: | --- |
| Thinker | 9.09 GB | Processes 16 kHz audio in 400 ms chunks and generates replies |
| Talker | 2.86 GB | Streams 24 kHz speech in 80 ms frames |

## Use with llada3-live-mlx

Install the [Python runtime](https://github.com/flyfishxu/llada3-live-mlx) on macOS with Python 3.11 or later.

```bash
python -m pip install git+https://github.com/flyfishxu/llada3-live-mlx.git
```

### Live conversation

Download the full checkpoint (11.94 GB of weights) and start the local demo. If you already have the model, run the last command from its root directory.

```bash
hf download mlx-community/LLaDA3.0-Live-8bit --local-dir LLaDA3.0-Live-8bit
cd LLaDA3.0-Live-8bit
python -m llada_live_mlx --model . serve
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765), select **Start call** and allow microphone access. The model keeps listening while it speaks, so you can interrupt a reply.

### Speech-to-speech

From the model directory, pass a recorded question to the Thinker and save the spoken response. Use `--language zh` for Chinese speech.

```bash
python -m llada_live_mlx --model . reply question.wav --language en -o reply.wav
```

### Text-to-speech in Python

For speech synthesis alone, only the Talker is required. To download it separately, run `hf download mlx-community/LLaDA3.0-Live-8bit --include "talker/*" --local-dir .` in an empty directory.

```python
from pathlib import Path

import soundfile as sf
from llada_live_mlx.talker import Talker

talker = Talker(Path("."))
with sf.SoundFile("hello.wav", "w", samplerate=24000, channels=1) as audio:
    for frame in talker.stream("Hello from Apple silicon.", language="en"):
        audio.write(frame)
```

See the [original model card](https://huggingface.co/inclusionAI/LLaDA3.0-Live) for the architecture and the [MLX implementation notes](https://github.com/flyfishxu/llada3-live-mlx#implementation-and-limits) for supported features. This port uses greedy autoregressive decoding and does not execute external tasks.
