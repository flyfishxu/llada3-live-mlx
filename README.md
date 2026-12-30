# LLaDA3.0-Live for MLX

Run [Inclusion AI’s LLaDA3.0-Live](https://huggingface.co/inclusionAI/LLaDA3.0-Live) locally on Apple silicon. This independent port includes the audio encoder, Thinker, speech token router, Talker and waveform decoder. It runs directly on MLX and Metal without PyTorch, CUDA or Hugging Face remote code.

[GitHub source](https://github.com/flyfishxu/llada3-live-mlx) · [8-bit weights on Hugging Face](https://huggingface.co/mlx-community/LLaDA3.0-Live-8bit)

## Quick start

Use Python 3.11 or later on Apple silicon with a compatible MLX Metal wheel. The following commands install the runtime, download the 11.94 GB checkpoint and launch the local voice demo. Tested with Python 3.13, MLX 0.33.0 and tokenizers 0.23.3 on a 48 GB M4 Pro.

```sh
git clone https://github.com/flyfishxu/llada3-live-mlx.git
cd llada3-live-mlx
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -c "from huggingface_hub import snapshot_download; snapshot_download('mlx-community/LLaDA3.0-Live-8bit', local_dir='models/LLaDA3.0-Live-MLX-8bit')"
python -m llada_live_mlx serve
```

Open [127.0.0.1:8765](http://127.0.0.1:8765). The single-user demo keeps processing microphone input during speech playback. Starting a new call replaces the previous session. The server releases idle models after three minutes. Microphone audio is processed locally in memory. The demo does not run external tasks. To stop a foreground server, press Ctrl+C.

```sh
python -m llada_live_mlx tts 'Welcome to the demo.' --language en -o english.wav
python -m llada_live_mlx reply question.wav --language en -o reply.wav
python -m llada_live_mlx reply question.wav --language en --text-only
```

The replay command mixes input channels down to mono and resamples to 16 kHz. It appends up to 30 silent 400 ms chunks to let speech finish. Increase `--tail` for longer answers. Output WAVs concatenate spoken audio at 24 kHz and omit listening gaps. `--verbose` prints raw model events that can contain sensitive text. Obtain consent before recording others.

## Convert the original weights (optional)

Skip conversion if you downloaded the 8-bit checkpoint. To build it yourself, allow about 40 GB of free disk space. The converter verifies both original SHA-256 digests against [revision a6f6eff](https://huggingface.co/inclusionAI/LLaDA3.0-Live/tree/a6f6eff27417e24a8f90dd04bc9e58ec5f2a55e5).

```sh
python -m llada_live_mlx.weights --download
python -m llada_live_mlx --model upstream serve
```

For an existing original snapshot, use `python -m llada_live_mlx.weights --source /path/to/snapshot`. To use a different model root, place `--model /path/to/root` before the subcommand.

## Implementation and limits

- Each 400 ms audio chunk contributes five embeddings. The encoder uses eight previous CNN chunks. The Thinker alternates three causal KDA layers with one MLA layer, with grouped top-8 routing over 128 experts after the first dense layer.
- The custom Metal scan keeps the recurrent state in FP32. Stacked expert weights use MLX gather operations. The converter applies 8-bit affine quantization in groups of 64 to large BF16 projections, embeddings and expert matrices. Router weights, small gates, convolutions, normalization and the FP32 waveform decoder retain their original precision.
- Only validated speech IDs enter the streaming router. The Talker emits 16 codebooks per 80 ms frame with persistent KV and decoder state. A listen event cancels queued speech. Delegation requests are parsed and never executed.
- This version implements greedy autoregressive Thinker decoding. Self-speculative block diffusion, external agent integration, long-form Talker cache reindexing and batched serving are outside this port. Each voice segment is limited to 600 frames by default. Start a fresh call before reaching 32,768 tokens. The model format requires this runtime.
- First-use compilation and memory pressure can make a tick take longer than 400 ms. Real-time behavior and interruption timing vary with hardware, load and audio conditions. Outputs can vary with quantization and sampling.

## Local verification

One synthetic Mandarin question asking for China’s capital was replayed through the full pipeline on the M4 Pro. Both configurations answered Beijing. Time includes loading, prefill, replay, synthesis and file writing in one process per run, without pacing to microphone time. These are individual runs with different generated durations and cache states.

| Configuration | Weight files, decimal GB | Peak MLX allocation, GB | Wall time | Reply audio |
| --- | ---: | ---: | ---: | ---: |
| Original mixed precision | 22.06 | 22.30 | 9.12 s | 1.92 s |
| MLX affine 8-bit | 11.94 | 12.22 | 3.78 s | 2.00 s |

A second recording interrupted a story with an arithmetic question. The session switched from response to listen and then answered the new question. Browser testing used a prerecorded audio stream. Physical echo cancellation and live microphone latency remain unmeasured.

Run the small Metal scan and expert projection checks with `python -m unittest discover -s tests`. For packaging, `python scripts/prepare_hf.py` adds this runtime, a model card, notices and file checksums to the converted directory without uploading it.

## Attribution

This project includes the [MIT license](LICENSE) and retains [Apache 2.0](LICENSE-APACHE-2.0) for upstream source and adaptations. See [NOTICE](NOTICE), [LICENSE](LICENSE) and [LEGAL.md](LEGAL.md). Refer to the [upstream project](https://github.com/inclusionAI/LLaDA3.0-Live) and [technical report](https://arxiv.org/abs/2612.44721) for the original work. Confirm the terms for redistribution of the checkpoint separately before publishing weights.
