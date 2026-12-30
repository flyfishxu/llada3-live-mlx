# LLaDA3.0-Live for MLX

Run [Inclusion AI’s LLaDA3.0-Live](https://huggingface.co/inclusionAI/LLaDA3.0-Live) locally on Apple silicon. This independent port includes the audio encoder, Thinker, speech token router, Talker and waveform decoder. It runs directly on MLX and Metal without PyTorch, CUDA or Hugging Face remote code.

[GitHub source](https://github.com/flyfishxu/llada3-live-mlx) · [8-bit weights on Hugging Face](https://huggingface.co/mlx-community/LLaDA3.0-Live-8bit)

## Install once

Use Python 3.11 or later on Apple silicon. Tested with Python 3.13 and MLX 0.33.0 on a 48 GB M4 Pro.

```sh
git clone https://github.com/flyfishxu/llada3-live-mlx.git
cd llada3-live-mlx
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/hf download mlx-community/LLaDA3.0-Live-8bit --local-dir models/LLaDA3.0-Live-MLX-8bit
```

Skip the download if you already have the 11.94 GB checkpoint.

If you are upgrading an existing checkout, run `git pull --ff-only` and `.venv/bin/python -m pip install -e .` to update dependencies. You can reuse the existing weights.

## Start a call

From the project directory, run this command each time you want to start the server.

```sh
.venv/bin/python -m llada_live_mlx serve
```

Open [127.0.0.1:8765](http://127.0.0.1:8765), choose the voice language and select **Start call**. Allow microphone access, then ask a question and pause. The model processes speech directly. The text area shows the assistant’s replies. The microphone remains active during playback so you can interrupt. A completed turn requires fresh voice input before the next reply. By default, calls and file replay use the checkpoint’s original prompt and date handling. The model may request a task, but the demo has no external tools and does not execute requests.

Turn on **Expressive voice** before starting a call to use the checkpoint’s built-in `para` preset. Try saying “Talk to me in an angry voice.” The model chooses whether to add a style tag. The Talker uses one instruction per reply, prioritizing dialect, then emotion, then delivery style. Untagged replies use the normal voice. End the call to change the preset. With `serve --verbose`, the terminal shows the selected Talker style for each expressive reply.

Keep the terminal open. Press **Ctrl+C** to stop the server. Models load on the first call and unload after three idle minutes. For a checkpoint in another location, put `--model /path/to/model` before `serve`.

### Troubleshoot a silent call

Start with `--verbose` to print one line per 400 ms of input. The default log shows state changes, slow chunks and periodic updates. Neither mode logs call audio or dialogue text.

```sh
.venv/bin/python -m llada_live_mlx serve --verbose
```

The waveform follows your microphone. **Call details** shows the last chunk processed by the server.

- If the waveform moves but the chunk count stalls, check the terminal for request or inference errors.
- `voice` opens a turn. `quiet`, `noise` and `echo` indicate filtered input. The level is measured before filtering. If normal speech is too quiet, try `serve --verbose --silence-db -48`. If background noise passes through, try `--silence-db -33`. The default is -37 dBFS.
- The browser requests echo cancellation and noise suppression. The local server also compares microphone audio with a synchronized copy of playback, subtracts correlated audio and uses [Silero VAD Lite](https://pypi.org/project/silero-vad-lite/) for speech detection. `vad` shows the peak speech score and `echo` measures similarity to playback. This cannot reliably distinguish other people or TV speech from the caller. Headphones help in reflective rooms.
- If input stays near -100 dBFS while you speak, check the selected microphone and the browser’s microphone permissions.
- `listen` and `silence` are model states. A `response` or `backchannel` can produce speech. A nonzero `reply` duration means the server generated audio. If you see replies but hear nothing, check the browser tab and output device.
- Sustained processing times above 400 ms cause the call to fall behind. Close other GPU-intensive apps and retry.

## Work with recordings

```sh
.venv/bin/python -m llada_live_mlx tts 'Welcome to the demo.' --language en -o english.wav
.venv/bin/python -m llada_live_mlx reply question.wav --language en -o reply.wav
.venv/bin/python -m llada_live_mlx reply question.wav --language en --text-only
```

The replay command mixes input channels down to mono and resamples to 16 kHz. It appends up to 30 silent 400 ms chunks to let speech finish. Increase `--tail` for longer answers. Output WAVs concatenate spoken audio at 24 kHz and omit listening gaps. For file replay, `reply --verbose` prints raw model events that can contain sensitive text. Obtain consent before recording others.

## Convert the original weights (optional)

Skip conversion if you downloaded the 8-bit checkpoint. To build it yourself, allow about 40 GB of free disk space. The converter verifies both original SHA-256 digests against [revision a6f6eff](https://huggingface.co/inclusionAI/LLaDA3.0-Live/tree/a6f6eff27417e24a8f90dd04bc9e58ec5f2a55e5).

```sh
.venv/bin/python -m llada_live_mlx.weights --download
.venv/bin/python -m llada_live_mlx --model upstream serve
```

For an existing original snapshot, use `.venv/bin/python -m llada_live_mlx.weights --source /path/to/snapshot`. To use a different model root, place `--model /path/to/root` before the subcommand.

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

Run the small Metal scan and expert projection checks with `.venv/bin/python -m unittest discover -s tests`. For packaging, `.venv/bin/python scripts/prepare_hf.py` copies the model card to the converted directory. Install the runtime from GitHub.

## Attribution

This project includes the [MIT license](LICENSE) and retains [Apache 2.0](licenses/LICENSE-APACHE-2.0) for upstream source and adaptations. See [NOTICE](licenses/NOTICE), [LICENSE](LICENSE) and [LEGAL.md](licenses/LEGAL.md). Refer to the [upstream project](https://github.com/inclusionAI/LLaDA3.0-Live) and [technical report](https://arxiv.org/abs/2612.44721) for the original work. Confirm the terms for redistribution of the checkpoint separately before publishing weights.
