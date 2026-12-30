import argparse
import math
from pathlib import Path
import time

import mlx.core as mx
import numpy as np
import soundfile as sf

from .live import Call
from .talker import Talker
from .thinker import Thinker, Session


def chunks(path, silence):
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Expected a nonempty finite recording")
    audio = audio.mean(axis=1)
    if rate != 16000:
        from scipy.signal import resample_poly
        factor = math.gcd(rate, 16000)
        audio = resample_poly(audio, 16000 // factor, rate // factor)
    return np.pad(audio, (0, -len(audio) % 6400 + silence * 6400)).reshape(-1, 6400)


def main():
    parser = argparse.ArgumentParser(description="Run LLaDA3.0-Live on Apple silicon")
    parser.add_argument("--model", type=Path, default=Path("models/LLaDA3.0-Live-MLX-8bit"))
    modes = parser.add_subparsers(dest="mode", required=True)
    tts = modes.add_parser("tts", help="Synthesize a short utterance")
    tts.add_argument("text")
    tts.add_argument("--instruct", default="")
    tts.add_argument("--language", choices=["auto", "zh", "en"], default="auto")
    tts.add_argument("--seed", type=int, default=43)
    tts.add_argument("-o", "--output", type=Path, default=Path("speech.wav"))
    reply = modes.add_parser("reply", help="Replay a recording through a duplex session")
    reply.add_argument("audio", type=Path)
    reply.add_argument("--text-only", action="store_true")
    reply.add_argument("--language", choices=["zh", "en"], default="zh")
    reply.add_argument("--tail", type=int, default=30, help="Additional silent ticks of 400 ms")
    reply.add_argument("--verbose", action="store_true")
    reply.add_argument("-o", "--output", type=Path, default=Path("reply.wav"))
    serve = modes.add_parser("serve", help="Local microphone and speech synthesis demo")
    serve.add_argument("--verbose", action="store_true", help="Log input level and timing for each 400 ms chunk")
    serve.add_argument("--silence-db", type=int, default=-37, metavar="DB",
                       help="Microphone silence threshold in dBFS (default -37, range -90 to -6)")
    serve.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.mode == "serve":
        from .server import serve_local
        if not -90 <= args.silence_db <= -6:
            parser.error("--silence-db must be between -90 and -6")
        return serve_local(args.model, args.port, args.verbose, args.silence_db)
    start = time.perf_counter()
    if args.mode == "tts":
        frames = list(Talker(args.model).stream(args.text, args.language, args.instruct, args.seed))
    else:
        if not 0 <= args.tail <= 300:
            parser.error("Choose 0 to 300 tail ticks")
        if not args.text_only and args.audio.resolve() == args.output.resolve():
            parser.error("Choose an output separate from the recording")
        thinker = Thinker(args.model)
        call = Session(thinker) if args.text_only else Call(thinker, Talker(args.model), args.model, args.language)
        frames = []
        data = chunks(args.audio, args.tail)
        turn_done = False
        for i, chunk in enumerate(data):
            tick = time.perf_counter()
            if args.text_only:
                event = call.step(chunk)
            else:
                event, audio = call.step(chunk)
                if len(audio):
                    frames.append(audio)
            if args.verbose:
                print(f"{i:3d} {time.perf_counter()-tick:.3f}s {event['raw']}", flush=True)
            else:
                print(event["text"], end="\n" if event["turn_eos"] else "", flush=True)
            if event["state"] == "listen" or event["text_token_ids"]:
                turn_done = False
            turn_done |= event["turn_eos"]
            if i >= len(data) - args.tail - 1 and turn_done and (args.text_only or not call.queue):
                break
        if not args.text_only and call.queue:
            raise SystemExit("Reply incomplete. Increase --tail for a longer reply.")
        if not args.text_only and not frames:
            raise SystemExit("No speech produced. Try --verbose or a longer --tail.")
    if frames:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        audio = np.concatenate(frames)
        sf.write(args.output, audio, 24000, subtype="PCM_16")
        print(f"{args.output} ({len(audio)/24000:.2f}s at 24 kHz)")
    print(f"Elapsed {time.perf_counter()-start:.2f}s, MLX peak {mx.get_peak_memory()/1e9:.2f} GB")


if __name__ == "__main__":
    main()
