"""Per-call microphone filtering after the browser's echo and noise processing."""
import numpy as np
from silero_vad_lite import SileroVAD


def remove_playback(wave, reference):
    """Subtract a delayed copy of playback, leaving independent speech intact."""
    # The previous and current render blocks cover up to 400 ms of delay.
    n = len(wave)
    if not np.any(reference) or not np.any(wave):
        return wave, 0.
    # Only valid shifts are used, so no zero padding beyond len(reference) is needed.
    cross = np.fft.irfft(np.fft.rfft(reference) * np.fft.rfft(wave, len(reference)).conj())[:n+1]
    energy = np.concatenate(([0.], np.cumsum(reference * reference, dtype=np.float64)))
    power = energy[n:] - energy[:-n]
    similarity = np.abs(cross) / np.sqrt(np.maximum(power * np.dot(wave, wave), 1e-12))
    offset = int(np.argmax(similarity))
    score = float(similarity[offset])
    if score < 0.30 or power[offset] < 1e-6:
        return wave, score
    gain = float(cross[offset] / power[offset])
    return wave - gain * reference[offset:offset+n], score


class Microphone:
    def __init__(self, threshold_db):
        self.threshold = 10 ** (threshold_db / 20)
        self.vad = SileroVAD(16000)
        self.pending = np.empty(0, dtype=np.float32)
        self.previous = np.zeros(6400, dtype=np.float32)
        self.playback_tail = 0

    def process(self, wave, playback):
        rms = float(np.sqrt(np.mean(wave * wave)))
        db = round(20 * np.log10(max(rms, 1e-5)))
        reference = np.concatenate([self.previous, playback])
        self.previous = playback.copy()
        self.playback_tail = 2 if np.any(playback) else max(0, self.playback_tail - 1)
        clean, echo = remove_playback(wave, reference)

        # A 400 ms input block contains 12.5 Silero windows. Carry the remainder.
        data = np.concatenate([self.pending, clean])
        end = len(data) // 512 * 512
        self.pending = data[end:].copy()
        scores = np.array([self.vad.process(frame.tobytes()) for frame in data[:end].reshape(-1, 512)])
        # Require sustained speech. Brief peaks alone cannot start another turn.
        threshold = self.threshold * (1.8 if self.playback_tail else 1.)
        frames = np.mean(clean.reshape(-1, 320) ** 2, axis=1)
        loud = frames >= threshold ** 2
        speech = scores >= (0.65 if self.playback_tail else 0.5)
        # Preserve high-confidence onsets near the end of a capture block.
        onset = not self.playback_tail and np.all(scores[-2:] >= 0.9)
        if echo >= 0.3 and np.mean(clean * clean) < threshold ** 2:
            reason = "echo"
        elif not np.any(loud[:-2] & loud[1:-1] & loud[2:]):
            reason = "quiet"
        elif not onset and not np.any(speech[:-2] & speech[1:-1] & speech[2:]):
            reason = "noise"
        else:
            reason = "voice"
        return (clean if reason == "voice" else np.zeros_like(wave)), db, reason, float(scores.max()), echo
