"""Connect one 400 ms Thinker tick to five 80 ms Talker frames."""
from collections import deque
import json

import numpy as np

from .instruct import select_instruct
from .talker import Speech
from .thinker import Session


class Call:
    def __init__(self, thinker, talker, root, language="zh", *, prompt=None, expressive=False):
        self.expressive = expressive
        self.session = Session(thinker, prompt, expressive=expressive)
        self.talker = talker
        self.language = language
        self.mapping = json.loads((root / "router/mapping.json").read_text())["qwen_ids_by_live_id"]
        self.reset_voice()

    def reset_voice(self):
        self.queue = deque()
        self.current = None
        self.frames = None
        self.pending_attributes = []

    def step(self, wave):
        event = self.session.step(wave)
        if event["state"] == "listen":
            self.reset_voice()
        if self.expressive and event["attributes"] and self.current is None:
            self.pending_attributes.extend(event["attributes"])
        if event["state"] in ("response", "backchannel") and event["text_token_ids"]:
            if self.current is None:
                self.current = Speech(instruct=select_instruct(self.pending_attributes))
                event["voice_style"] = self.current.instruct
                self.queue.append(self.current)
            for idx in event["text_token_ids"]:
                if not 0 <= idx < len(self.mapping):
                    raise ValueError("Expected ordinary speech token")
                self.current.append(self.mapping[idx])
        if event["turn_eos"] or event["delegation_started"] or event["state"] == "silence":
            if self.current is not None:
                self.current.done = True
                self.current = None
            self.pending_attributes = []
        return event, self.drain()

    def drain(self):
        """Continue queued speech even when the microphone is quiet."""
        audio = []
        while self.queue and len(audio) < 5:
            if self.frames is None:
                self.frames = self.talker.frames(self.queue[0], self.language, instruct=self.queue[0].instruct)
            frame = next(self.frames, None)
            if frame is None:
                self.queue.popleft()
                self.frames = None
            else:
                audio.append(frame)
        return np.concatenate(audio) if audio else np.empty(0, dtype=np.float32)
