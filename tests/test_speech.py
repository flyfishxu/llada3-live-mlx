import unittest

from llada_live_mlx.protocol import DelegationStream, DuplexProtocol
from llada_live_mlx.thinker import Session


class TestSpeech(unittest.TestCase):
    def setUp(self):
        # Exercise the real protocol parser without loading a checkpoint.
        protocol = DuplexProtocol.__new__(DuplexProtocol)
        protocol.ids = dict(response=1, backchannel=2, silence=3, listen=4, turn_eos=5, im_end=6)
        protocol.attrs = {7: "生气"}
        protocol.special = set(range(1, 10))
        protocol.tags = DelegationStream(8, 9)
        tokens = {10: "LL", 11: "a", 12: "DA", 13: "-", 14: "L", 15: "ive"}
        protocol.tokenizer = self
        self.decode = lambda ids, **kw: "".join(tokens.get(i, "") for i in ids)
        self.session = Session.__new__(Session)
        self.session.protocol = protocol
        self.session.expressive = True

    def test_duplicate_and_long_body_preserve_speech_and_next_chunk(self):
        body = [10, 11, 12, 13, 14, 15]
        event = self.session._parse_reply([1, 7, 7, *body, 6])
        self.assertEqual(event["attributes"], ["生气"])
        self.assertEqual(event["text_token_ids"], body)
        self.assertEqual(event["text"], "LLaDA-Live")
        self.assertTrue(self.session._parse_reply([1, 5, 6])["turn_eos"])

    def test_reject_incomplete_or_mixed_task_blocks(self):
        for tail in ([], [8, 10, 9, 6]):
            self.session.protocol.reset()
            with self.assertRaises(ValueError):
                self.session._parse_reply([1, 7, 7, 10, 11, 12, 13, 14, 15, *tail])
