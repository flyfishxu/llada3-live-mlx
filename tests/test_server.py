import socket
import threading
import unittest
from http.client import HTTPConnection

import numpy as np

from llada_live_mlx.microphone import Microphone, remove_playback
from llada_live_mlx.server import Demo, Handler


class TestServer(unittest.TestCase):
    def test_noise_and_delayed_playback_do_not_open_a_turn(self):
        mic = Microphone(-37)
        rng = np.random.default_rng(5)
        ref = rng.normal(0, 0.12, 6400).astype(np.float32)
        room = rng.normal(0, 0.005, 6400).astype(np.float32)
        self.assertEqual(mic.process(room, ref)[2], "quiet")
        echo = np.concatenate([ref[-1600:], np.zeros(4800, np.float32)])
        clean, _, kind, _, _ = mic.process(room + 0.6 * echo, np.zeros_like(ref))
        self.assertEqual(kind, "echo")
        self.assertFalse(clean.any())
        self.assertEqual(mic.process(10 * room, np.zeros_like(ref))[2], "noise")

    def test_remove_playback_preserves_independent_signal(self):
        rng = np.random.default_rng(6)
        ref = rng.normal(0, 0.1, 12800).astype(np.float32)
        near = rng.normal(0, 0.06, 6400).astype(np.float32)
        clean, _ = remove_playback(near + 0.7 * ref[5120:11520], ref)
        self.assertLess(np.mean((clean - near)**2), 0.01 * np.mean(near**2))

    def test_idle_browser_connection_does_not_block_requests(self):
        with Demo(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, args=(0.02,))
            thread.start()
            try:
                with socket.create_connection(server.server_address) as idle:
                    idle.sendall(b"GET / HTTP/1.1\r\n")
                    client = HTTPConnection(*server.server_address, timeout=2)
                    try:
                        client.request("GET", "/health")
                        self.assertEqual(client.getresponse().status, 200)
                    finally:
                        client.close()
            finally:
                server.shutdown()
                thread.join()
