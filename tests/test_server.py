import socket
import threading
import unittest
from http.client import HTTPConnection

import numpy as np

from llada_live_mlx.server import Demo, Handler, microphone_input


class TestServer(unittest.TestCase):
    def test_pause_and_short_syllable(self):
        wave = np.full(6400, 0.005, dtype=np.float32)
        silence, db, gated = microphone_input(wave, -37)
        self.assertEqual((db, gated), (-46, True))
        self.assertEqual(silence.shape, wave.shape)
        self.assertFalse(silence.any())
        wave[320:1280] = 0.025
        self.assertFalse(microphone_input(wave, -37)[2])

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
