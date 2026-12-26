import os
import time
import unittest

from dgenerate.console.stdinpipe import StdinPipe


class TestStdinPipe(unittest.TestCase):
    def test_close_read_then_close_does_not_raise(self):
        pipe = StdinPipe()
        pipe.close_read()
        pipe.close()
        pipe.close_read()

    def test_close_returns_when_the_pipe_is_full(self):
        pipe = StdinPipe()
        try:
            payload = b'x' * 4096
            for _ in range(64):
                try:
                    pipe.write(payload)
                except Exception:
                    break
            started = time.time()
            pipe.close()
            self.assertLess(time.time() - started, 2.0)
        finally:
            if pipe.pipe_read is not None:
                try:
                    os.close(pipe.pipe_read)
                except OSError:
                    pass
