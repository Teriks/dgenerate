import os
import tempfile
import unittest

import dgenerate.filelock as filelock_util


class TestTempFileLock(unittest.TestCase):
    def test_lock_file_is_preserved_for_waiters(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, '.lock')
            with filelock_util.temp_file_lock(path):
                self.assertTrue(os.path.isfile(path))
            self.assertTrue(os.path.isfile(path))
