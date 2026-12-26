import os
import tempfile
import unittest

import dgenerate.filelock as filelock_util
from dgenerate.filecache import KeyValueStore


class TestTempFileLock(unittest.TestCase):
    def test_lock_file_is_preserved_for_waiters(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, '.lock')
            with filelock_util.temp_file_lock(path):
                self.assertTrue(os.path.isfile(path))
            self.assertTrue(os.path.isfile(path))

    def test_key_value_store_preserves_its_lock_file(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = os.path.join(directory, 'cache.db')
            store = KeyValueStore(db_path)
            with store:
                store['a'] = 'b'
            self.assertTrue(os.path.isfile(db_path + '.lock'))
