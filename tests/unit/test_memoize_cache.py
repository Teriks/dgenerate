import types
import unittest

import dgenerate.memoize as memoize


class TestMemoizeCache(unittest.TestCase):
    def test_nested_disable_restores_the_previous_flag(self):
        self.assertFalse(memoize._MEMOIZE_DISABLED)
        with memoize.disable_memoization_context(True):
            self.assertTrue(memoize._MEMOIZE_DISABLED)
            with memoize.disable_memoization_context(False):
                self.assertFalse(memoize._MEMOIZE_DISABLED)
            self.assertTrue(memoize._MEMOIZE_DISABLED)
        self.assertFalse(memoize._MEMOIZE_DISABLED)

    def test_un_cache_via_extra_identity_clears_every_key(self):
        cache = memoize.ObjectCache('extra')
        member = object()
        value = types.SimpleNamespace(member=member)
        cache.cache('k', value, extra_identities=[lambda item: item.member])
        self.assertEqual(cache.get_hash_key(member), 'k')
        cache.un_cache(member)
        self.assertEqual(len(cache), 0)
        with self.assertRaises(memoize.ObjectCacheKeyError):
            cache.get_hash_key(value)
        with self.assertRaises(memoize.ObjectCacheKeyError):
            cache.get_hash_key(member)
