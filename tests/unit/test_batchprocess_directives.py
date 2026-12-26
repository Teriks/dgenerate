import importlib.util
import os
import tempfile
import unittest
from unittest import mock

import dgenerate.batchprocess as _batchprocess
import dgenerate.batchprocess.configrunnerbuiltins as _builtins


class TestBatchprocessDirectives(unittest.TestCase):

    def _runner(self):
        return _batchprocess.ConfigRunner(injected_args=[])

    def _processor(self):
        return _batchprocess.BatchProcessor(invoker=lambda args: 0, name='test', version='1.0.0')

    def test_rmdir_parents_removes_empty_ancestors(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_cwd = os.getcwd()
            os.chdir(tmp)
            try:
                os.makedirs(os.path.join('a', 'b', 'c'))
                self._runner().run_string(r'\rmdir -p a/b/c')
                self.assertFalse(os.path.exists('a'))
            finally:
                os.chdir(old_cwd)

    def test_rmdir_parents_stops_on_nonempty_parent_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_cwd = os.getcwd()
            os.chdir(tmp)
            try:
                os.makedirs(os.path.join('a', 'b', 'c'))
                keep = os.path.join('a', 'keep.txt')
                with open(keep, 'w', encoding='utf-8') as f:
                    f.write('keep')

                with self.assertRaises(_batchprocess.BatchProcessError):
                    self._runner().run_string(r'\rmdir -p a/b/c')

                self.assertFalse(os.path.exists(os.path.join('a', 'b', 'c')))
                self.assertFalse(os.path.exists(os.path.join('a', 'b')))
                self.assertTrue(os.path.isfile(keep))
            finally:
                os.chdir(old_cwd)

    def test_cp_copies_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_cwd = os.getcwd()
            os.chdir(tmp)
            try:
                os.makedirs(os.path.join('src', 'sub'))
                with open(os.path.join('src', 'sub', 'f.txt'), 'w', encoding='utf-8') as f:
                    f.write('x')

                self._runner().run_string(r'\cp src copy')
                self.assertTrue(os.path.isfile(os.path.join('copy', 'sub', 'f.txt')))

                os.mkdir('dest')
                self._runner().run_string(r'\cp src dest')
                self.assertTrue(os.path.isfile(os.path.join('dest', 'src', 'sub', 'f.txt')))

                with self.assertRaises(_batchprocess.BatchProcessError):
                    self._runner().run_string(r'\cp missing other')
            finally:
                os.chdir(old_cwd)

    def test_rmdir_parents_refuses_nonempty_leaf_and_reports_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_cwd = os.getcwd()
            os.chdir(tmp)
            try:
                os.makedirs(os.path.join('a', 'b'))
                keep = os.path.join('a', 'b', 'keep.txt')
                with open(keep, 'w', encoding='utf-8') as f:
                    f.write('keep')

                with self.assertRaises(_batchprocess.BatchProcessError):
                    self._runner().run_string(r'\rmdir -p a/b')
                self.assertTrue(os.path.isfile(keep))

                with self.assertRaises(_batchprocess.BatchProcessError):
                    self._runner().run_string(r'\rmdir -p does/not/exist')
            finally:
                os.chdir(old_cwd)

    def test_env_quoted_values_and_backslashes(self):
        keys = ('DGEN_T_A', 'DGEN_T_B', 'DGEN_T_SRC', 'DGEN_T_NAME')
        saved = {k: os.environ.get(k) for k in keys}
        try:
            for k in keys:
                os.environ.pop(k, None)
            os.environ['DGEN_T_SRC'] = 'one two'
            os.environ['DGEN_T_NAME'] = 'DGEN_T_B'

            proc = self._processor()
            proc.run_string(r'\env DGEN_T_A="value with spaces" DGEN_T_B=C:\Users\Test\cache')
            self.assertEqual(os.environ['DGEN_T_A'], 'value with spaces')
            self.assertEqual(os.environ['DGEN_T_B'], r'C:\Users\Test\cache')

            proc.run_string(r'\env DGEN_T_A="C:\Program Files\dgenerate\" DGEN_T_B=plain')
            self.assertEqual(os.environ['DGEN_T_A'], 'C:\\Program Files\\dgenerate\\')
            self.assertEqual(os.environ['DGEN_T_B'], 'plain')

            proc.run_string(r'\env DGEN_T_A="$DGEN_T_SRC three" DGEN_T_B=\'$DGEN_T_SRC\''.replace(r"\'", "'"))
            self.assertEqual(os.environ['DGEN_T_A'], 'one two three')
            self.assertEqual(os.environ['DGEN_T_B'], '$DGEN_T_SRC')

            proc.run_string(r'\env "DGEN_T_A=whole quoted" $DGEN_T_NAME=indirect')
            self.assertEqual(os.environ['DGEN_T_A'], 'whole quoted')
            self.assertEqual(os.environ['DGEN_T_B'], 'indirect')

            proc.run_string(r'\env DGEN_T_A="" DGEN_T_B')
            self.assertEqual(os.environ['DGEN_T_A'], '')
            self.assertEqual(os.environ['DGEN_T_B'], '')
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_quote_passes_flags_for_iterables(self):
        self.assertEqual(_builtins.quote(['a b', 'c'], double=True), '"a b" c')
        self.assertEqual(_builtins.quote(['a b', "c'd"], quotes=False), r"a b c\'d")
        self.assertEqual(_builtins.quote(['a"b'], double=True, quotes=False), r'a\"b')

    def test_csv_quotes_fields_with_commas_and_quotes(self):
        self.assertEqual(_builtins.csv(['a,b', 'c']), '"a,b",c')
        self.assertEqual(_builtins.csv(['a"b', 'c']), '"a""b",c')
        self.assertEqual(_builtins.csv([1.0, 0.5, 0.25]), '1.0,0.5,0.25')

    def test_have_feature_flash_attn_uses_underscore_import_name(self):
        seen = []

        def fake_find_spec(name):
            seen.append(name)
            return object() if name == 'flash_attn' else None

        with mock.patch.object(importlib.util, 'find_spec', side_effect=fake_find_spec):
            self.assertTrue(_builtins.have_feature('flash-attn'))
        self.assertEqual(seen, ['flash_attn'])


if __name__ == '__main__':
    unittest.main()
