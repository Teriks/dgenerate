import datetime
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import dgenerate.webcache as _webcache
from dgenerate.filecache import WebCacheExpiryParseError, WebFileCache

_REPO = pathlib.Path(__file__).resolve().parents[2]

_VARIABLES = (
    'DGENERATE_CACHE',
    'DGENERATE_WEB_CACHE_EXPIRY_DELTA',
    'DGENERATE_WEB_CACHE_PARTIAL_EXPIRY_DELTA',
    'DGENERATE_OFFLINE_MODE',
)


def _add_aged_file(directory, days: float) -> str:
    """Put a png in a web cache at ``directory`` which was downloaded ``days`` ago."""
    cache = WebFileCache(
        os.path.join(directory, 'cache.db'), str(directory), expiry_delta='forever')
    path = cache.add('https://example.com/a.png', b'png', {'mime-type': 'image/png'}, 'png').path
    created = datetime.datetime.now() - datetime.timedelta(days=days)
    with cache.kv_store as kv:
        kv.cursor.execute('UPDATE store SET creation_date=?', (created,))
    return path


class LazyWebCacheTest(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp.cleanup)
        self.root = pathlib.Path(self._temp.name)

        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in _VARIABLES:
            os.environ.pop(name, None)
        os.environ['DGENERATE_CACHE'] = str(self.root / 'first')

        # A private copy, so the process wide cache is left alone.
        spec = importlib.util.spec_from_file_location('_webcache_copy', _webcache.__file__)
        self.webcache = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.webcache)

    def test_import_and_offline_mode_do_not_create_the_cache(self):
        self.webcache.enable_offline_mode()
        self.assertTrue(self.webcache.is_offline_mode())
        self.assertTrue(self.webcache.is_downloadable_url('https://example.com'))
        self.assertNotIn('cache', vars(self.webcache))
        self.assertFalse((self.root / 'first').exists())

    def test_expiry_set_after_import_protects_an_old_file(self):
        path = _add_aged_file(self.root / 'first' / 'web', days=3)
        os.environ['DGENERATE_WEB_CACHE_EXPIRY_DELTA'] = 'days=7'
        self.webcache.reload_settings()
        self.assertTrue(os.path.exists(path))

    def test_default_expiry_still_removes_an_old_file(self):
        path = _add_aged_file(self.root / 'first' / 'web', days=3)
        self.assertIsNotNone(self.webcache.cache)
        self.assertFalse(os.path.exists(path))

    def test_reload_applies_changes_and_keeps_offline_mode(self):
        first = self.webcache.cache
        self.webcache.reload_settings()
        self.assertIs(self.webcache.cache, first)

        self.webcache.enable_offline_mode()
        os.environ['DGENERATE_CACHE'] = str(self.root / 'second')
        os.environ['DGENERATE_WEB_CACHE_PARTIAL_EXPIRY_DELTA'] = 'days=2'
        self.webcache.reload_settings()

        second = self.webcache.cache
        self.assertIsNot(second, first)
        self.assertEqual(pathlib.Path(second.cache_dir), self.root / 'second' / 'web')
        self.assertEqual(second.partial_expiry_delta, datetime.timedelta(days=2))
        self.assertTrue(second.local_files_only)

    def test_cache_env_path_expands_user(self):
        os.environ['DGENERATE_CACHE'] = '~/dgenerate-cache-expand'
        expanded = os.path.expanduser('~/dgenerate-cache-expand')
        self.assertEqual(
            os.path.normcase(self.webcache.get_web_cache_directory()),
            os.path.normcase(os.path.join(expanded, 'web')))

    def test_offline_mode_context_restores_the_previous_mode(self):
        with self.webcache.offline_mode_context():
            self.assertTrue(self.webcache.cache.local_files_only)
        self.assertFalse(self.webcache.cache.local_files_only)

    def test_invalid_expiry_names_the_variable_and_deletes_nothing(self):
        path = _add_aged_file(self.root / 'first' / 'web', days=3)
        for name in _VARIABLES[1:3]:
            with self.subTest(name), mock.patch.dict(os.environ, {name: 'bogus;days=1,'}):
                with self.assertRaisesRegex(WebCacheExpiryParseError, name):
                    self.webcache.reload_settings()
        self.assertTrue(os.path.exists(path))


_REPORT = '''
import json, sys
import dgenerate
import dgenerate.auto1111_metadata as a, dgenerate.webcache as w
import dgenerate.pipelinewrapper.pipelines as p
imported_with_cache = 'cache' in vars(w)
invoked = []
import dgenerate.image_process, dgenerate.invoker
def _record(name):
    def record(args, **kwargs):
        invoked.append([name, list(args), kwargs.get('config_overrides')])
        return 0
    return record
if '--version' not in sys.argv:
    dgenerate.invoke_dgenerate = dgenerate.invoker.invoke_dgenerate = _record('dgenerate')
    dgenerate.image_process.invoke_image_process = _record('image_process')
try:
    dgenerate.main(sys.argv[1:])
except SystemExit as e:
    code = e.code
else:
    code = 0
print('REPORT' + json.dumps({
    'code': code,
    'imported_with_cache': imported_with_cache,
    'web': w.cache.cache_dir if 'cache' in vars(w) else None,
    'expiry': str(w.cache.expiry_delta) if 'cache' in vars(w) else None,
    'offline': w.is_offline_mode(),
    'all_offline': [m.is_offline_mode() for m in (
        dgenerate, dgenerate.hfhub, w, dgenerate.spacycache, dgenerate.translators)],
    'invoked': invoked,
    'hashes': a._checkpoint_hash_store().db_path,
    'converted': p._get_component_cache_store('unet').db_path,
}))
'''


class InitDgenTest(unittest.TestCase):
    def _run(self, home: pathlib.Path, init: str, *args, **variables):
        (home / '.dgenerate').mkdir(parents=True)
        (home / '.dgenerate' / 'init.dgen').write_text(init, encoding='utf-8')
        # Other tests put the Hugging Face variables in this process.
        unset = {*_VARIABLES, 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE'}
        env = {k: v for k, v in os.environ.items() if k not in unset}
        env.update(HOME=str(home), USERPROFILE=str(home),
                   PYTHONPATH=str(_REPO), PYTHONIOENCODING='utf-8', **variables)
        result = subprocess.run(
            [sys.executable, '-c', _REPORT, *args], env=env, cwd=home,
            stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding='utf-8')
        output = result.stdout + result.stderr
        reports = [line for line in result.stdout.splitlines() if line.startswith('REPORT')]
        self.assertEqual(len(reports), 1, output)
        return json.loads(reports[0][len('REPORT'):]), output

    def test_init_dgen_configures_every_cache_before_anything_expires(self):
        with tempfile.TemporaryDirectory() as temp:
            home, cache = pathlib.Path(temp, 'home'), pathlib.Path(temp, 'cache')
            path = _add_aged_file(cache / 'web', days=3)
            report, output = self._run(
                home,
                # Relative to the working directory, \\env values cannot contain spaces.
                '\\env DGENERATE_CACHE=../cache\n'
                '\\env DGENERATE_WEB_CACHE_EXPIRY_DELTA=days=7\n',
                '--offline-mode', '--version')

            self.assertFalse(report['imported_with_cache'], output)
            self.assertEqual((home / report['web']).resolve(), (cache / 'web').resolve())
            self.assertEqual(report['expiry'], '7 days, 0:00:00')
            self.assertTrue(report['offline'])
            for name in ('hashes', 'converted'):
                self.assertTrue((home / report[name]).resolve().is_relative_to(cache.resolve()), report)
            self.assertIn('diffusers_converted', pathlib.Path(report['converted']).parts)
            self.assertTrue(os.path.exists(path), 'expired by the default rules')
            self.assertFalse((home / '.cache' / 'dgenerate' / 'web').exists())

    def test_offline_mode_variable_matches_the_argument_on_the_command_line(self):
        for init, variables in (
                ('\\env DGENERATE_OFFLINE_MODE=1\n', {}),
                ('', {'DGENERATE_OFFLINE_MODE': 'true'})):
            with self.subTest(init=init, variables=variables), tempfile.TemporaryDirectory() as temp:
                report, output = self._run(
                    pathlib.Path(temp, 'home'), init, '--no-stdin', 'model', **variables)
                self.assertEqual(report['all_offline'], [True] * 5, output)
                self.assertEqual(report['invoked'], [['dgenerate', ['--offline-mode', 'model'], None]])

    def test_offline_mode_stays_off_unless_requested(self):
        with tempfile.TemporaryDirectory() as temp:
            report, output = self._run(
                pathlib.Path(temp, 'home'), '\\env DGENERATE_OFFLINE_MODE=0\n', '--no-stdin', 'model')
            self.assertEqual(report['all_offline'], [False] * 5, output)
            self.assertEqual(report['invoked'], [['dgenerate', ['model'], None]])

    def test_offline_mode_from_init_dgen_reaches_configs_and_directives(self):
        with tempfile.TemporaryDirectory() as temp:
            config = pathlib.Path(temp, 'config.dgen')
            config.write_text('model --prompts a\n\n\\image_process a.png\n', encoding='utf-8')
            report, output = self._run(
                pathlib.Path(temp, 'home'), '\\env DGENERATE_OFFLINE_MODE=1\n', '--file', str(config))
            self.assertEqual(report['invoked'], [
                ['dgenerate', ['model', '--prompts', 'a', '--offline-mode'], None],
                ['image_process', ['a.png'], {'offline_mode': True}],
            ], output)

    def test_invalid_expiry_in_init_dgen_stops_dgenerate(self):
        with tempfile.TemporaryDirectory() as temp:
            report, output = self._run(
                pathlib.Path(temp, 'home'),
                '\\env DGENERATE_WEB_CACHE_EXPIRY_DELTA=nonsense;days=1,\n', '--version')
            self.assertEqual(report['code'], 1, output)
            self.assertIsNone(report['web'])
            self.assertIn('DGENERATE_WEB_CACHE_EXPIRY_DELTA', output)


if __name__ == '__main__':
    unittest.main()
