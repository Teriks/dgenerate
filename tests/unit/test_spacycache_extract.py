import json
import os
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import dgenerate.spacycache as spacycache


class TestSpacyCacheExtract(unittest.TestCase):
    def test_zip_slip_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            archive_path = os.path.join(directory, 'model.whl')
            with zipfile.ZipFile(archive_path, 'w') as archive:
                archive.writestr('../escape.txt', 'nope')
            with zipfile.ZipFile(archive_path, 'r') as archive:
                with self.assertRaises(spacycache.SpacyModelNotFoundError):
                    spacycache._safe_extract_zip(archive, directory)
            self.assertFalse(os.path.isfile(os.path.join(os.path.dirname(directory), 'escape.txt')))

    def test_partial_directory_is_not_installed(self):
        with tempfile.TemporaryDirectory() as directory:
            package = os.path.join(directory, 'en_core_web_sm')
            os.makedirs(package)
            self.assertFalse(spacycache._model_installed(package, 'en_core_web_sm.whl'))
            nested = os.path.join(package, 'en_core_web_sm-3.0.0')
            os.makedirs(nested)
            with open(os.path.join(nested, 'config.cfg'), 'w', encoding='utf-8') as handle:
                handle.write('[nlp]\n')
            self.assertTrue(spacycache._model_installed(package, 'en_core_web_sm.whl'))

    def test_missing_dependency_uses_package_not_found(self):
        self.assertFalse(spacycache._dependency_installed('dgenerate-missing-spacy-dep-xyz'))

    def test_cache_env_path_expands_user(self):
        previous = os.environ.get('DGENERATE_CACHE')
        os.environ['DGENERATE_CACHE'] = '~/dgenerate-spacy-expand'
        try:
            path = spacycache.get_spacy_cache_directory()
        finally:
            if previous is None:
                os.environ.pop('DGENERATE_CACHE', None)
            else:
                os.environ['DGENERATE_CACHE'] = previous
        expanded = os.path.expanduser('~/dgenerate-spacy-expand')
        self.assertEqual(
            os.path.normcase(path),
            os.path.normcase(os.path.join(expanded, 'spacy')))

    def test_corrupt_compatibility_json_is_rebuilt(self):
        payload = {'spacy': {'3.8': ['1.0.0']}}

        def fake_download(url, path, tqdm_pbar=None):
            with open(path, 'w', encoding='utf-8') as handle:
                json.dump(payload, handle)

        with tempfile.TemporaryDirectory() as directory:
            compatibility = os.path.join(directory, 'compatibility.json')
            with open(compatibility, 'w', encoding='utf-8') as handle:
                handle.write('{not json')
            with patch('dgenerate.spacycache.get_spacy_cache_directory', return_value=directory), \
                    patch('dgenerate.spacycache._filecache.download_url_to_file', fake_download), \
                    patch('spacy.about.__compatibility__', 'https://example.test/compatibility.json', create=True), \
                    patch('spacy.util.get_minor_version', return_value='3.8'):
                version = spacycache._get_compatibility(local_files_only=False)
            self.assertEqual(version, ['1.0.0'])
            with open(compatibility, encoding='utf-8') as handle:
                self.assertEqual(json.load(handle)['3.8'], ['1.0.0'])

    def test_wheel_download_discards_an_unvalidated_partial(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'model.whl')
            with open(path, 'wb') as handle:
                handle.write(b'partial')
            seen = {}

            def fake_download(url, output_path, tqdm_pbar=None):
                seen['existed'] = os.path.isfile(output_path)
                with open(output_path, 'wb') as handle:
                    handle.write(b'wheel')

            with patch('dgenerate.spacycache._filecache.download_url_to_file', fake_download):
                spacycache._download_whl_file(
                    'en_core_web_sm', 'https://example.test/model.whl', path)
            self.assertFalse(seen['existed'])
            with open(path, 'rb') as handle:
                self.assertEqual(handle.read(), b'wheel')
