import io
import os
import tempfile
import unittest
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
