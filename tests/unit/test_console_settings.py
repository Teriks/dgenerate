import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from dgenerate.console.console import DgenerateConsole, _read_json_file


class TestConsoleJsonLoad(unittest.TestCase):
    def test_corrupt_json_becomes_the_default(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'console_settings.json'
            path.write_text('{not json', encoding='utf-8')
            self.assertEqual(_read_json_file(path, {}), {})

    def test_missing_file_becomes_the_default(self):
        path = Path(tempfile.gettempdir()) / 'dgenerate-missing-console-settings.json'
        if path.exists():
            path.unlink()
        self.assertEqual(_read_json_file(path, {}), {})


class TestConsoleEncoding(unittest.TestCase):
    def test_unknown_encoding_fails_cleanly(self):
        console = DgenerateConsole.__new__(DgenerateConsole)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.dgen'
            path.write_bytes(b'\xff\xfe\x00\x01not-utf8')
            with mock.patch('dgenerate.console.console.charset_normalizer.from_path') as from_path:
                from_path.return_value.best.return_value = None
                with self.assertRaises(ValueError):
                    console._load_to_utf8(str(path))


class TestConsoleSchemas(unittest.TestCase):
    def test_unipc_sigma_fields_are_floats(self):
        schema_path = Path(__file__).resolve().parents[2] / 'dgenerate' / 'console' / 'schemas' / 'karrasschedulers.json'
        schema = json.loads(schema_path.read_text(encoding='utf-8'))
        unipc = schema['UniPCMultistepScheduler']
        self.assertEqual(unipc['sigma-max']['types'], ['float'])
        self.assertEqual(unipc['shift-terminal']['types'], ['float'])

    def test_image_process_recipe_flags_have_help(self):
        root = Path(__file__).resolve().parents[2] / 'dgenerate' / 'console'
        arguments = json.loads((root / 'schemas' / 'arguments.json').read_text(encoding='utf-8'))
        flags = set()
        for recipe in (root / 'recipes').glob('generic-image-process*.recipe'):
            for line in recipe.read_text(encoding='utf-8').splitlines():
                if '"arg":"' in line:
                    start = line.index('"arg":"') + len('"arg":"')
                    flags.add(line[start:line.index('"', start)])
        missing = sorted(flag for flag in flags if flag not in arguments)
        self.assertEqual(missing, [])
