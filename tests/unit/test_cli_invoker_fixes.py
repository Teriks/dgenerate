import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import urlparse

import dgenerate.arguments as _arguments
import dgenerate.globalconfig as _globalconfig
import dgenerate.invoker as _invoker
import dgenerate.messages as _messages
from dgenerate.subcommands.auto1111_metadata import Auto1111MetadataSubCommand
from dgenerate.subcommands.civitai_links import CivitAILinksSubCommand
from dgenerate.subcommands.prompt_upscale import PromptUpscaleSubCommand
from dgenerate.subcommands.subcommandloader import SubCommandLoader


class ArgumentTypeFixesTests(unittest.TestCase):
    def test_malformed_crop_coords_are_usage_errors(self):
        with self.assertRaises(_arguments.DgenerateUsageError):
            _arguments.parse_args(
                ['model', '--sdxl-crops-coords-top-left', '0'],
                log_error=False)

    def test_empty_sigmas_expression_is_a_type_error(self):
        with self.assertRaises(_arguments.DgenerateUsageError):
            _arguments.parse_args(
                ['model', '--sigmas', 'expr:'],
                log_error=False)

    def test_sada_acc_ranges_require_a_pair(self):
        with self.assertRaises(_arguments.DgenerateUsageError):
            _arguments.parse_args(
                ['model', '--sada-acc-ranges', '10,47,50'],
                log_error=False)
        parsed = _arguments.parse_args(
            ['model', '--sada-acc-ranges', '10,47'],
            log_error=False)
        self.assertEqual(parsed.sada_acc_ranges, [[10, 47]])


class InvokerFixesTests(unittest.TestCase):
    def test_auth_token_missing_value_honors_throw_false(self):
        rc = _invoker.invoke_dgenerate(['--auth-token'], throw=False, log_error=False)
        self.assertEqual(rc, 1)

    def test_global_config_json_and_yml_load(self):
        with tempfile.TemporaryDirectory() as directory:
            json_path = Path(directory) / 'config.json'
            yml_path = Path(directory) / 'config.yml'
            json_path.write_text(json.dumps({}), encoding='utf-8')
            yml_path.write_text('{}\n', encoding='utf-8')

            loaded = []

            def fake_load(stream, mode='json'):
                loaded.append(mode)
                stream.read()

            with mock.patch.object(_globalconfig, 'load_config', side_effect=fake_load), \
                    mock.patch('dgenerate.renderloop.RenderLoop.events', return_value=iter(())):
                json_rc = _invoker.invoke_dgenerate(
                    ['model', '--global-config', str(json_path)],
                    throw=False, log_error=False)
                yml_rc = _invoker.invoke_dgenerate(
                    ['model', '--global-config', str(yml_path)],
                    throw=False, log_error=False)

            self.assertEqual(json_rc, 0)
            self.assertEqual(yml_rc, 0)
            self.assertEqual(loaded, ['json', 'yaml'])

    def test_subcommand_auth_token_is_accepted(self):
        rc = _invoker.invoke_dgenerate(
            ['--auth-token', 'tok', '--sub-command', 'prompt-upscale', '--help'],
            throw=False, log_error=False)
        self.assertEqual(rc, 0)

    def test_unknown_subcommand_is_a_usage_error(self):
        errors = []
        with mock.patch.object(_messages, 'error', side_effect=errors.append):
            rc = _invoker.invoke_dgenerate(
                ['--sub-command', 'not-a-real-subcommand'],
                throw=False, log_error=True)
        self.assertEqual(rc, 1)
        self.assertTrue(errors)
        self.assertNotIn('unexpected error trace', ' '.join(str(item) for item in errors).lower())


class MainFixesTests(unittest.TestCase):
    def _run_main(self, args):
        import subprocess
        import sys
        completed = subprocess.run(
            [sys.executable, '-c',
             'import dgenerate, sys; dgenerate.main(sys.argv[1:])',
             *args],
            capture_output=True, text=True, encoding='utf-8', errors='replace')
        self.assertNotIn('Traceback (most recent call last):', completed.stderr)
        return completed

    def test_unmatched_glob_is_an_error(self):
        completed = self._run_main(['--file', 'no-such-glob-xyz-*.dgen', '--no-stdin'])
        self.assertEqual(completed.returncode, 1)
        self.assertIn('no files matched', (completed.stderr + completed.stdout).lower())

    def test_question_mark_glob_is_an_error_when_unmatched(self):
        completed = self._run_main(['--file', 'no-such-glob-xyz-?.dgen', '--no-stdin'])
        self.assertEqual(completed.returncode, 1)
        self.assertIn('no files matched', (completed.stderr + completed.stdout).lower())

    def test_missing_config_file_is_an_error(self):
        completed = self._run_main(['--file', 'no-such-config-xyz.dgen', '--no-stdin'])
        self.assertEqual(completed.returncode, 1)
        combined = (completed.stderr + completed.stdout).lower()
        self.assertTrue(
            'no such file' in combined
            or 'cannot find' in combined
            or 'does not exist' in combined
            or 'errno' in combined
            or 'no-such-config-xyz.dgen' in combined)

    def test_missing_plugin_modules_exit_cleanly(self):
        completed = self._run_main(['--plugin-modules', 'no-such-plugin-xyz.py', '--help'])
        self.assertEqual(completed.returncode, 1)
        self.assertIn('no-such-plugin-xyz.py', completed.stderr + completed.stdout)
        self.assertNotIn('usage: dgenerate', completed.stdout)

    def test_plugin_modules_without_value_exit_cleanly(self):
        completed = self._run_main(['--plugin-modules'])
        self.assertEqual(completed.returncode, 1)
        self.assertIn('plugin-modules', (completed.stderr + completed.stdout).lower())

    def test_meta_parser_does_not_abbreviate_file(self):
        completed = self._run_main(['--fil', 'x.dgen'])
        self.assertEqual(completed.returncode, 1)
        combined = (completed.stderr + completed.stdout).lower()
        self.assertTrue('unrecognized' in combined or '--fil' in combined or 'error' in combined)


class SubCommandFixesTests(unittest.TestCase):
    def test_subcommand_uri_hides_constructor_extras(self):
        loader = SubCommandLoader()
        prompt_args = [arg.name for arg in loader.get_class_by_name('prompt-upscale').get_accepted_args(
            'prompt-upscale', include_bases=True)]
        to_diffusers_args = [arg.name for arg in loader.get_class_by_name('to-diffusers').get_accepted_args(
            'to-diffusers', include_bases=True)]
        self.assertNotIn('program-name', prompt_args)
        self.assertNotIn('output-list', prompt_args)
        self.assertNotIn('program-name', to_diffusers_args)

        loaded = loader.load(
            'prompt-upscale',
            args=['--help'],
            program_name='\\prompt_upscale',
            output_list=[])
        self.assertEqual(loaded(), 0)

    def test_civitai_help_works_offline(self):
        command = CivitAILinksSubCommand(
            loaded_by_name='civitai-links',
            plugin_module_paths=[],
            args=['--help'],
            local_files_only=True)
        self.assertEqual(command(), 0)

    def test_civitai_parses_non_canonical_urls_and_skips_missing_downloads(self):
        self.assertEqual(
            CivitAILinksSubCommand._model_id_from_url(
                urlparse('https://civitai.com/models/4384')),
            '4384')
        self.assertEqual(
            CivitAILinksSubCommand._model_id_from_url(
                urlparse('https://civitai.com/models/4384/dreamshaper')),
            '4384')
        links = CivitAILinksSubCommand._extract_links(
            {'modelVersions': [{'name': 'v1', 'files': [{'type': 'Model'}]}]},
            None)
        self.assertEqual(links, [])

    def test_prompt_upscale_text_output_is_utf8_and_rejects_bad_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            missing_parent = os.path.join(directory, 'missing', 'out.txt')
            command = PromptUpscaleSubCommand(
                loaded_by_name='prompt-upscale',
                plugin_module_paths=[],
                args=['-p', 'hello', '-o', missing_parent])
            self.assertEqual(command(), 1)

            command = PromptUpscaleSubCommand(
                loaded_by_name='prompt-upscale',
                plugin_module_paths=[],
                args=['-p', 'hello', '-o', directory])
            self.assertEqual(command(), 1)

            output = os.path.join(directory, 'out.txt')
            command = PromptUpscaleSubCommand(
                loaded_by_name='prompt-upscale',
                plugin_module_paths=[],
                args=['-p', 'café', '-o', output])
            self.assertEqual(command(), 0)
            with open(output, encoding='utf-8') as handle:
                self.assertIn('café', handle.read())

    def test_auto1111_unicode_config_and_webp_overwrite(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            config = os.path.join(directory, 'bad.dgen')
            with open(config, 'wb') as handle:
                handle.write(b'\xff\xfe not utf-8')

            png_path = os.path.join(directory, 'image.png')
            Image.new('RGB', (8, 8), 'red').save(png_path)
            command = Auto1111MetadataSubCommand(
                loaded_by_name='auto1111-metadata',
                plugin_module_paths=[],
                args=[png_path, '--config', config])
            self.assertEqual(command(), 1)

            webp_path = os.path.join(directory, 'image.webp')
            Image.new('RGB', (8, 8), 'blue').save(webp_path)
            command = Auto1111MetadataSubCommand(
                loaded_by_name='auto1111-metadata',
                plugin_module_paths=[],
                args=[webp_path])
            # Missing generation metadata is a clean error, not a format rejection.
            self.assertEqual(command(), 1)
            with open(webp_path, 'rb') as handle:
                self.assertEqual(handle.read(4), b'RIFF')


if __name__ == '__main__':
    unittest.main()
