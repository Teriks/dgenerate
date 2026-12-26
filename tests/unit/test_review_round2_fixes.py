import io
import os
import tempfile
import unittest
from unittest import mock
from urllib.parse import urlparse

import dgenerate.arguments as _arguments
import dgenerate.exceptions as _exceptions
import dgenerate.invoker as _invoker
import dgenerate.plugin as _plugin
import dgenerate.resources as _resources
import dgenerate.renderloop as _renderloop
import dgenerate.renderloopconfig as _rlc
import dgenerate.pipelinewrapper as _pipelinewrapper
from dgenerate.subcommands.auto1111_metadata import Auto1111MetadataSubCommand
from dgenerate.subcommands.civitai_links import CivitAILinksSubCommand
from dgenerate.subcommands.to_diffusers import ToDiffusersSubCommand


class CliRound2Tests(unittest.TestCase):
    def tearDown(self):
        _plugin.PLUGIN_PATHS.discard('no-such-plugin-xyz.py')

    def test_missing_plugin_help_does_not_succeed_or_poison(self):
        rc = _invoker.invoke_dgenerate(
            ['--plugin-modules', 'no-such-plugin-xyz.py', '--help'],
            throw=False, log_error=False)
        self.assertEqual(rc, 1)
        self.assertNotIn('no-such-plugin-xyz.py', _plugin.PLUGIN_PATHS)
        rc = _invoker.invoke_dgenerate(['--help'], throw=False, log_error=False)
        self.assertEqual(rc, 0)

    def test_nargs_does_not_swallow_trailing_model(self):
        parsed = _arguments.parse_args(
            ['--prompts', 'a cat', 'stabilityai/sd-turbo'],
            log_error=False)
        self.assertEqual(parsed.model_path, 'stabilityai/sd-turbo')
        self.assertEqual(str(parsed.prompts[0]), 'a cat')

        parsed, _unknown = _arguments.parse_known_args(
            ['--prompts', 'a cat', 'stabilityai/sd-turbo'],
            no_model=False, no_help=True, log_error=False)
        self.assertEqual(parsed.model_path, 'stabilityai/sd-turbo')

    def test_auth_token_help_prints_without_a_value(self):
        rc = _invoker.invoke_dgenerate(
            ['--auth-token', '--help'], throw=False, log_error=False)
        self.assertEqual(rc, 0)

    def test_commits_equal_requires_a_real_prefix(self):
        full = 'abcdef0123456789abcdef0123456789abcdef01'
        self.assertTrue(_resources.commits_equal(full, full[:7]))
        self.assertFalse(_resources.commits_equal(full, full[:3]))
        self.assertFalse(_resources.commits_equal(full, ''))

    def test_installer_allowlist_rejects_other_githubusercontent_hosts(self):
        self.assertTrue(_resources._allowed_release_installer_url(
            'https://github.com/Teriks/dgenerate/releases/download/v1/setup.exe'))
        self.assertTrue(_resources._allowed_release_installer_url(
            'https://objects.githubusercontent.com/github-production-release-asset/x'))
        self.assertFalse(_resources._allowed_release_installer_url(
            'https://raw.githubusercontent.com/Teriks/dgenerate/master/setup.exe'))
        self.assertFalse(_resources._allowed_release_installer_url(
            'https://evil.githubusercontent.com/setup.exe'))

    def test_cuda_oom_detection_requires_out_of_memory(self):
        _exceptions.raise_if_not_cuda_oom(RuntimeError('CUDA out of memory'))
        with self.assertRaises(RuntimeError):
            _exceptions.raise_if_not_cuda_oom(
                RuntimeError('CUDA error: invalid memory access'))


class RenderLoopRound2Tests(unittest.TestCase):
    @staticmethod
    def _cfg(model_type='sd', **kwargs):
        config = _rlc.RenderLoopConfig()
        config.model_path = 'model'
        config.model_type = _pipelinewrapper.get_model_type_enum(model_type)
        for key, value in kwargs.items():
            setattr(config, key, value)
        return config

    def test_empty_prompts_are_rejected(self):
        with self.assertRaisesRegex(_rlc.RenderLoopConfigError, 'prompt'):
            self._cfg('sd', prompts=[]).check()

    def test_non_positive_video_lengths_and_fps_are_rejected(self):
        with self.assertRaises(_rlc.RenderLoopConfigError):
            self._cfg('ltx2', video_lengths=[0]).check()
        with self.assertRaises(_rlc.RenderLoopConfigError):
            self._cfg('ltx2', video_fps=[-1]).check()

    def test_minimax_rejects_fps_and_length_outside_limits(self):
        with self.assertRaises(_rlc.RenderLoopConfigError):
            self._cfg('minimax-h3-video', video_fps=[16]).check()
        with self.assertRaises(_rlc.RenderLoopConfigError):
            self._cfg('minimax-h3-video', video_lengths=[3]).check()
        with self.assertRaises(_rlc.RenderLoopConfigError):
            self._cfg('minimax-h3-video', video_lengths=[16]).check()

    def test_wan_video_to_video_rejects_video_lengths(self):
        with self.assertRaisesRegex(_rlc.RenderLoopConfigError, 'video-to-video'):
            self._cfg(
                'wan',
                image_seeds=['examples/media/kitten.gif'],
                video_lengths=[2]).check()

    def test_copy_does_not_alias_parsed_image_seeds(self):
        config = self._cfg('sd', image_seeds=['examples/media/earth.jpg'])
        config.check()
        copied = config.copy()
        self.assertIsNot(copied.parsed_image_seeds, config.parsed_image_seeds)
        self.assertIsNot(copied.parsed_image_seeds[0], config.parsed_image_seeds[0])

    def test_decoded_latents_loader_shares_library_plugins(self):
        loop = _renderloop.RenderLoop()
        self.assertIs(
            loop.decoded_latents_image_processor_loader,
            loop.image_processor_loader)


class SubcommandRound2Tests(unittest.TestCase):
    def test_civitai_prefers_models_id(self):
        self.assertEqual(
            CivitAILinksSubCommand._model_id_from_url(
                urlparse('https://civitai.com/user/99/models/4384/dreamshaper')),
            '4384')
        self.assertIsNone(
            CivitAILinksSubCommand._model_id_from_url(
                urlparse('https://civitai.com/user/99')))

    def test_to_diffusers_missing_local_checkpoint_is_a_missing_file(self):
        cmd = ToDiffusersSubCommand(
            loaded_by_name='to-diffusers',
            plugin_module_paths=[],
            args=['no-such-checkpoint-xyz.safetensors', '--output', 'out_dir'])
        with self.assertRaises(Exception) as raised:
            cmd()
        self.assertIn('does not exist', str(raised.exception).lower())

    def test_auto1111_rejects_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            command = Auto1111MetadataSubCommand(
                loaded_by_name='auto1111-metadata',
                plugin_module_paths=[],
                args=[directory])
            self.assertEqual(command(), 1)


class ConsoleRound2Tests(unittest.TestCase):
    def test_console_help_is_not_a_file_path(self):
        import subprocess
        import sys
        completed = subprocess.run(
            [sys.executable, '-c',
             'from dgenerate.console.console import main; main(["--help"])'],
            capture_output=True, text=True, encoding='utf-8', errors='replace')
        self.assertEqual(completed.returncode, 0)
        self.assertIn('usage: dgenerate --console', completed.stdout)
        self.assertNotIn('File not found', completed.stderr)

    def test_save_settings_survives_non_utf8_file(self):
        from dgenerate.console.console import DgenerateConsole
        console = DgenerateConsole.__new__(DgenerateConsole)
        console._theme_menu_var = mock.Mock(get=mock.Mock(return_value='dgenerate'))
        console._auto_scroll_on_run_check_var = mock.Mock(get=mock.Mock(return_value=True))
        console._auto_scroll_on_output_check_var = mock.Mock(get=mock.Mock(return_value=False))
        console._word_wrap_input_check_var = mock.Mock(get=mock.Mock(return_value=True))
        console._word_wrap_output_check_var = mock.Mock(get=mock.Mock(return_value=True))
        console._sash_width = 4
        with tempfile.TemporaryDirectory() as directory:
            settings = os.path.join(directory, 'console_settings.json')
            with open(settings, 'wb') as handle:
                handle.write(b'\xff\xfe not utf-8')
            with mock.patch('pathlib.Path.home', return_value=type('P', (), {
                '__truediv__': lambda self, other: __import__('pathlib').Path(directory)
            })()):
                # save_settings writes under ~/.dgenerate; point home at a temp dir
                pass
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        dgenerate_dir = os.path.join(home.name, '.dgenerate')
        os.makedirs(dgenerate_dir)
        settings = os.path.join(dgenerate_dir, 'console_settings.json')
        with open(settings, 'wb') as handle:
            handle.write(b'\xff\xfe not utf-8')
        with mock.patch('pathlib.Path.home', return_value=__import__('pathlib').Path(home.name)):
            console.save_settings()
        with open(settings, encoding='utf-8') as handle:
            self.assertIn('dgenerate', handle.read())


if __name__ == '__main__':
    unittest.main()
