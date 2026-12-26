import json
import os
import unittest
from unittest.mock import patch

import dgenerate  # noqa: F401  applies patches
import dgenerate._patches.diffusers_single_file_config_patch as _patch
import dgenerate.pipelinewrapper.pipelines as _pipelines
import dgenerate.vendoredhubconfigs as _vendored
import huggingface_hub
import huggingface_hub.errors


class TestDiffusersSingleFileConfigPatch(unittest.TestCase):
    def test_patch_is_installed(self):
        self.assertIs(huggingface_hub.hf_hub_download, _patch._patched_hf_hub_download)

    def test_diffusers_and_transformers_download_bindings_are_rebound(self):
        import diffusers.configuration_utils as configuration_utils
        import diffusers.loaders.single_file as single_file
        import transformers.utils.hub as transformers_hub

        self.assertIs(
            configuration_utils.hf_hub_download, _patch._patched_hf_hub_download)
        self.assertIs(
            transformers_hub.hf_hub_download, _patch._patched_hf_hub_download)
        self.assertIs(
            single_file.snapshot_download, _patch._snapshot_download_for_single_file)
        self.assertIs(
            transformers_hub.snapshot_download, _patch._snapshot_download_for_single_file)
        self.assertIs(
            huggingface_hub.snapshot_download, _patch._snapshot_download_for_single_file)
        self.assertIs(transformers_hub.cached_file, _patch._patched_cached_file)
        self.assertIs(transformers_hub.cached_files, _patch._patched_cached_files)

    def test_config_like_files_include_tokenizer_payloads(self):
        for name in (
                'vocab.txt', 'tokenizer.model', 'spiece.model',
                'tokenizer.json', 'added_tokens.json'):
            self.assertTrue(_patch._is_config_like_file(name), name)

    def test_moved_sd2_repos_are_remapped(self):
        self.assertEqual(
            _patch._resolve_repo_id('stabilityai/stable-diffusion-2-1'),
            'sd2-community/stable-diffusion-2-1',
        )
        self.assertEqual(
            _patch._resolve_repo_id('stabilityai/stable-diffusion-2-inpainting'),
            'sd2-community/stable-diffusion-2-inpainting',
        )
        self.assertEqual(
            _patch._resolve_repo_id('stable-diffusion-v1-5/stable-diffusion-v1-5'),
            'stable-diffusion-v1-5/stable-diffusion-v1-5',
        )

    def test_vendored_sd2_model_index_is_served_online(self):
        path = huggingface_hub.hf_hub_download(
            'stabilityai/stable-diffusion-2-1',
            filename='model_index.json',
            local_files_only=False,
        )
        self.assertTrue(os.path.isfile(path))
        self.assertIn(
            os.path.join('hub_configs', 'models--stabilityai--stable-diffusion-2-1'),
            path.replace('/', os.sep),
        )

    def test_single_file_model_index_stays_vendored(self):
        path = huggingface_hub.hf_hub_download(
            'stabilityai/stable-diffusion-x4-upscaler',
            filename='model_index.json',
            local_files_only=True,
        )
        self.assertIn(
            os.path.join(
                'hub_configs',
                'models--stabilityai--stable-diffusion-x4-upscaler',
                'model_index.json',
            ),
            path.replace('/', os.sep),
        )


class TestVendoredSnapshotAndCacheLookup(unittest.TestCase):
    _REPO = 'stable-diffusion-v1-5/stable-diffusion-v1-5'
    _CONFIG_PATTERNS = ['**/*.json', '*.json', '*.txt', '**/*.txt', '**/*.model']

    def test_config_only_snapshot_serves_vendored_configs(self):
        with patch.object(
                _patch, '_original_snapshot_download',
                side_effect=AssertionError('config-only snapshots must stay vendored')):
            path = huggingface_hub.snapshot_download(
                self._REPO,
                local_files_only=True,
                allow_patterns=self._CONFIG_PATTERNS,
            )
        self.assertTrue(os.path.isfile(os.path.join(path, 'model_index.json')))
        self.assertEqual(os.listdir(os.path.join(path, 'unet')), ['config.json'])
        self.assertTrue(_vendored.has_vendored_configs(self._REPO))

    def test_full_snapshot_local_files_only_uses_the_hub(self):
        hub_error = huggingface_hub.errors.LocalEntryNotFoundError(
            'weights missing from cache')
        with patch.object(
                _patch, '_original_snapshot_download', side_effect=hub_error) as original:
            with self.assertRaises(huggingface_hub.errors.LocalEntryNotFoundError):
                huggingface_hub.snapshot_download(self._REPO, local_files_only=True)
        original.assert_called_once()
        self.assertEqual(original.call_args.args[0], self._REPO)
        self.assertTrue(original.call_args.kwargs.get('local_files_only'))

    def test_online_full_snapshot_falls_through_to_the_hub(self):
        with patch.object(
                _patch, '_original_snapshot_download',
                return_value='hub-weight-snapshot') as original:
            path = huggingface_hub.snapshot_download(self._REPO)
        self.assertEqual(path, 'hub-weight-snapshot')
        original.assert_called_once()

    def test_disable_telemetry_does_not_serve_a_vendored_weight_snapshot(self):
        import diffusers.utils.hub_utils as hub_utils

        with patch.object(hub_utils, 'HF_HUB_DISABLE_TELEMETRY', True), \
                patch.object(
                    _patch, '_original_snapshot_download',
                    return_value='hub-weight-snapshot') as original:
            path = huggingface_hub.snapshot_download(self._REPO)
        self.assertEqual(path, 'hub-weight-snapshot')
        original.assert_called_once()

    def test_cached_file_weight_miss_does_not_recurse(self):
        import transformers.utils.hub as transformers_hub

        hub_error = OSError('text encoder weights missing from cache')
        with patch.object(
                _patch, '_original_cached_files', side_effect=hub_error) as original:
            with self.assertRaises(OSError):
                transformers_hub.cached_file(
                    self._REPO,
                    'model.safetensors',
                    subfolder='text_encoder',
                    local_files_only=True,
                )
        original.assert_called()
        self.assertEqual(original.call_args.args[1], ['model.safetensors'])

    def test_cached_files_weight_miss_uses_original_lookup(self):
        import transformers.utils.hub as transformers_hub

        fake = os.path.join('hub-cache', 'text_encoder', 'model.safetensors')
        with patch.object(
                _patch, '_original_cached_files', return_value=[fake]) as original:
            paths = transformers_hub.cached_files(
                self._REPO,
                ['model.safetensors'],
                subfolder='text_encoder',
                local_files_only=True,
            )
        self.assertEqual(paths, [fake])
        original.assert_called()

    def test_cached_file_still_serves_vendored_unet_config(self):
        import transformers.utils.hub as transformers_hub

        with patch.object(
                _patch, '_original_cached_files',
                side_effect=AssertionError('vendored configs must not hit the Hub')):
            path = transformers_hub.cached_file(
                self._REPO,
                'config.json',
                subfolder='unet',
                local_files_only=True,
            )
        self.assertTrue(os.path.isfile(path))
        self.assertIn(
            os.path.join(
                'hub_configs',
                'models--stable-diffusion-v1-5--stable-diffusion-v1-5',
                'unet',
                'config.json',
            ),
            path.replace('/', os.sep),
        )


class TestRepoPipelineVariant(unittest.TestCase):
    def _upscaler_index(self):
        path = os.path.join(
            os.path.dirname(dgenerate.pipelinewrapper.__file__),
            'hub_configs',
            'models--stabilityai--stable-diffusion-x4-upscaler',
            'model_index.json',
        )
        with open(path, encoding='utf-8') as handle:
            return json.load(handle)

    def test_variant_is_omitted_when_weight_modules_are_loaded(self):
        index = self._upscaler_index()
        variant = _pipelines._repo_pipeline_variant(
            'fp16',
            index,
            {'text_encoder': object(), 'unet': object(), 'vae': object()},
        )
        self.assertIsNone(variant)

    def test_variant_is_kept_when_a_weight_module_is_still_loaded_by_diffusers(self):
        index = self._upscaler_index()
        variant = _pipelines._repo_pipeline_variant(
            'fp16',
            index,
            {'text_encoder': object(), 'vae': object()},
        )
        self.assertEqual(variant, 'fp16')


if __name__ == '__main__':
    unittest.main()
