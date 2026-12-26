import tempfile
import types
import unittest
from unittest import mock

import dgenerate
import dgenerate.pipelinewrapper as _pipelinewrapper
import dgenerate.pipelinewrapper.weightsave as _weightsave
import dgenerate.subcommands.to_diffusers as _to_diffusers


class TestToDiffusersSubCommand(unittest.TestCase):

    def test_passes_original_config_and_save_variant(self):
        create_calls = []
        save_calls = []

        def fake_create_pipeline(**kwargs):
            create_calls.append(kwargs)
            return types.SimpleNamespace(pipeline=object())

        def fake_save(pipeline, output, variant=None, desc=None):
            save_calls.append({'output': output, 'variant': variant, 'desc': desc})

        with tempfile.TemporaryDirectory() as out_dir:
            model_path = f'{out_dir}/model.safetensors'
            open(model_path, 'wb').close()
            cmd = _to_diffusers.ToDiffusersSubCommand(
                loaded_by_name='to-diffusers',
                plugin_module_paths=[],
                args=[
                    model_path,
                    '--model-type', 'sd',
                    '--dtypes', 'float16', 'float32',
                    '--original-config', 'v1-inference.yaml',
                    '--output', out_dir,
                ],
            )
            with mock.patch.object(_pipelinewrapper, 'create_pipeline', side_effect=fake_create_pipeline), \
                    mock.patch.object(_weightsave, 'save_pipeline_with_progress', side_effect=fake_save):
                self.assertEqual(cmd(), 0)

        self.assertEqual(len(create_calls), 2)
        self.assertEqual(create_calls[0]['original_config'], 'v1-inference.yaml')
        self.assertEqual(create_calls[0]['variant'], 'fp16')
        self.assertEqual(create_calls[0]['dtype'], dgenerate.DataType.FLOAT16)
        self.assertEqual(create_calls[1]['original_config'], 'v1-inference.yaml')
        self.assertIsNone(create_calls[1]['variant'])
        self.assertEqual(create_calls[1]['dtype'], dgenerate.DataType.FLOAT32)

        self.assertEqual([c['variant'] for c in save_calls], ['fp16', None])

    def test_empty_dtypes_uses_default_and_writes_output(self):
        create_calls = []
        save_calls = []

        def fake_create_pipeline(**kwargs):
            create_calls.append(kwargs)
            return types.SimpleNamespace(pipeline=object())

        def fake_save(pipeline, output, variant=None, desc=None):
            save_calls.append({'output': output, 'variant': variant, 'desc': desc})

        with tempfile.TemporaryDirectory() as out_dir:
            model_path = f'{out_dir}/model.safetensors'
            open(model_path, 'wb').close()
            cmd = _to_diffusers.ToDiffusersSubCommand(
                loaded_by_name='to-diffusers',
                plugin_module_paths=[],
                args=[
                    model_path,
                    '--dtypes',
                    '--output', out_dir,
                ],
            )
            with mock.patch.object(_pipelinewrapper, 'create_pipeline', side_effect=fake_create_pipeline), \
                    mock.patch.object(_weightsave, 'save_pipeline_with_progress', side_effect=fake_save):
                self.assertEqual(cmd(), 0)

        self.assertEqual(len(create_calls), 1)
        self.assertEqual(create_calls[0]['dtype'], dgenerate.DataType.AUTO)
        self.assertEqual(len(save_calls), 1)
        self.assertEqual(save_calls[0]['output'], out_dir)

    def test_invalid_model_type_is_a_usage_error(self):
        cmd = _to_diffusers.ToDiffusersSubCommand(
            loaded_by_name='to-diffusers',
            plugin_module_paths=[],
            args=[
                'model.safetensors',
                '--model-type', 'not-a-type',
                '--output', 'out_dir',
            ],
        )
        self.assertEqual(cmd(), 2)


if __name__ == '__main__':
    unittest.main()
