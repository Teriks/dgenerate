import unittest
from unittest.mock import patch

import PIL.Image
import torch

import dgenerate.imageprocessors.anyline as _anyline
import dgenerate.latentsprocessors.interposer as _interposer
import dgenerate.plugin as _plugin
from dgenerate.imageprocessors import ImageProcessorLoader
from dgenerate.latentsprocessors import LatentsProcessorArgumentError, LatentsProcessorLoader
from dgenerate.pipelinewrapper.enums import ModelType


class TestAnylineDetectAlign(unittest.TestCase):

    def test_detect_align(self):
        # The detector needs 8, so a requested alignment is combined with it.
        for arguments, expected in (
                ('anyline', 8),
                ('anyline;detect-align=4', 8),
                ('anyline;detect-align=64', 64),
                ('anyline;detect-align=12', 24)):
            with self.subTest(arguments=arguments):
                with patch.object(_anyline.AnylineProcessor, 'load_object_cached',
                                  lambda self, **kwargs: torch.nn.Identity()):
                    processor = ImageProcessorLoader().load(arguments, device='cpu')
                aligned = []

                class Stop(Exception):
                    pass

                def resize_image(image, size, aspect_correct, align):
                    aligned.append(align)
                    raise Stop()

                with patch.object(_anyline._image, 'resize_image', resize_image), self.assertRaises(Stop):
                    processor._process(PIL.Image.new('RGB', (32, 32)))
                self.assertEqual(aligned, [expected])


class TestLatentsProcessorModelOffload(unittest.TestCase):

    def test_model_offload(self):
        with patch.object(_interposer.InterposerProcessor, 'load_object_cached',
                          lambda self, **kwargs: torch.nn.Identity()):
            for arguments, expected in (('', False), (';model-offload=True', True)):
                with self.subTest(arguments=arguments):
                    processor = LatentsProcessorLoader().load(
                        f'interposer;source=v1;target=xl{arguments}', model_type=ModelType.SD)
                    self.assertEqual(processor.model_offload, expected)

    def test_hidden_model_offload_is_rejected(self):
        with self.assertRaises(LatentsProcessorArgumentError):
            LatentsProcessorLoader().load('scale;model-offload=True', model_type=ModelType.SD)


class TestOptionalPluginArgument(unittest.TestCase):

    def test_none(self):
        for hint in (int | None, float | None, bool | None):
            with self.subTest(hint=hint):
                self.assertIsNone(_plugin.PluginArg('value', type=hint, default=1).parse_by_type('None'))

    def test_none_is_text_for_a_string(self):
        self.assertEqual(
            _plugin.PluginArg('value', type=str | None, default=None).parse_by_type('None'), 'None')

    def test_none_is_rejected_when_not_optional(self):
        with self.assertRaises(ValueError):
            _plugin.PluginArg('value', type=int, default=1).parse_by_type('None')


class TestPluginArgRename(unittest.TestCase):

    def test_dash_rename_keeps_type_options_and_files(self):
        arg = _plugin.PluginArg(
            'model_offload',
            type=bool,
            default=False,
            options=['fast', 'slow'],
            files={'mode': 'in'},
        )
        dashed = arg.name_dashup()
        self.assertEqual(dashed.name, 'model-offload')
        self.assertIs(dashed.type, bool)
        self.assertEqual(dashed.default, False)
        self.assertEqual(dashed.options, ['fast', 'slow'])
        self.assertEqual(dashed.files, {'mode': 'in'})

        restored = dashed.name_dashdown()
        self.assertEqual(restored.name, 'model_offload')
        self.assertIs(restored.type, bool)
        self.assertEqual(restored.options, ['fast', 'slow'])
        self.assertEqual(restored.files, {'mode': 'in'})


if __name__ == '__main__':
    unittest.main()
