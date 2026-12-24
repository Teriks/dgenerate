import unittest

import dgenerate.pipelinewrapper.enums as _enums
import dgenerate.pipelinewrapper.uris.transformeruri as _transformeruri
import dgenerate.pipelinewrapper.uris.util as _uriutil
from dgenerate.pipelinewrapper.uris.exceptions import InvalidTransformerUriError


class TestTransformerUri(unittest.TestCase):

    def test_basic_parsing(self):
        # Test basic model path parsing
        uri = "path/to/model"
        result = _transformeruri.TransformerUri.parse(uri)
        self.assertEqual(result.model, "path/to/model")
        self.assertEqual(result.revision, None)
        self.assertEqual(result.variant, None)
        self.assertEqual(result.subfolder, None)
        self.assertEqual(result.dtype, None)
        self.assertEqual(result.quantizer, False)  # Default is False, not None

    def test_full_options_parsing(self):
        # Test parsing with all options
        uri = "path/to/model;revision=v1.0;variant=fp16;subfolder=models;dtype=float16;quantizer=bnb"
        
        result = _transformeruri.TransformerUri.parse(uri)
        self.assertEqual(result.model, "path/to/model")
        self.assertEqual(result.revision, "v1.0")
        self.assertEqual(result.variant, "fp16")
        self.assertEqual(result.subfolder, "models")
        self.assertEqual(result.dtype, _enums.DataType.FLOAT16)
        self.assertEqual(result.quantizer, "bnb")

    def test_model_argument_is_rejected(self):
        with self.assertRaises(InvalidTransformerUriError):
            _transformeruri.TransformerUri.parse('foo/bar;model=other/path')

    def test_dtype_validation(self):
        # Test dtype validation
        
        # Valid dtypes
        uri = "model;dtype=float16"
        result = _transformeruri.TransformerUri.parse(uri)
        self.assertEqual(result.dtype, _enums.DataType.FLOAT16)
        
        uri = "model;dtype=float32"
        result = _transformeruri.TransformerUri.parse(uri)
        self.assertEqual(result.dtype, _enums.DataType.FLOAT32)
        
        # Invalid dtype
        with self.assertRaises(InvalidTransformerUriError) as context:
            _transformeruri.TransformerUri.parse("model;dtype=invalid_dtype")
        
        # Check that the error message is descriptive
        self.assertIn("must be", str(context.exception))
        
    def test_variant_parsing(self):
        # Test variant parsing
        
        # With variant
        uri = "model;variant=fp16"
        result = _transformeruri.TransformerUri.parse(uri)
        self.assertEqual(result.variant, "fp16")
        
        # With null variant
        uri = "model;variant=null"
        result = _transformeruri.TransformerUri.parse(uri)
        self.assertEqual(result.variant, "null")

    def test_quantizer_parsing(self):
        # Test quantizer parsing
        
        # With quantizer
        uri = "model;quantizer=bnb"
        result = _transformeruri.TransformerUri.parse(uri)
        self.assertEqual(result.quantizer, "bnb")
        
        # Without quantizer (default is False)
        uri = "model"
        result = _transformeruri.TransformerUri.parse(uri)
        self.assertEqual(result.quantizer, False)

    def test_compile_argument(self):
        compiled = _transformeruri.TransformerUri.parse('model;compile=true')
        self.assertTrue(compiled.compile)
        eager = _transformeruri.TransformerUri.parse('model;compile=false')
        self.assertFalse(eager.compile)
        self.assertFalse(_transformeruri.TransformerUri.parse('model').compile)
        with self.assertRaises(InvalidTransformerUriError):
            _transformeruri.TransformerUri.parse('model;compile=yes')

    def test_weight_name_selects_a_file_in_a_repository(self):
        uri = (
            'realrebelai/Kandinsky-6.0-Pro-5s_GGUFs;subfolder=Diffusion Model/Full;'
            'weight-name=Kandinsky-6.0-Pro-5s-Q4_K_S.gguf')
        result = _transformeruri.TransformerUri.parse(uri)
        self.assertEqual(result.model, 'realrebelai/Kandinsky-6.0-Pro-5s_GGUFs')
        self.assertEqual(result.subfolder, 'Diffusion Model/Full')
        self.assertEqual(result.weight_name, 'Kandinsky-6.0-Pro-5s-Q4_K_S.gguf')
        with self.assertRaises(InvalidTransformerUriError):
            _transformeruri.TransformerUri.parse(uri + ';quantizer=bnb')

    def test_wan_second_transformer_gguf(self):
        result = _transformeruri.TransformerUri.parse(
            'https://huggingface.co/QuantStack/Wan2.2-T2V-A14B-GGUF/blob/main/LowNoise/Wan2.2-T2V-A14B-LowNoise-Q4_K_S.gguf')
        self.assertTrue(result.model.lower().endswith('.gguf'))
        self.assertFalse(result.quantizer)

    def test_cached_module_unloads_lora_when_no_pipeline_holds_it(self):
        class Module:
            def __init__(self):
                self.peft_config = {'0': object()}
                self.unfused = False

            def unfuse_lora(self):
                self.unfused = True

            def unload_lora(self):
                self.peft_config = {}

        module = Module()
        reloaded = []
        result = _uriutil.reuse_lora_free_module(module, lambda: reloaded.append(True))
        self.assertIs(result, module)
        self.assertTrue(module.unfused)
        self.assertEqual(module.peft_config, {})
        self.assertEqual(reloaded, [])

    def test_cached_module_reloads_when_unload_leaves_adapters(self):
        class Module:
            peft_config = {'0': object()}

            def unfuse_lora(self):
                return None

            def unload_lora(self):
                return None

        fresh = object()
        result = _uriutil.reuse_lora_free_module(Module(), lambda: fresh)
        self.assertIs(result, fresh)


if __name__ == '__main__':
    unittest.main() 