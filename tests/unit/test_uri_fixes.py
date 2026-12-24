import unittest

import dgenerate.console.resources as _console_resources
import dgenerate.pipelinewrapper.uris as _uris
import dgenerate.pipelinewrapper.uris.exceptions as _exceptions
import dgenerate.pipelinewrapper.uris.util as _uri_util


class TestUriFixes(unittest.TestCase):

    def test_text_encoder_load_error_is_model_uri_load_error(self):
        self.assertTrue(issubclass(
            _exceptions.TextEncoderUriLoadError, _exceptions.ModelUriLoadError))
        self.assertFalse(issubclass(
            _exceptions.TextEncoderUriLoadError, _exceptions.InvalidModelUriError))

    def test_bnb_and_sdnq_non_integer_and_bool_raise_uri_errors(self):
        with self.assertRaises(_exceptions.InvalidBNBQuantizerUriError):
            _uris.BNBQuantizerUri.parse('bnb;bits=four')
        with self.assertRaises(_exceptions.InvalidBNBQuantizerUriError):
            _uris.BNBQuantizerUri.parse('bnb;bits=4;bits4-use-double-quant=maybe')
        with self.assertRaises(_exceptions.InvalidSDNQQuantizerUriError):
            _uris.SDNQQuantizerUri.parse('sdnq;group-size=big')
        with self.assertRaises(_exceptions.InvalidSDNQQuantizerUriError):
            _uris.SDNQQuantizerUri.parse('sdnq;use-svd=maybe')

    def test_vae_schema_hides_extract(self):
        schema = _uri_util.get_uri_accepted_args_schema(_uris.VAEUri)
        self.assertNotIn('extract', schema)

    def test_unet_file_args_accepts_files_and_ckpt_not_cpkt(self):
        model_spec = _uris.UNetUri.FILE_ARGS['model']
        self.assertIn('in', model_spec['mode'])
        self.assertIn('dir', model_spec['mode'])
        self.assertIn('*.ckpt', model_spec['filetypes'][0][1])
        self.assertIn('ckpt', _console_resources.supported_torch_model_formats_open())
        self.assertNotIn('cpkt', _console_resources.supported_torch_model_formats_open())


if __name__ == '__main__':
    unittest.main()
