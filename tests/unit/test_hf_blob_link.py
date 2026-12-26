import unittest
from unittest.mock import patch

import dgenerate.exceptions
import dgenerate.hfhub as hfhub


class TestHFBlobLink(unittest.TestCase):

    def test_blob_and_resolve_parse_the_same_file(self):
        blob = hfhub.HFBlobLink.parse(
            'https://huggingface.co/calcuis/hunyuanimage-gguf/blob/main/hunyuanimage2.1-q4_k_m.gguf')
        resolve = hfhub.HFBlobLink.parse(
            'https://huggingface.co/calcuis/hunyuanimage-gguf/resolve/main/hunyuanimage2.1-q4_k_m.gguf')
        self.assertEqual(blob.repo_id, 'calcuis/hunyuanimage-gguf')
        self.assertEqual(resolve.repo_id, blob.repo_id)
        self.assertEqual(resolve.revision, 'main')
        self.assertIsNone(resolve.subfolder)
        self.assertEqual(resolve.weight_name, 'hunyuanimage2.1-q4_k_m.gguf')

    def test_resolve_keeps_a_subfolder_and_drops_the_query(self):
        parsed = hfhub.HFBlobLink.parse(
            'https://huggingface.co/Comfy-Org/Hunyuan-Image-2.1/resolve/main/'
            'split_files/diffusion_models/hunyuanimage2.1_fp8_e4m3fn.safetensors?download=true')
        self.assertEqual(parsed.repo_id, 'Comfy-Org/Hunyuan-Image-2.1')
        self.assertEqual(parsed.subfolder, 'split_files/diffusion_models')
        self.assertEqual(parsed.weight_name, 'hunyuanimage2.1_fp8_e4m3fn.safetensors')

    def test_other_huggingface_urls_do_not_parse(self):
        self.assertIsNone(hfhub.HFBlobLink.parse(
            'https://huggingface.co/datasets/diffusers/test-arrays/resolve/main/boy.png'))
        self.assertIsNone(hfhub.HFBlobLink.parse(
            'https://huggingface.co/spaces/org/name/resolve/main/file.bin'))
        self.assertIsNone(hfhub.HFBlobLink.parse(
            'https://huggingface.co/org/repo'))
        self.assertIsNone(hfhub.HFBlobLink.parse(
            'https://hf.co/org/repo'))

    def test_hf_co_blob_and_resolve_links_parse(self):
        blob = hfhub.HFBlobLink.parse(
            'https://hf.co/calcuis/hunyuanimage-gguf/blob/main/hunyuanimage2.1-q4_k_m.gguf')
        resolve = hfhub.HFBlobLink.parse(
            'https://hf.co/calcuis/hunyuanimage-gguf/resolve/main/hunyuanimage2.1-q4_k_m.gguf')
        self.assertEqual(blob.repo_id, 'calcuis/hunyuanimage-gguf')
        self.assertEqual(resolve.repo_id, blob.repo_id)
        self.assertEqual(resolve.revision, 'main')
        self.assertEqual(resolve.weight_name, 'hunyuanimage2.1-q4_k_m.gguf')

    def test_percent_encoding_and_pr_revisions_are_decoded(self):
        parsed = hfhub.HFBlobLink.parse(
            'https://huggingface.co/org/repo/resolve/refs/pr/1/my%20model.safetensors?download=true')
        self.assertEqual(parsed.revision, 'refs/pr/1')
        self.assertIsNone(parsed.subfolder)
        self.assertEqual(parsed.weight_name, 'my model.safetensors')

        encoded = hfhub.HFBlobLink.parse(
            'https://huggingface.co/org/repo/resolve/refs%2Fpr%2F1/weights.gguf')
        self.assertEqual(encoded.revision, 'refs/pr/1')
        self.assertEqual(encoded.weight_name, 'weights.gguf')

    def test_debug_log_omits_token_query_strings(self):
        url = ('https://huggingface.co/org/repo/resolve/main/model.safetensors'
               '?token=hf_secret_token_value')
        with patch('dgenerate.hfhub._messages.debug_log') as debug:
            parsed = hfhub.HFBlobLink.parse(url)
        self.assertEqual(parsed.weight_name, 'model.safetensors')
        logged = ' '.join(str(call) for call in debug.call_args_list)
        self.assertNotIn('hf_secret_token_value', logged)
        self.assertNotIn('token=', logged)

    def test_resolve_downloads_into_the_huggingface_cache(self):
        url = ('https://huggingface.co/alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union/'
               'resolve/main/Z-Image-Turbo-Fun-Controlnet-Union.safetensors')
        with patch('dgenerate.hfhub.huggingface_hub.hf_hub_download', return_value='cached.safetensors') as hub, \
                patch('dgenerate.hfhub._webcache.create_web_cache_file') as web:
            path = hfhub.webcache_or_hf_blob_download(url, auth_token='token')
        self.assertEqual(path, 'cached.safetensors')
        web.assert_not_called()
        hub.assert_called_once_with(
            repo_id='alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union',
            revision='main',
            subfolder=None,
            filename='Z-Image-Turbo-Fun-Controlnet-Union.safetensors',
            local_files_only=False,
            force_download=False,
            token='token')


class TestNamedWeight(unittest.TestCase):

    def test_a_folder_file_becomes_the_model_path(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            folder = os.path.join(directory, 'Diffusion Model', 'Full')
            os.makedirs(folder)
            weight = os.path.join(folder, 'model.gguf')
            with open(weight, 'wb') as handle:
                handle.write(b'gguf')
            path, component_subfolder = hfhub.materialize_named_weight(
                directory, weight_name='model.gguf', subfolder='Diffusion Model/Full')
        self.assertEqual(os.path.normpath(path), os.path.normpath(weight))
        self.assertIsNone(component_subfolder)

    def test_without_a_weight_name_the_path_is_unchanged(self):
        path, subfolder = hfhub.materialize_named_weight('org/repo', subfolder='transformer')
        self.assertEqual(path, 'org/repo')
        self.assertEqual(subfolder, 'transformer')

    def test_a_file_path_cannot_also_name_a_weight(self):
        with self.assertRaises(dgenerate.exceptions.ModelNotFoundError):
            hfhub.materialize_named_weight('model.gguf', weight_name='other.gguf')

    def test_weight_name_cannot_escape_the_model_folder(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            model = os.path.join(directory, 'model')
            os.makedirs(model)
            outside = os.path.join(directory, 'secret.gguf')
            with open(outside, 'wb') as handle:
                handle.write(b'gguf')
            with open(os.path.join(model, 'inside.gguf'), 'wb') as handle:
                handle.write(b'gguf')

            with self.assertRaises(dgenerate.exceptions.ModelNotFoundError):
                hfhub.materialize_named_weight(model, weight_name='../secret.gguf')
            with self.assertRaises(dgenerate.exceptions.ModelNotFoundError):
                hfhub.materialize_named_weight(model, weight_name=outside)
            with self.assertRaises(dgenerate.exceptions.ModelNotFoundError):
                hfhub.materialize_named_weight(
                    model, weight_name='inside.gguf', subfolder='../')

            path, subfolder = hfhub.materialize_named_weight(
                model, weight_name='inside.gguf')
            self.assertEqual(os.path.normpath(path), os.path.normpath(
                os.path.join(model, 'inside.gguf')))
            self.assertIsNone(subfolder)


class TestSingleFileModelLoad(unittest.TestCase):

    def test_existing_file_is_checked_with_its_extension(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'weights.safetensors')
            with open(path, 'wb') as handle:
                handle.write(b'safetensors')
            self.assertTrue(hfhub.is_single_file_model_load(path))
            self.assertFalse(hfhub.is_single_file_model_load(
                os.path.join(directory, 'missing-no-ext')))

    def test_http_weight_urls_are_single_file_loads(self):
        self.assertTrue(hfhub.is_single_file_model_load(
            'https://example.com/models/weights.safetensors'))
        self.assertTrue(hfhub.is_single_file_model_load(
            'https://example.com/models/weights.gguf?download=true'))
        self.assertTrue(hfhub.is_single_file_model_load(
            'https://huggingface.co/org/repo/resolve/main/unet/model.safetensors'))
        self.assertTrue(hfhub.is_single_file_model_load(
            'https://hf.co/org/repo/blob/main/model.ckpt'))

    def test_http_repo_urls_are_not_single_file_loads(self):
        self.assertFalse(hfhub.is_single_file_model_load(
            'https://huggingface.co/org/repo'))
        self.assertFalse(hfhub.is_single_file_model_load(
            'https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5'))
        self.assertFalse(hfhub.is_single_file_model_load(
            'https://hf.co/org/repo'))
        self.assertFalse(hfhub.is_single_file_model_load(
            'https://huggingface.co/org/repo/resolve/main/config.json'))


if __name__ == '__main__':
    unittest.main()
