import os
import re
import tempfile
import unittest

import diffusers
import safetensors.torch
import torch

import dgenerate.pipelinewrapper.enums as _enums
import dgenerate.pipelinewrapper.uris as _uris
import dgenerate.pipelinewrapper.uris.exceptions as _exceptions
import dgenerate.pipelinewrapper.uris.singlefileadapter as _singlefileadapter


def _to_tencent_full_keys(state_dict: dict, num_res_blocks: int) -> dict:
    out = {}
    for key, value in state_dict.items():
        short = key.removeprefix('adapter.')
        match = re.fullmatch(r'body\.(\d+)\.in_conv\.(.+)', short)
        if match:
            stage = int(match.group(1))
            out[f'body.{stage * num_res_blocks}.in_conv.{match.group(2)}'] = value
            continue
        match = re.fullmatch(r'body\.(\d+)\.resnets\.(\d+)\.(.+)', short)
        if match:
            stage, block = int(match.group(1)), int(match.group(2))
            out[f'body.{stage * num_res_blocks + block}.{match.group(3)}'] = value
            continue
        out[short] = value
    return out


def _to_tencent_light_keys(state_dict: dict) -> dict:
    return {
        re.sub(r'^(body\.\d+)\.resnets\.', r'\1.body.', key.removeprefix('adapter.')): value
        for key, value in state_dict.items()}


class TestSingleFileAdapters(unittest.TestCase):

    def test_t2i_adapter_single_file_diffusers_and_tencent_layouts(self):
        cases = [
            ('full', dict(in_channels=3, channels=[8, 16, 32, 32], num_res_blocks=2,
                          downscale_factor=8, adapter_type='full_adapter'), None),
            ('full_xl', dict(in_channels=1, channels=[8, 16, 32, 32], num_res_blocks=2,
                             downscale_factor=16, adapter_type='full_adapter_xl'), None),
            ('light', dict(in_channels=3, channels=[8, 16, 32], num_res_blocks=2,
                           downscale_factor=8, adapter_type='light_adapter'), None),
            ('tencent_full', dict(in_channels=3, channels=[8, 16, 32, 32], num_res_blocks=2,
                                  downscale_factor=8, adapter_type='full_adapter'),
             lambda sd: _to_tencent_full_keys(sd, 2)),
            ('tencent_light', dict(in_channels=3, channels=[8, 16, 32], num_res_blocks=2,
                                   downscale_factor=8, adapter_type='light_adapter'),
             _to_tencent_light_keys),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for name, cfg, transform in cases:
                model = diffusers.T2IAdapter(**cfg)
                sd = model.state_dict()
                if transform is not None:
                    sd = transform(sd)
                path = os.path.join(tmp, f'{name}.safetensors')
                safetensors.torch.save_file(sd, path)
                loaded = _uris.T2IAdapterUri.parse(path).load(
                    dtype_fallback=_enums.DataType.FLOAT32, no_cache=True)
                self.assertEqual(loaded.config.adapter_type, cfg['adapter_type'])
                self.assertEqual(loaded.config.channels, cfg['channels'])
                self.assertEqual(loaded.config.in_channels, cfg['in_channels'])
                self.assertEqual(loaded.config.downscale_factor, cfg['downscale_factor'])
                for k, v in model.state_dict().items():
                    self.assertTrue(torch.equal(loaded.state_dict()[k], v))

    def test_flux_controlnet_single_file(self):
        model = diffusers.FluxControlNetModel(
            in_channels=4, num_layers=1, num_single_layers=1,
            num_attention_heads=1, attention_head_dim=128,
            joint_attention_dim=8, pooled_projection_dim=6,
            guidance_embeds=True, num_mode=3, conditioning_embedding_channels=4)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'flux_cn.safetensors')
            safetensors.torch.save_file(model.state_dict(), path)
            uri = _uris.ControlNetUri.parse(path, model_type=_enums.ModelType.FLUX)
            loaded = uri.load(dtype_fallback=_enums.DataType.FLOAT32, no_cache=True)
            self.assertIsInstance(loaded, diffusers.FluxControlNetModel)
            self.assertTrue(loaded.config.guidance_embeds)
            self.assertEqual(loaded.config.num_mode, 3)
            self.assertEqual(loaded.config.conditioning_embedding_channels, 4)
            for k, v in model.state_dict().items():
                self.assertTrue(torch.equal(loaded.state_dict()[k], v))

    def test_hunyuan_dit_controlnet_single_file(self):
        model = diffusers.HunyuanDiT2DControlNetModel(
            num_attention_heads=2, attention_head_dim=16, in_channels=4,
            patch_size=2, hidden_size=32, transformer_num_layers=6,
            cross_attention_dim=24, cross_attention_dim_t5=16,
            pooled_projection_dim=8, text_len=5, text_len_t5=7,
            mlp_ratio=4.3637)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'hydit_cn.safetensors')
            safetensors.torch.save_file(model.state_dict(), path)
            uri = _uris.ControlNetUri.parse(path, model_type=_enums.ModelType.HYDIT)
            loaded = uri.load(dtype_fallback=_enums.DataType.FLOAT32, no_cache=True)
            self.assertIsInstance(loaded, diffusers.HunyuanDiT2DControlNetModel)
            for k, v in model.state_dict().items():
                self.assertTrue(torch.equal(loaded.state_dict()[k], v))

    def test_unrecognized_single_file_raises_uri_load_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'unknown.safetensors')
            safetensors.torch.save_file({'unrelated.weight': torch.zeros(2, 2)}, path)
            with self.assertRaises(_exceptions.T2IAdapterUriLoadError):
                _uris.T2IAdapterUri.parse(path).load(no_cache=True)
            with self.assertRaises(_exceptions.ControlNetUriLoadError):
                _uris.ControlNetUri.parse(path, model_type=_enums.ModelType.FLUX).load(no_cache=True)


if __name__ == '__main__':
    unittest.main()
