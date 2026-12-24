import types
import unittest

import numpy
import torch

import diffusers
from diffusers.image_processor import VaeImageProcessor
from diffusers.pipelines.hunyuan_image.pipeline_hunyuanimage_refiner import HunyuanImageRefinerPipeline

from dgenerate.pipelinewrapper.enums import ModelType
from dgenerate.pipelinewrapper.wrapper import PipelineWrapper

_SIZE = 64


def _wrapper(model_type, vae, scale=8, **pipeline_attributes):
    wrapper = PipelineWrapper.__new__(PipelineWrapper)
    wrapper._model_type = model_type
    wrapper._device = 'cpu'
    pipeline = types.SimpleNamespace(**pipeline_attributes)
    pipeline.vae = vae.eval()
    pipeline.vae_scale_factor = scale
    pipeline.image_processor = VaeImageProcessor(vae_scale_factor=scale)
    wrapper._pipeline = pipeline
    return wrapper


def _qwen_denorm(latents, vae):
    z_dim = vae.config.z_dim
    mean = torch.tensor(vae.config.latents_mean).view(1, z_dim, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std).view(1, z_dim, 1, 1, 1)
    return latents.unsqueeze(2) * std + mean


class TestDecodeLatentsNewModels(unittest.TestCase):
    """Latents given as the input image decode the way each pipeline decodes them."""

    def setUp(self):
        torch.manual_seed(0)

    def _assert_same(self, wrapper, latents, expected):
        decoded = wrapper.decode_latents([latents])
        self.assertEqual(len(decoded), 1)
        self.assertEqual(decoded[0].size, expected[0].size)
        self.assertTrue(numpy.array_equal(numpy.asarray(decoded[0]), numpy.asarray(expected[0])))

    def _postprocess(self, wrapper, image):
        return wrapper._pipeline.image_processor.postprocess(image)

    def test_qwen_image_21(self):
        vae = diffusers.AutoencoderKLQwenImage21(
            base_dim=4, decoder_base_dim=4, z_dim=4, dim_mult=[1, 2, 2, 2], num_res_blocks=1,
            temperal_downsample=[False, True, True], latents_mean=[0.1] * 4, latents_std=[1.5] * 4)
        wrapper = _wrapper(ModelType.QWEN_IMAGE_21, vae, scale=16)
        latents = torch.randn(4, _SIZE // 16, _SIZE // 16)
        with torch.no_grad():
            image = vae.decode(_qwen_denorm(latents[None], vae), return_dict=False)[0][:, :, 0]
        self._assert_same(wrapper, latents, self._postprocess(wrapper, image))

    def test_krea2(self):
        vae = diffusers.AutoencoderKLQwenImage(
            base_dim=4, z_dim=4, dim_mult=[1, 2, 2], num_res_blocks=1,
            temperal_downsample=[False, True], latents_mean=[0.1] * 4, latents_std=[1.5] * 4)
        wrapper = _wrapper(ModelType.KREA2, vae)
        latents = torch.randn(4, _SIZE // 8, _SIZE // 8)
        with torch.no_grad():
            image = vae.decode(_qwen_denorm(latents[None], vae), return_dict=False)[0][:, :, 0]
        self._assert_same(wrapper, latents, self._postprocess(wrapper, image))

    def test_hyimage_21(self):
        vae = diffusers.AutoencoderKLHunyuanImage(
            in_channels=3, out_channels=3, latent_channels=4, block_out_channels=(32, 32),
            layers_per_block=1, spatial_compression_ratio=32, sample_size=64, scaling_factor=0.5)
        wrapper = _wrapper(ModelType.HYIMAGE_21, vae, scale=32)
        latents = torch.randn(4, _SIZE // 32, _SIZE // 32)
        with torch.no_grad():
            image = vae.decode(latents[None] / vae.config.scaling_factor, return_dict=False)[0]
        self._assert_same(wrapper, latents, self._postprocess(wrapper, image))

    def test_hyimage_21_refiner(self):
        vae = diffusers.AutoencoderKLHunyuanImageRefiner(
            latent_channels=4, block_out_channels=(32, 32), layers_per_block=1,
            spatial_compression_ratio=16, scaling_factor=0.5,
            downsample_match_channel=False, upsample_match_channel=False)
        wrapper = _wrapper(
            ModelType.HYIMAGE_21_REFINER, vae, scale=16,
            _restore_image_tokens_order=HunyuanImageRefinerPipeline._restore_image_tokens_order)
        # Stored latents carry twice the VAE channels, folded into frames at decode.
        latents = torch.randn(8, _SIZE // 16, _SIZE // 16)
        with torch.no_grad():
            restored = HunyuanImageRefinerPipeline._restore_image_tokens_order(
                latents[None].unsqueeze(2) / vae.config.scaling_factor)
            image = vae.decode(restored, return_dict=False)[0][:, :, 0]
        self._assert_same(wrapper, latents, self._postprocess(wrapper, image))

    def test_kandinsky5_image_and_hydit(self):
        for model_type in (ModelType.KANDINSKY5_IMAGE, ModelType.HYDIT):
            with self.subTest(model_type=model_type):
                vae = diffusers.AutoencoderKL(
                    block_out_channels=(4, 8), norm_num_groups=2, latent_channels=4,
                    down_block_types=('DownEncoderBlock2D',) * 2,
                    up_block_types=('UpDecoderBlock2D',) * 2, scaling_factor=0.5)
                wrapper = _wrapper(model_type, vae)
                latents = torch.randn(4, _SIZE // 8, _SIZE // 8)
                with torch.no_grad():
                    image = vae.decode(latents[None] / vae.config.scaling_factor).sample
                self._assert_same(wrapper, latents, self._postprocess(wrapper, image))


if __name__ == '__main__':
    unittest.main()
