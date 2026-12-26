import unittest

import dgenerate.arguments as _arguments
import dgenerate.pipelinewrapper as _pipelinewrapper
import dgenerate.renderloopconfig as _rlc

IMAGE = 'examples/media/earth.jpg'
MASK = 'examples/media/dog-on-bench-mask.png'


class RenderLoopConfigCheckTests(unittest.TestCase):

    @staticmethod
    def _cfg(model_type='sd', **kwargs):
        config = _rlc.RenderLoopConfig()
        config.model_path = 'model'
        config.model_type = _pipelinewrapper.get_model_type_enum(model_type)
        for key, value in kwargs.items():
            setattr(config, key, value)
        return config

    def test_t2i_adapter_with_ip_adapter(self):
        self._cfg('sdxl', t2i_adapter_uris=['t2i'], ip_adapter_uris=['ip'],
                  image_seeds=[f'adapter: {IMAGE};control={IMAGE}']).check()

        with self.assertRaisesRegex(_rlc.RenderLoopConfigError, 'control='):
            self._cfg('sdxl', t2i_adapter_uris=['t2i'], ip_adapter_uris=['ip'],
                      image_seeds=[f'adapter: {IMAGE}']).check()

        with self.assertRaisesRegex(_rlc.RenderLoopConfigError, 'not supported'):
            self._cfg('sd', t2i_adapter_uris=['t2i'], ip_adapter_uris=['ip'],
                      image_seeds=[f'adapter: {IMAGE};control={IMAGE}']).check()

        with self.assertRaisesRegex(_rlc.RenderLoopConfigError, 'img2img or inpainting'):
            self._cfg('sdxl', t2i_adapter_uris=['t2i'], ip_adapter_uris=['ip'],
                      image_seeds=[f'{IMAGE};adapter={IMAGE};control={IMAGE}']).check()

    def test_transformer_rejection_is_config_error_and_mentions_minimax_image(self):
        with self.assertRaisesRegex(_rlc.RenderLoopConfigError, 'minimax-h3-image'):
            self._cfg('sd', transformer_uri='t').check()

    def test_cache_dit_rejects_every_unsupported_model_type(self):
        for model_type in ('sd', 'sdxl', 'kolors', 'hydit', 'qwen-image-21', 'motif-video'):
            with self.subTest(model_type=model_type):
                with self.assertRaises(_rlc.RenderLoopConfigError):
                    self._cfg(model_type, cache_dit=True).check()
        self._cfg('flux', cache_dit=True).check()

    def test_error_attribute_names(self):
        with self.assertRaisesRegex(_rlc.RenderLoopConfigError, '--scheduler'):
            self._cfg('sd', scheduler_uri=['help', 'DDIMScheduler']).check(
                _arguments.config_attribute_name_to_option)

        with self.assertRaisesRegex(_rlc.RenderLoopConfigError, '--adetailer-mask-shapes'):
            self._cfg('sd', adetailer_detector_uris=['det'],
                      adetailer_mask_shapes=['triangle']).check(
                _arguments.config_attribute_name_to_option)

        with self.assertRaisesRegex(_rlc.RenderLoopConfigError, '--latents-processors'):
            self._cfg('sd', image_seeds=[IMAGE], latents_processors=['p']).check(
                _arguments.config_attribute_name_to_option)

        with self.assertRaises(_rlc.RenderLoopConfigError):
            self._cfg('sd', image_seeds=[f'adapter: {IMAGE}'], ip_adapter_uris=['ip'],
                      img2img_latents_processors=['p']).check()

    def test_video_config_checks(self):
        self._cfg('hyvideo-15', quantizer_uri='bnb', quantizer_map=['text_encoder_2']).check()

        with self.assertRaises(_rlc.RenderLoopConfigError):
            self._cfg('wan-animate', wan_second_transformer_uri='t',
                      image_seeds=[f'{IMAGE};wan-pose={IMAGE};wan-face={IMAGE}']).check()

        with self.assertRaises(_rlc.RenderLoopConfigError):
            self._cfg('kandinsky6-video', lora_uris=['lora']).check()

        for model_type in ('hyvideo-15', 'motif-video', 'kandinsky5-video', 'kandinsky6-video'):
            for uri in (f'last-frame={IMAGE}', f'control={IMAGE}', f'reference={IMAGE}'):
                with self.subTest(model_type=model_type, uri=uri):
                    with self.assertRaises(_rlc.RenderLoopConfigError):
                        self._cfg(model_type, image_seeds=[uri]).check()

        with self.assertRaisesRegex(_rlc.RenderLoopConfigError, 'still condition image'):
            self._cfg('hyvideo-15', image_seeds=['examples/media/kitten.gif']).check()

    def test_sd_img2img_raw_latents_rejected(self):
        with self.assertRaisesRegex(_rlc.RenderLoopConfigError, 'StableDiffusionImg2ImgPipeline'):
            self._cfg('sd', image_seeds=[f'{IMAGE};latents=https://example.com/a.pt']).check()

        self._cfg('sd', image_seeds=[f'{IMAGE};mask={MASK};latents=https://example.com/a.pt']).check()
        self._cfg('sd', image_seeds=['latents: https://example.com/a.pt']).check()

    def test_copy_does_not_alias_prompts(self):
        from dgenerate.prompt import Prompt

        config = self._cfg('sd')
        config.prompts = [Prompt.parse('hello')]
        copied = config.copy()
        self.assertIsNot(copied.prompts[0], config.prompts[0])
        copied.prompts[0].positive = 'changed'
        self.assertEqual(config.prompts[0].positive, 'hello')

    def test_empty_seeds_are_rejected(self):
        with self.assertRaisesRegex(_rlc.RenderLoopConfigError, 'seeds'):
            self._cfg('sd', seeds=[], seeds_to_images=True,
                      image_seeds=[IMAGE]).check()


if __name__ == '__main__':
    unittest.main()
