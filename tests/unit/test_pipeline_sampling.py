"""Unit tests for pipeline sampling defaults."""

import unittest

import dgenerate.pipelinewrapper.arguments as _arguments
import dgenerate.pipelinewrapper.sampling as _sampling
from diffusers import WanPipeline


class PipelineSamplingDefaultsTests(unittest.TestCase):

    def test_wan_pipeline_omitted_steps_and_guidance(self):
        args = _arguments.GenerationArguments()
        args.inference_steps = None
        args.guidance_scale = None
        steps = _sampling.resolved_inference_steps(WanPipeline, args)
        guidance = _sampling.resolved_guidance_scale(WanPipeline, args)
        self.assertEqual(steps, 50)
        self.assertEqual(guidance, 5.0)
        self.assertEqual(args.inference_steps, 50)
        self.assertEqual(args.guidance_scale, 5.0)

    def test_qwen_image_omitted_guidance_uses_true_cfg_scale(self):
        from diffusers import QwenImageControlNetInpaintPipeline, QwenImagePipeline
        import dgenerate.pipelinewrapper.wrapper as _wrapper
        import dgenerate.pipelinewrapper.enums as _enums

        for pipeline in (QwenImagePipeline, QwenImageControlNetInpaintPipeline):
            args = _arguments.GenerationArguments()
            args.guidance_scale = None
            _wrapper._resolve_omitted_sampling(
                args, _enums.ModelType.QWEN_IMAGE, pipeline)
            self.assertEqual(args.guidance_scale, 4.0)

        qwen21 = _arguments.GenerationArguments()
        qwen21.guidance_scale = None
        _wrapper._resolve_omitted_sampling(
            qwen21, _enums.ModelType.QWEN_IMAGE_21, None)
        self.assertEqual(qwen21.guidance_scale, 1.0)

    def test_explicit_values_are_unchanged(self):
        args = _arguments.GenerationArguments()
        args.inference_steps = 30
        args.guidance_scale = 4.0
        steps = _sampling.resolved_inference_steps(WanPipeline, args)
        guidance = _sampling.resolved_guidance_scale(WanPipeline, args)
        self.assertEqual(steps, 30)
        self.assertEqual(guidance, 4.0)


if __name__ == '__main__':
    unittest.main()
