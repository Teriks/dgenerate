import copy
import json
import os
import pathlib
import tempfile
import types
import unittest
from unittest import mock

import diffusers
import numpy
import PIL.Image
import torch

import dgenerate.pipelinewrapper.preview as preview


class _Vae:
    def __init__(self):
        self.config = types.SimpleNamespace(latent_channels=4, scaling_factor=0.18215)


class _FakePipeline:
    """Runs a flow-match Euler loop whose clean sample decodes linearly to RGB."""

    def __init__(self, x0, rgb_weights):
        self.scheduler = diffusers.FlowMatchEulerDiscreteScheduler()
        self.vae = _Vae()
        self.vae_scale_factor = 8
        self.x0 = x0
        self.rgb_weights = rgb_weights

    def __call__(self, width, height, num_inference_steps):
        self.scheduler.set_timesteps(num_inference_steps)
        noise = torch.randn_like(self.x0)
        sample = noise.clone()
        for t in self.scheduler.timesteps:
            sample = self.scheduler.step(noise - self.x0, t, sample).prev_sample
        rgb = (self.x0[0].permute(1, 2, 0) @ self.rgb_weights + 0.5).clamp(0, 1)
        image = PIL.Image.fromarray((rgb.numpy() * 255).round().astype(numpy.uint8))
        return types.SimpleNamespace(images=[image.resize((width, height), PIL.Image.Resampling.NEAREST)])


class GenerationPreviewTest(unittest.TestCase):
    def setUp(self):
        self._cache = tempfile.TemporaryDirectory()
        self._env = mock.patch.dict(os.environ, {'DGENERATE_CACHE': self._cache.name})
        self._env.start()
        preview._projections = None

    def tearDown(self):
        preview._projections = None
        self._env.stop()
        self._cache.cleanup()

    def test_feature_map_reads_every_latent_layout(self):
        size = (1024, 768)
        layouts = {
            'unet': (torch.randn(1, 4, 96, 128), None),
            'packed tokens': (torch.randn(1, 48 * 64, 64), 8),
            'channels first video': (torch.randn(1, 16, 5, 96, 128), None),
            'channels last video': (torch.randn(1, 5, 96, 128, 16), None),
            'packed video tokens': (torch.randn(1, 7 * 24 * 32, 128), 32),
            # MiniMax-H3 steps the generated rows with the batch axis flattened away.
            'minimax video rows': (torch.randn(7 * 24 * 32, 96), 32),
        }
        expected = {
            'unet': (96, 128, 4),
            'packed tokens': (48, 64, 64),
            'channels first video': (96, 128, 16),
            'channels last video': (96, 128, 16),
            'packed video tokens': (24, 32, 128),
            'minimax video rows': (24, 32, 96),
        }
        for name, (latents, stride) in layouts.items():
            with self.subTest(name):
                features = preview._feature_map(latents, size, stride, 'middle')
                self.assertEqual(tuple(features.shape), expected[name])
                frames = preview._feature_frames(latents, size, stride)
                self.assertEqual(tuple(frames.shape[1:]), expected[name])
                if 'video' in name:
                    self.assertGreater(frames.shape[0], 1)

    def test_flow_match_x0_is_recovered(self):
        scheduler = diffusers.FlowMatchEulerDiscreteScheduler()
        scheduler.set_timesteps(10)
        x0 = torch.randn(1, 16, 8, 8)
        noise = torch.randn_like(x0)
        sigma = float(scheduler.sigmas[0])
        sample = (1 - sigma) * x0 + sigma * noise
        output = scheduler.step(noise - x0, scheduler.timesteps[0], sample)
        estimate = preview._estimate_x0(scheduler, noise - x0, scheduler.timesteps[0], sample, output)
        self.assertLess(float((estimate - x0).abs().max()), 1e-4)

    def test_multistep_epsilon_x0_is_recovered(self):
        scheduler = diffusers.DPMSolverMultistepScheduler()
        scheduler.set_timesteps(10)
        timestep = scheduler.timesteps[0]
        alpha = scheduler.alphas_cumprod[int(timestep)]
        x0 = torch.randn(1, 4, 8, 8)
        eps = torch.randn_like(x0)
        sample = alpha.sqrt() * x0 + (1 - alpha).sqrt() * eps
        output = scheduler.step(eps, timestep, sample)
        estimate = preview._estimate_x0(scheduler, eps, timestep, sample, output)
        self.assertLess(float((estimate - x0).abs().max()), 1e-3)

    def test_first_run_fits_colors_and_later_runs_use_them(self):
        torch.manual_seed(0)
        x0 = torch.randn(1, 4, 12, 16)
        weights = torch.randn(4, 3) * 0.15
        pipeline = _FakePipeline(x0, weights)
        received = []

        def run():
            kwargs = {'width': 128, 'height': 96, 'num_inference_steps': 6}
            with preview.preview_context(received.append, 2):
                with preview.capture(pipeline, kwargs) as state:
                    state.finish(pipeline(**kwargs))

        run()
        self.assertEqual([p.step for p in received], [2, 4, 6, 6])
        self.assertEqual(len(received[0].frames), 1)
        self.assertFalse(received[0].calibrated)
        self.assertTrue(received[-1].calibrated)
        self.assertTrue(received[-1].final)
        self.assertTrue(os.path.exists(preview.get_preview_cache_path()))
        self.assertNotIn('step', vars(pipeline.scheduler))

        received.clear()
        preview._projections = None
        run()
        self.assertTrue(all(p.calibrated for p in received))
        self.assertEqual([p.step for p in received], [2, 4, 6])

    def test_minimax_rows_preview_on_the_patch_grid(self):
        # 16 * patch 2. Eight latent frames divide a 16-pixel grid too, which
        # would show two scrambled frames instead of eight.
        pipeline = types.SimpleNamespace(
            vae_spatial_compression_ratio=16, patch_size=(1, 2, 2), vae=_Vae())
        self.assertEqual(preview._stride_hint(pipeline), 32)
        frames, height, width = 8, 24, 42
        x0 = torch.randn(frames * height * width, 96)
        received = []
        state = preview._Capture(
            pipeline, {'width': 1344, 'height': 768}, received.append, 1)
        state.calls = 1
        state._deliver(x0, False)
        self.assertEqual(len(received), 1)
        self.assertEqual(len(received[0].frames), frames)

    def test_copied_scheduler_keeps_its_own_step_index(self):
        # LTX-2 deepcopies the scheduler for audio. The copy must not advance
        # the watched scheduler, or step() runs off the end of sigmas.
        pipeline = _FakePipeline(torch.randn(1, 4, 12, 16), torch.randn(4, 3))
        scheduler = pipeline.scheduler
        original_step = type(scheduler).step
        seen = []

        def instance_step(*args, **kwargs):
            seen.append(tuple(args[2].shape))
            return original_step(scheduler, *args, **kwargs)

        scheduler.step = instance_step
        received = []
        state = preview._Capture(
            pipeline, {'width': 128, 'height': 96}, received.append, 1)
        state.install()
        try:
            scheduler.set_timesteps(8)
            audio = copy.deepcopy(scheduler)
            audio.set_begin_index(0)
            sample = torch.randn(1, 4, 12, 16)
            audio_sample = torch.randn(1, 101, 128)
            for timestep in list(scheduler.timesteps):
                scheduler.step(torch.zeros_like(sample), timestep, sample, return_dict=False)
                audio.step(
                    torch.zeros_like(audio_sample), timestep, audio_sample, return_dict=False)
            self.assertEqual(int(scheduler.step_index), 8)
            self.assertEqual(int(audio.step_index), 8)
            self.assertEqual(len(received), 8)
            self.assertEqual(seen, [tuple(sample.shape)] * 8)
        finally:
            state.uninstall()
        self.assertIs(scheduler.step, instance_step)
        self.assertIs(type(scheduler).step, original_step)
        self.assertNotIn('step', vars(audio))

    def test_projection_key_follows_the_loaded_vae(self):
        # LTX-2 and LTX-2.5 share a class, channel count, and scaling factor.
        # The decoder widths are what differ, and those live in the config.
        root = pathlib.Path(__file__).parents[2] / 'dgenerate' / 'pipelinewrapper' / 'hub_configs'
        ltx2 = json.loads((root / 'models--Lightricks--LTX-2' / 'vae' / 'config.json').read_text(encoding='utf-8'))
        ltx25 = json.loads((root / 'models--Lightricks--LTX-2.5-Diffusers' / 'vae' / 'config.json').read_text(encoding='utf-8'))

        def vae(config, shapes=(), mean=None):
            class _LoadedVae:
                def named_parameters(self):
                    for name, shape in shapes:
                        yield name, torch.empty(shape)

            loaded = _LoadedVae()
            loaded.config = types.SimpleNamespace(**config)
            if mean is not None:
                loaded.latents_mean = mean
                loaded.latents_std = torch.ones_like(mean)
            return types.SimpleNamespace(vae=loaded)

        same_layout = dict(latent_channels=128, scaling_factor=1.0, _diffusers_version='0.1')
        other_version = dict(same_layout, _diffusers_version='9.9')
        wider = dict(same_layout, block_out_channels=[256, 2048])
        narrower = dict(same_layout, block_out_channels=[256, 1024])
        stock_shapes = (('decoder.conv.weight', (3, 128, 3, 3)),)
        deep_shapes = stock_shapes + (('decoder.extra.weight', (128, 128)),)
        self.assertEqual(
            preview._projection_key(vae(same_layout, stock_shapes), 128),
            preview._projection_key(vae(other_version, stock_shapes), 128))
        self.assertNotEqual(
            preview._projection_key(vae(wider, stock_shapes), 128),
            preview._projection_key(vae(narrower, stock_shapes), 128))
        self.assertNotEqual(
            preview._projection_key(vae(same_layout, stock_shapes), 128),
            preview._projection_key(vae(same_layout, deep_shapes), 128))
        shifted = torch.zeros(128)
        shifted[0] = 0.5
        self.assertNotEqual(
            preview._projection_key(vae(same_layout, stock_shapes, torch.zeros(128)), 128),
            preview._projection_key(vae(same_layout, stock_shapes, shifted), 128))
        self.assertNotEqual(
            preview._projection_key(vae(same_layout, stock_shapes), 128),
            preview._projection_key(vae(same_layout, stock_shapes), 64))
        self.assertNotEqual(
            preview._projection_key(vae(ltx2, stock_shapes), 128),
            preview._projection_key(vae(ltx25, stock_shapes), 128))

    def test_wide_video_latent_fits_across_the_clip(self):
        # LTX-2 is 128 channels. At 640x384 the latent grid is 12x20, and one
        # frame has fewer pixels than the fit requires. A causal VAE then
        # decodes F latent frames to (F - 1) * 8 + 1 pictures. Only picture
        # i * 8 belongs to latent frame i; the frames between are decoys.
        torch.manual_seed(0)
        latent_frames, height, width, channels = 5, 12, 20, 128
        ratio = 8
        packed = latent_frames * height * width
        x0 = torch.rand(1, packed, channels)
        weights = torch.randn(channels, 3) * 0.02
        pixel_count = (latent_frames - 1) * ratio + 1
        blank = PIL.Image.new('RGB', (width * 32, height * 32), (0, 0, 0))
        images = [blank] * pixel_count
        for index in range(latent_frames):
            row = x0[0, index * height * width:(index + 1) * height * width]
            rgb = (row.reshape(height, width, channels) @ weights + 0.5).clamp(0, 1)
            image = PIL.Image.fromarray((rgb.numpy() * 255).round().astype(numpy.uint8))
            images[index * ratio] = image.resize((width * 32, height * 32), PIL.Image.Resampling.NEAREST)
        pipeline = types.SimpleNamespace(
            vae=_Vae(), vae_spatial_compression_ratio=32, scheduler=None)
        received = []
        state = preview._Capture(
            pipeline, {'width': width * 32, 'height': height * 32}, received.append, 1)
        state.final_x0 = x0
        state.calls = 1
        state._deliver(x0, True)
        self.assertFalse(received[0].calibrated)
        features = preview._feature_frames(x0, (width * 32, height * 32), 32)
        self.assertIsNone(preview._fit_projection(features[0], images[0]))
        self.assertTrue(state._calibrate(types.SimpleNamespace(frames=[images])))
        received.clear()
        state._deliver(x0, False)
        self.assertTrue(received[0].calibrated)
        fitted = numpy.asarray(received[0].frames[0].resize((width, height), PIL.Image.Resampling.BOX))
        target = numpy.asarray(images[0].resize((width, height), PIL.Image.Resampling.BOX))
        self.assertLess(float(numpy.abs(fitted.astype(float) - target.astype(float)).mean()), 8)

    def test_video_preview_plays_the_latent_frames(self):
        torch.manual_seed(0)
        x0 = torch.randn(1, 16, 5, 12, 16)
        pipeline = _FakePipeline(x0, torch.randn(16, 3))
        received = []
        state = preview._Capture(
            pipeline, {'width': 128, 'height': 96}, received.append, 1)
        state.calls = 1
        state._deliver(x0, False)
        self.assertEqual(len(received), 1)
        self.assertEqual(len(received[0].frames), 5)
        self.assertEqual(received[0].image.size, received[0].frames[2].size)

    def test_capture_does_nothing_without_a_callback(self):
        pipeline = _FakePipeline(torch.randn(1, 4, 12, 16), torch.randn(4, 3))
        step = pipeline.scheduler.step
        with preview.capture(pipeline, {}) as state:
            self.assertIs(pipeline.scheduler.step.__func__, step.__func__)
            state.finish(None)


if __name__ == '__main__':
    unittest.main()
