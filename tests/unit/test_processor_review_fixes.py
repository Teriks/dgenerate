import contextlib
import inspect
import io
import os
import tempfile
import types
import typing
import unittest
import zipfile
from unittest.mock import patch

import PIL.Image
import torch

import dgenerate.extras.sada.patch as _sada
import dgenerate.image_process.arguments as _image_process_args
import dgenerate.imageprocessors.imageprocessor as _imageprocessor
import dgenerate.imageprocessors.upscaler as _upscaler
import dgenerate.imageprocessors.upscaler_ncnn as _upscaler_ncnn
import dgenerate.imageprocessors.yolo as _yolo
import dgenerate.latentsprocessors.latentsprocessor as _latentsprocessor
import dgenerate.plugin as _plugin
from dgenerate.extras.DistillT5.models.T5_encoder import T5ProjectionConfig
from dgenerate.extras.argostranslate.package import _safe_extract_zip
from dgenerate.extras.asdff.yolo import yolo_detector
from dgenerate.image_process.renderloop import ImageProcessRenderLoop
from dgenerate.imageprocessors import ImageProcessorLoader
from dgenerate.imageprocessors.imageprocessorchain import ImageProcessorChain
from dgenerate.latentsprocessors import LatentsProcessorArgumentError, LatentsProcessorLoader
from dgenerate.latentsprocessors.latentsprocessorchain import LatentsProcessorChain
from dgenerate.latentsprocessors.noise import NoiseProcessor
from dgenerate.pipelinewrapper.enums import ModelType
from dgenerate.promptupscalers.magicpromptupscaler import _allow_trust_remote_code


class _Scheduler:
    num_train_timesteps = 1000

    def add_noise(self, latents, noise, timesteps):
        self.seen = (latents.device, noise.device, timesteps.device, noise.dtype)
        return latents + noise


class _Pipeline:
    def __init__(self):
        self.scheduler = _Scheduler()


class _CpuImageProcessor(_imageprocessor.ImageProcessor):
    NAMES = ['review-cpu']
    HIDE_ARGS = ['device', 'model-offload']

    def impl_pre_resize(self, image, resize_resolution):
        return image

    def impl_post_resize(self, image):
        return image


class TestNoiseProcessorDevice(unittest.TestCase):
    def _run(self, device, dtype):
        processor = NoiseProcessor(
            loaded_by_name='noise',
            model_type=ModelType.SD,
            timestep=10,
            seed=3)
        latents = torch.zeros(1, 4, 8, 8, device=device, dtype=dtype)
        pipeline = _Pipeline()
        out = processor.impl_process(pipeline, latents)
        self.assertEqual(out.device.type, torch.device(device).type)
        self.assertEqual(out.dtype, dtype)
        self.assertEqual(pipeline.scheduler.seen[0].type, torch.device(device).type)
        self.assertEqual(pipeline.scheduler.seen[1].type, torch.device(device).type)
        self.assertEqual(pipeline.scheduler.seen[2].type, torch.device(device).type)
        self.assertEqual(pipeline.scheduler.seen[3], dtype)

    def test_cpu_latents(self):
        self._run('cpu', torch.float32)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is required')
    def test_cuda_latents(self):
        self._run('cuda', torch.float16)


class TestProcessorDeviceAndCache(unittest.TestCase):
    def test_latents_processor_rejects_invalid_device(self):
        with self.assertRaises(LatentsProcessorArgumentError):
            LatentsProcessorLoader().load('scale;factor=1', model_type=ModelType.SD, device='not-a-device')

    def test_image_to_cache_size_only_on_cpu_gpu_transition(self):
        processor = _CpuImageProcessor(loaded_by_name='review-cpu')
        processor.set_size_estimate(100)
        cache = _imageprocessor._image_processor_cache
        start = cache.size
        processor.to('cpu')
        self.assertEqual(cache.size, start)
        if torch.cuda.is_available():
            processor.to('cuda')
            after_gpu = cache.size
            processor.to('cuda')
            self.assertEqual(cache.size, after_gpu)
            processor.to('cpu')
            self.assertEqual(cache.size, after_gpu + 100)

    def _non_cpu_device(self):
        if torch.cuda.is_available():
            return 'cuda'
        # Keep a non-cpu child even without a GPU so a chain hard-coded to
        # cpu cannot satisfy the assertion.
        return 'cuda'

    def _image_child_on_device(self, device):
        if torch.cuda.is_available() or device == 'cpu':
            return _CpuImageProcessor(loaded_by_name='review-cpu', device=device)
        child = _CpuImageProcessor(loaded_by_name='review-cpu', device='cpu')
        child._ImageProcessor__device = device
        return child

    def _allow_non_cpu_without_cuda(self):
        if torch.cuda.is_available():
            return contextlib.nullcontext()
        return patch('dgenerate.torchutil.is_valid_device_string', return_value=True)

    def test_image_chain_uses_child_device(self):
        device = self._non_cpu_device()
        child = self._image_child_on_device(device)
        with self._allow_non_cpu_without_cuda():
            chain = ImageProcessorChain([child])
        self.assertEqual(chain.device, child.device)
        self.assertEqual(torch.device(chain.device).type, torch.device(device).type)
        self.assertNotEqual(torch.device(chain.device).type, 'cpu')
        moved = []
        original_to = child.to

        def tracking_to(target):
            moved.append(str(target))
            return original_to(target)

        child.to = tracking_to
        chain.process(PIL.Image.new('RGB', (8, 8)))
        self.assertTrue(moved)
        self.assertTrue(all(torch.device(item).type == torch.device(device).type for item in moved))
        self.assertFalse(all(torch.device(item).type == 'cpu' for item in moved))
        chain.to('cpu')
        self.assertEqual(torch.device(moved[-1]).type, 'cpu')

    def test_latents_chain_uses_child_device(self):
        device = self._non_cpu_device()
        if torch.cuda.is_available():
            child = LatentsProcessorLoader().load(
                'scale;factor=1', model_type=ModelType.SD, device=device)
        else:
            child = LatentsProcessorLoader().load(
                'scale;factor=1', model_type=ModelType.SD, device='cpu')
            child._LatentsProcessor__device = device
        with self._allow_non_cpu_without_cuda():
            chain = LatentsProcessorChain([child])
        self.assertEqual(chain.device, child.device)
        self.assertEqual(torch.device(chain.device).type, torch.device(device).type)
        self.assertNotEqual(torch.device(chain.device).type, 'cpu')
        called = []
        original = child.to
        child.to = lambda target: called.append(str(target)) or original(target)
        chain.to(device)
        self.assertEqual([torch.device(item).type for item in called], [torch.device(device).type])
        self.assertNotEqual(torch.device(called[0]).type, 'cpu')


class TestNcnnFenceIndex(unittest.TestCase):
    def test_unindexed_cuda_is_device_zero(self):
        processor = _upscaler_ncnn.UpscalerNCNNProcessor.__new__(
            _upscaler_ncnn.UpscalerNCNNProcessor)
        processor._use_gpu = True
        processor._gpu_index = 0
        destroyed = []

        pipe = types.SimpleNamespace(device=torch.device('cuda'))
        with patch.object(_upscaler_ncnn._pipelines, 'get_last_called_pipeline', lambda: pipe), \
                patch.object(_upscaler_ncnn._pipelines, 'get_torch_device', lambda p: p.device), \
                patch.object(_upscaler_ncnn._pipelines, 'destroy_last_called_pipeline',
                             lambda: destroyed.append(True)):
            processor._pipeline_fence()
        self.assertEqual(destroyed, [True])


class TestUpscalerFp16Error(unittest.TestCase):
    def test_unsupported_dtype_does_not_use_unassigned_model(self):
        processor = types.SimpleNamespace(
            argument_error=lambda message: ValueError(message),
            local_files_only=True,
            auth_token=None,
            set_size_estimate=lambda size: None,
            size_estimate=0,
            load_object_cached=lambda **kwargs: kwargs['method'](),
        )

        with tempfile.NamedTemporaryFile(suffix='.pth', delete=False) as handle:
            handle.write(b'not-a-model')
            path = handle.name
        try:
            with patch.object(_upscaler.spandrel.ModelLoader, 'load_from_file',
                              side_effect=_upscaler.spandrel.UnsupportedDtypeError('fp16')):
                with self.assertRaises(ValueError) as raised:
                    _upscaler.UpscalerProcessor._load_upscaler_model(
                        processor, path, torch.float16)
            self.assertIn('float16', str(raised.exception))
            self.assertNotIn('has no attribute', str(raised.exception))
        finally:
            os.unlink(path)


class TestYoloInferenceDevice(unittest.TestCase):
    def test_yolo_passes_processor_device(self):
        seen = []

        class _Boxes:
            xyxy = torch.zeros(0, 4)
            conf = torch.zeros(0)
            cls = torch.zeros(0)

            def __len__(self):
                return 0

        class _Model:
            model = torch.nn.Identity()

            def __call__(self, image, conf, device=None):
                seen.append(device)
                return [types.SimpleNamespace(boxes=_Boxes(), masks=None, names={})]

        with patch.object(_yolo.YOLOProcessor, '_get_model_path', lambda self, m: __file__), \
                patch.object(_yolo.YOLOProcessor, 'load_object_cached', lambda self, **kwargs: _Model()):
            processor = ImageProcessorLoader().load('yolo;model=model.pt', device='cpu')
        processor._process(PIL.Image.new('RGB', (16, 16)))
        self.assertEqual(seen, ['cpu'])

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is required')
    def test_yolo_cpu_device_is_not_replaced_by_cuda(self):
        seen = []

        class _Boxes:
            xyxy = torch.zeros(0, 4)
            conf = torch.zeros(0)
            cls = torch.zeros(0)

            def __len__(self):
                return 0

        class _Model:
            model = torch.nn.Identity()

            def __call__(self, image, conf, device=None):
                seen.append(device)
                return [types.SimpleNamespace(boxes=_Boxes(), masks=None, names={})]

        with patch.object(_yolo.YOLOProcessor, '_get_model_path', lambda self, m: __file__), \
                patch.object(_yolo.YOLOProcessor, 'load_object_cached', lambda self, **kwargs: _Model()):
            processor = ImageProcessorLoader().load('yolo;model=model.pt', device='cpu')
        processor.to('cpu')
        processor._process(PIL.Image.new('RGB', (16, 16)))
        self.assertEqual(seen, ['cpu'])


class TestSadaUnpatchHooks(unittest.TestCase):
    def test_remove_patch_clears_hooks_and_forward_works(self):
        class _Unet(torch.nn.Module):
            def forward(self, x):
                return x + 1

        pipe = types.SimpleNamespace(unet=_Unet())
        pipe.unet._tome_info = {'hooks': [], 'size': None, 'args': {}}
        _sada.hook_tome_model(pipe.unet)
        self.assertTrue(pipe.unet._forward_pre_hooks)
        _sada.remove_patch(pipe)
        self.assertFalse(getattr(pipe.unet, '_forward_pre_hooks', {}))
        self.assertFalse(hasattr(pipe.unet, '_tome_info'))
        out = pipe.unet(torch.ones(1, 1, 2, 2))
        self.assertTrue(torch.equal(out, torch.full((1, 1, 2, 2), 2.0)))


class TestPluginNestedUnionSchema(unittest.TestCase):
    def test_nested_union_resolves_inner_args(self):
        class Nested(_plugin.Plugin):
            NAMES = ['nested-union-review']

            def __init__(self, value: int | str | None = None, **kwargs):
                super().__init__(**kwargs)

        schema = Nested.get_accepted_args_schema('nested-union-review')
        self.assertEqual(schema['value']['types'], ['int', 'str'])
        self.assertTrue(schema['value']['optional'])


class TestImageProcessAuthToken(unittest.TestCase):
    def test_parser_accepts_auth_token(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'image.png')
            PIL.Image.new('RGB', (8, 8)).save(path)
            parsed = _image_process_args.parse_args(
                [path, '--auth-token', 'hf-token', '--processors', 'canny'],
                throw=True)
            self.assertEqual(parsed.auth_token, 'hf-token')

    def test_renderloop_passes_auth_token(self):
        loop = ImageProcessRenderLoop()
        loop.config.input = []
        loop.config.processors = ['canny']
        loop.config.auth_token = 'hf-token'
        seen = {}

        def load(uris, **kwargs):
            seen.update(kwargs)
            return None

        loop.image_processor_loader.load = load
        loop.config.input = []
        try:
            list(loop._run())
        except Exception:
            pass
        self.assertEqual(seen.get('auth_token'), 'hf-token')


class TestMagicPromptTrustRemoteCode(unittest.TestCase):
    def test_arbitrary_repo_requires_opt_in(self):
        self.assertFalse(_allow_trust_remote_code('someone/random-model', False))
        self.assertTrue(_allow_trust_remote_code('someone/random-model', True))
        self.assertTrue(_allow_trust_remote_code(
            'Gustavosta/MagicPrompt-Stable-Diffusion', False))


class TestDistillT5Config(unittest.TestCase):
    def test_project_out_dim_is_read(self):
        config = T5ProjectionConfig(project_out_dim=1234)
        self.assertEqual(config.project_out_dim, 1234)
        fallback = T5ProjectionConfig(out_dim=2222)
        self.assertEqual(fallback.project_out_dim, 2222)


class TestAdetailerEmptyFilters(unittest.TestCase):
    def test_filtered_out_detections_keep_original(self):
        class _Boxes:
            def __init__(self):
                self.xyxy = torch.tensor([[1.0, 1.0, 8.0, 8.0]])
                self.conf = torch.tensor([0.9])
                self.cls = torch.tensor([0.0])

        class _Pred:
            boxes = _Boxes()
            masks = None

        class _Model:
            names = {0: 'face'}

            def to(self, device):
                return self

            def __call__(self, image, conf, device=None):
                return [_Pred()]

        with patch('dgenerate.extras.asdff.yolo._ultralytics_yolo', lambda: (lambda path: _Model())), \
                patch('dgenerate.imageprocessors.util.load_ultralytics_model',
                      lambda factory, path, spec=None: factory(path)):
            masks = yolo_detector(
                PIL.Image.new('RGB', (16, 16)),
                model_path='face_yolov8n.pt',
                device='cpu',
                class_filter={'person'})
        self.assertIsNone(masks)


class TestArgosZipSlip(unittest.TestCase):
    def test_zip_slip_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = io.BytesIO()
            with zipfile.ZipFile(archive, 'w') as zipf:
                zipf.writestr('../escape.txt', 'nope')
            archive.seek(0)
            with zipfile.ZipFile(archive, 'r') as zipf:
                with self.assertRaises(Exception) as raised:
                    _safe_extract_zip(zipf, tmp)
            self.assertIn('zip-slip', str(raised.exception).lower())
            self.assertFalse(os.path.exists(os.path.join(os.path.dirname(tmp), 'escape.txt')))


class TestControlNetAuxLazyImport(unittest.TestCase):
    def test_package_getattr_loads_canny(self):
        import dgenerate.extras.controlnet_aux as cna
        self.assertTrue(hasattr(cna, 'CannyDetector'))
        self.assertTrue(inspect.isclass(cna.CannyDetector))


class TestOfficialYoloAsset(unittest.TestCase):
    def test_arbitrary_path_and_url_are_not_official(self):
        from dgenerate.imageprocessors.util import is_official_yolo_asset

        self.assertFalse(is_official_yolo_asset(r'C:\tmp\evil\yolov8n.pt'))
        self.assertFalse(is_official_yolo_asset(
            r'C:\tmp\evil\yolov8n.pt', r'C:\tmp\evil\yolov8n.pt'))
        self.assertFalse(is_official_yolo_asset('https://evil.example/yolov8n.pt'))
        self.assertFalse(is_official_yolo_asset(
            'https://evil.example/yolov8n.pt',
            os.path.join(tempfile.gettempdir(), 'yolov8n.pt')))
        self.assertFalse(is_official_yolo_asset('/tmp/evil/yolov8n.pt'))

    def test_bare_official_name_is_official(self):
        from dgenerate.imageprocessors.util import is_official_yolo_asset

        self.assertTrue(is_official_yolo_asset('yolov8n.pt'))
        self.assertTrue(is_official_yolo_asset('face_yolov8n.pt'))
        self.assertTrue(is_official_yolo_asset('sam_b.pt'))

    def test_official_hf_cache_path_is_official(self):
        from dgenerate.imageprocessors.util import is_official_yolo_asset
        import huggingface_hub.constants as hf_constants

        cache_file = os.path.join(
            hf_constants.HF_HUB_CACHE,
            'models--Bingsu--adetailer',
            'snapshots',
            'abc123',
            'face_yolov8n.pt')
        self.assertTrue(is_official_yolo_asset(cache_file, cache_file))
        self.assertTrue(is_official_yolo_asset('Bingsu/adetailer', cache_file))

    def test_unsafe_fallback_is_refused_for_user_paths(self):
        import dgenerate.imageprocessors.util as util

        calls = []

        def factory(path):
            calls.append(path)
            raise RuntimeError('safe load failed')

        with self.assertRaises(RuntimeError):
            util.load_ultralytics_model(
                factory, r'C:\tmp\evil\yolov8n.pt', r'C:\tmp\evil\yolov8n.pt')
        self.assertEqual(calls, [r'C:\tmp\evil\yolov8n.pt'])


class TestNestedProcessorDownloadFlags(unittest.TestCase):
    def _assert_flags(self, processor, uri='canny'):
        seen = {}

        class _Dummy:
            def process(self, image, **kwargs):
                return image

            def to(self, device):
                return self

        def create(uris, **kwargs):
            seen.update(kwargs)
            return _Dummy()

        with patch('dgenerate.imageprocessors.create_image_processor', create):
            processor._run_image_processor(
                uri,
                PIL.Image.new('RGB', (8, 8)),
                resize_resolution=None,
                aspect_correct=False,
                align=1)
        self.assertTrue(seen.get('local_files_only'))
        self.assertEqual(seen.get('auth_token'), 'hf-token')
        self.assertEqual(seen.get('device'), processor.device)
        self.assertEqual(seen.get('model_offload'), processor.model_offload)

    def test_crop_to_mask_passes_download_flags(self):
        from dgenerate.imageprocessors.crop_to_mask import CropToMaskProcessor

        processor = CropToMaskProcessor(
            loaded_by_name='crop-to-mask',
            local_files_only=True,
            auth_token='hf-token',
            device='cpu')
        self._assert_flags(processor)

    def test_paste_passes_download_flags(self):
        from dgenerate.imageprocessors.paste import PasteProcessor

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'paste.png')
            PIL.Image.new('RGB', (8, 8)).save(path)
            processor = PasteProcessor(
                loaded_by_name='paste',
                image=path,
                local_files_only=True,
                auth_token='hf-token',
                device='cpu')
            try:
                self._assert_flags(processor)
            finally:
                processor._paste_image.close()

    def test_inpaint_passes_download_flags(self):
        from dgenerate.imageprocessors.inpaint import InpaintProcessor

        with tempfile.TemporaryDirectory() as tmp:
            mask = os.path.join(tmp, 'mask.png')
            model = os.path.join(tmp, 'model.pt')
            PIL.Image.new('L', (8, 8), 255).save(mask)
            with open(model, 'wb') as handle:
                handle.write(b'not-a-model')
            with patch.object(InpaintProcessor, '_load_inpaint_model',
                              lambda self, path, dtype: torch.nn.Identity()):
                processor = InpaintProcessor(
                    loaded_by_name='inpaint',
                    model=model,
                    mask=mask,
                    local_files_only=True,
                    auth_token='hf-token',
                    device='cpu')
            self._assert_flags(processor)

    def test_patchmatch_passes_download_flags(self):
        from dgenerate.imageprocessors.patchmatch import PatchMatchProcessor

        with tempfile.TemporaryDirectory() as tmp:
            mask = os.path.join(tmp, 'mask.png')
            PIL.Image.new('L', (8, 8), 255).save(mask)
            processor = PatchMatchProcessor(
                loaded_by_name='patchmatch',
                mask=mask,
                local_files_only=True,
                auth_token='hf-token',
                device='cpu')
            self._assert_flags(processor)


class TestSamEmptyMasks(unittest.TestCase):
    def test_no_masks_returns_empty_map(self):
        import numpy
        import dgenerate.imageprocessors.sam as sam

        fake_model = torch.nn.Identity()
        fake_sam = types.SimpleNamespace(
            mask_generator=types.SimpleNamespace(
                generate=lambda image: [],
                predictor=types.SimpleNamespace(model=fake_model),
            ),
            show_anns=lambda anns: None,
        )
        with patch.object(sam.SegmentAnythingProcessor, 'load_object_cached',
                          lambda self, **kwargs: fake_sam):
            processor = sam.SegmentAnythingProcessor(
                loaded_by_name='sam', device='cpu')
        result = processor._process(PIL.Image.new('RGB', (16, 12), (10, 20, 30)))
        self.assertEqual(result.size, (16, 12))
        array = numpy.array(result)
        self.assertEqual(array.shape, (12, 16, 3))
        self.assertTrue((array == 0).all())


if __name__ == '__main__':
    unittest.main()
