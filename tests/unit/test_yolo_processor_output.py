import os
import tempfile
import types
import unittest
from unittest.mock import patch

import PIL.Image
import PIL.ImageDraw
import torch

import dgenerate.imageprocessors.util as _util
import dgenerate.imageprocessors.yolo as _yolo
import dgenerate.imageprocessors.yolo_sam as _yolo_sam
from dgenerate.imageprocessors import ImageProcessorLoader

_IMAGE_SIZE = (128, 64)

# left to right: a hand, two faces, then another hand
_BOXES = ((2, 10, 22, 30), (32, 10, 52, 30), (62, 10, 82, 30), (92, 10, 122, 30))
_CLASSES = (1, 0, 0, 1)


class _Boxes:
    def __init__(self):
        self.xyxy = torch.tensor(_BOXES, dtype=torch.float32)
        self.conf = torch.full((len(_BOXES),), 0.9)
        self.cls = torch.tensor(_CLASSES, dtype=torch.float32)

    def __len__(self):
        return len(self.xyxy)


class _FakeYolo:
    model = torch.nn.Identity()

    def __call__(self, image, conf, device=None):
        return [types.SimpleNamespace(boxes=_Boxes(), masks=None, names={0: 'face', 1: 'hand'})]


class _Masks:
    def __init__(self, count):
        self.data = torch.zeros(count, _IMAGE_SIZE[1], _IMAGE_SIZE[0])
        self.data[:, 10:30, 10:30] = 1

    def __len__(self):
        return len(self.data)


class _FakeSam:
    model = torch.nn.Identity()

    def __call__(self, image, bboxes, device=None):
        return [types.SimpleNamespace(masks=_Masks(len(bboxes)))]


def _load_yolo(arguments):
    with patch.object(_yolo.YOLOProcessor, '_get_model_path', lambda self, m: __file__), \
            patch.object(_yolo.YOLOProcessor, 'load_object_cached', lambda self, **kwargs: _FakeYolo()):
        return ImageProcessorLoader().load(f'yolo;model=model.pt;{arguments}', device='cpu')


def _load_yolo_sam(arguments):
    models = iter((_FakeYolo(), _FakeSam()))
    with patch.object(_yolo_sam.YOLOSAMProcessor, '_get_yolo_model_path', lambda self, m: __file__), \
            patch.object(_yolo_sam.YOLOSAMProcessor, '_get_sam_model_path', lambda self, m: __file__), \
            patch.object(_yolo_sam.YOLOSAMProcessor, 'load_object_cached', lambda self, **kwargs: next(models)):
        return ImageProcessorLoader().load(f'yolo-sam;yolo-model=model.pt;{arguments}', device='cpu')


def _label_indices(processor):
    labels = []
    with patch.object(PIL.ImageDraw.ImageDraw, 'text',
                      lambda self, xy, text, *args, **kwargs: labels.append(text)):
        processor._process(PIL.Image.new('RGB', _IMAGE_SIZE))
    return [int(label.split(':')[0]) for label in labels]


class TestYoloMaskShape(unittest.TestCase):

    def _mask(self, shape):
        processor = _load_yolo(f'masks=True;index-filter=0;mask-shape={shape}')
        return processor._process(PIL.Image.new('RGB', _IMAGE_SIZE)).convert('L')

    def test_rectangle_aliases(self):
        for shape in ('r', 'rect', 'rectangle', 'Rectangle'):
            with self.subTest(shape=shape):
                mask = self._mask(shape)
                self.assertEqual(mask.getpixel((12, 20)), 255)
                self.assertEqual(mask.getpixel((3, 11)), 255)

    def test_circle_aliases(self):
        for shape in ('c', 'circle', 'ellipse', 'Circle'):
            with self.subTest(shape=shape):
                mask = self._mask(shape)
                self.assertEqual(mask.getpixel((12, 20)), 255)
                self.assertEqual(mask.getpixel((3, 11)), 0)


class TestDetectionLabels(unittest.TestCase):
    """A label shows the value "index-filter" selects that detection with."""

    def test_labels_match_index_filter(self):
        for load in (_load_yolo, _load_yolo_sam):
            for arguments, expected in (
                    ('masks=False', [0, 1, 2, 3]),
                    ('index-filter=2', [2]),
                    ('index-filter=1,3', [1, 3]),
                    # index-filter counts what class-filter left
                    ('class-filter=hand', [0, 1]),
                    ('class-filter=hand;index-filter=1', [1])):
                with self.subTest(load=load.__name__, arguments=arguments):
                    self.assertEqual(_label_indices(load(arguments)), expected)


class TestOfficialYoloAssetPaths(unittest.TestCase):
    def test_matching_filename_is_not_enough(self):
        self.assertFalse(_util.is_official_yolo_asset(r'C:\tmp\evil\yolov8n.pt'))
        self.assertFalse(_util.is_official_yolo_asset('https://evil.example/yolov8n.pt'))
        with tempfile.TemporaryDirectory() as tmp:
            evil = os.path.join(tmp, 'yolov8n.pt')
            with open(evil, 'wb') as handle:
                handle.write(b'evil')
            self.assertFalse(_util.is_official_yolo_asset(evil, evil))

    def test_bare_official_spec_is_trusted(self):
        self.assertTrue(_util.is_official_yolo_asset('yolov8n.pt', 'yolov8n.pt'))


if __name__ == '__main__':
    unittest.main()
