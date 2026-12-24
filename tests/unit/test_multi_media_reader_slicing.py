import os
import tempfile
import unittest

import PIL.Image

import dgenerate.mediainput as _mi


class TestMultiMediaReaderSlicing(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls._temp_dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._temp_dir.cleanup)

        cls.animation = os.path.join(cls._temp_dir.name, 'animation.gif')
        frames = [PIL.Image.new('RGB', (32, 32), (i * 20, 0, 0)) for i in range(10)]
        frames[0].save(cls.animation, save_all=True, append_images=frames[1:], duration=50)

        cls.image = os.path.join(cls._temp_dir.name, 'image.png')
        PIL.Image.new('RGB', (32, 32), 'blue').save(cls.image)

    @staticmethod
    def _read(paths, start, end):
        with _mi.MultiMediaReader([_mi.MediaReaderSpec(p) for p in paths], start, end) as reader:
            total = reader.total_frames
            return total, [[image.getpixel((0, 0)) for image in images] for images in reader]

    def test_slices_select_the_requested_frames(self):
        _, everything = self._read([self.animation], 0, None)
        self.assertEqual(len(everything), 10)

        for start, end in ((0, 3), (4, 9), (5, 5), (6, 9), (6, None), (9, 9), (9, None), (6, 50)):
            expected = everything[start:None if end is None else end + 1]
            with self.subTest(start=start, end=end):
                total, frames = self._read([self.animation], start, end)
                self.assertEqual(frames, expected)
                self.assertEqual(total, len(expected))

            # A still image repeats for every frame in the slice
            with self.subTest(start=start, end=end, with_image=True):
                total, frames = self._read([self.image, self.animation], start, end)
                self.assertEqual([f[1] for f in frames], [e[0] for e in expected])
                self.assertEqual({f[0] for f in frames}, {(0, 0, 255)})
                self.assertEqual(total, len(expected))

    def test_start_past_the_end_is_rejected(self):
        for paths, start, count in (
                ([self.animation], 10, 10),
                ([self.image, self.animation], 10, 10),
                ([self.image], 1, 1)):
            with self.subTest(paths=paths):
                with self.assertRaisesRegex(
                        _mi.FrameStartOutOfBounds, f'total frame count is {count}'):
                    self._read(paths, start, None)


if __name__ == '__main__':
    unittest.main()
