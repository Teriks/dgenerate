import pathlib
import tempfile
import unittest

import PIL.Image
import torch

import dgenerate.mediainput as _mi


class ImageSeedAnimatedLatentsTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls._temp_dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._temp_dir.cleanup)

        directory = pathlib.Path(cls._temp_dir.name)
        cls.animation = (directory / 'animation.gif').as_posix()
        frames = [PIL.Image.new('RGB', (32, 32), (i * 20, 0, 0)) for i in range(10)]
        frames[0].save(cls.animation, save_all=True, append_images=frames[1:], duration=50)

        cls.latents = (directory / 'latents.pt').as_posix()
        torch.save(torch.ones(4, 4, 4), cls.latents)

    def test_latents_repeat_for_every_frame(self):
        uri = f'"{self.animation}";latents="{self.latents}"'
        everything = [seed.images[0].getpixel((0, 0)) for seed in _mi.iterate_image_seed(f'"{self.animation}"')]
        self.assertEqual(len(everything), 10)

        for start, end in ((0, None), (3, 6)):
            with self.subTest(start=start, end=end):
                expected = everything[start:None if end is None else end + 1]
                seeds = list(_mi.iterate_image_seed(uri, start, end))
                self.assertEqual([s.images[0].getpixel((0, 0)) for s in seeds], expected)
                self.assertTrue(all(torch.equal(s.latents[0], torch.ones(4, 4, 4)) for s in seeds))
                info = _mi.get_image_seed_info(uri, start, end)
                self.assertTrue(info.is_animation)
                self.assertEqual(info.total_frames, len(expected))
                self.assertAlmostEqual(info.fps, 20)

    def test_latents_alone_are_one_frame(self):
        seeds = list(_mi.iterate_image_seed(f'latents:"{self.latents}"'))
        self.assertEqual(len(seeds), 1)
        self.assertFalse(seeds[0].is_animation_frame)


if __name__ == '__main__':
    unittest.main()
