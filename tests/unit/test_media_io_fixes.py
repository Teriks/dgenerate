import io
import os
import shutil
import subprocess
import tempfile
import unittest

import av
import numpy
import PIL.Image

import dgenerate.files as _files
import dgenerate.mediainput as _mi
import dgenerate.mediaoutput as _mo


class MediaIoFixTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls._temp_dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._temp_dir.cleanup)
        cls.directory = cls._temp_dir.name

    def _path(self, name):
        return os.path.join(self.directory, name)

    def test_webp_duration_is_read_after_the_first_frame_loads(self):
        path = self._path('clip.webp')
        frames = [PIL.Image.new('RGB', (8, 8), (i * 40, 0, 0)) for i in range(4)]
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=42, loop=0)
        with _mi.AnimatedImageReader(path, path) as reader:
            self.assertEqual(reader.frame_duration, 42.0)
            self.assertAlmostEqual(reader.fps, 1000 / 42)
            self.assertNotAlmostEqual(reader.fps, 10.0)
            self.assertEqual(len(list(reader)), 4)

    def test_gif_path_can_be_read_frame_by_frame(self):
        path = self._path('clip.gif')
        frames = [PIL.Image.new('RGB', (8, 8), (i * 40, 0, 0)) for i in range(4)]
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=50, loop=0)
        with _mi.AnimatedImageReader(path, path) as reader:
            loaded = list(reader)
        self.assertEqual(len(loaded), 4)
        self.assertTrue(all(frame.size == (8, 8) for frame in loaded))

    def test_apng_named_png_is_read_as_animation(self):
        path = self._path('anim.png')
        frames = [PIL.Image.new('RGB', (8, 8), (i * 40, 0, 0)) for i in range(4)]
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=50, loop=0)
        loaded, fps = _mi.load_rgb_frames(path)
        self.assertEqual(len(loaded), 4)
        self.assertIsNotNone(fps)
        mime, stream = _mi.fetch_media_data_stream(path)
        try:
            with _mi.create_animation_reader(mime, path, stream) as reader:
                self.assertEqual(reader.total_frames, 4)
        finally:
            stream.close()

    def test_gif_writer_does_not_speed_24_fps_to_25(self):
        path = self._path('out.gif')
        frames = [PIL.Image.new('RGB', (8, 8), (i * 8, 0, 0)) for i in range(24)]
        writer = _mo.create_animation_writer('gif', path, 24)
        for frame in frames:
            writer.write(frame)
        writer.end()
        image = PIL.Image.open(path)
        durations = []
        try:
            for index in range(image.n_frames):
                image.seek(index)
                image.load()
                durations.append(image.info.get('duration', 0))
        finally:
            image.close()
        total = sum(durations)
        self.assertEqual(len(durations), 24)
        self.assertGreaterEqual(total, 960)
        self.assertLessEqual(total, 1040)
        self.assertNotEqual(set(durations), {40})

    def test_video_reader_orients_rotated_frames(self):
        if shutil.which('ffmpeg') is None:
            self.skipTest('ffmpeg is required to write a rotated clip')
        source = self._path('plain.mp4')
        writer = _mo.VideoWriter(source, 8)
        frame = PIL.Image.new('RGB', (64, 32), 'blue')
        for x in range(32):
            for y in range(32):
                frame.putpixel((x, y), (255, 0, 0))
        writer.write(frame)
        writer.write(frame)
        writer.end()
        rotated = self._path('rotated.mp4')
        subprocess.check_output(
            ['ffmpeg', '-y', '-display_rotation', '90', '-i', source, '-c', 'copy', rotated],
            stderr=subprocess.STDOUT)
        with _mi.VideoReader(rotated, rotated) as reader:
            self.assertEqual((reader.width, reader.height), (32, 64))
            first = next(reader)
            self.assertEqual(first.size, (32, 64))

    def test_video_reader_rejects_a_file_with_no_video_stream(self):
        path = self._path('audio.mp4')
        container = av.open(path, 'w')
        stream = container.add_stream('aac', rate=44100)
        audio = av.AudioFrame.from_ndarray(
            numpy.zeros((1, 1024), dtype=numpy.float32), format='fltp', layout='mono')
        audio.sample_rate = 44100
        for packet in stream.encode(audio):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
        container.close()
        with self.assertRaises(_mi.MediaIdentificationError):
            _mi.VideoReader(path, path)

    def test_odd_mp4_frames_are_aligned(self):
        path = self._path('odd.mp4')
        writer = _mo.VideoWriter(path, 8)
        writer.write(PIL.Image.new('RGB', (15, 17), 'red'))
        writer.end()
        container = av.open(path)
        try:
            stream = container.streams.video[0]
            self.assertEqual(stream.width % 2, 0)
            self.assertEqual(stream.height % 2, 0)
        finally:
            container.close()

    def test_gif_reader_averages_mixed_frame_delays(self):
        path = self._path('mixed.gif')
        frames = [PIL.Image.new('RGB', (8, 8), (i * 8, 0, 0)) for i in range(24)]
        writer = _mo.create_animation_writer('gif', path, 24)
        for frame in frames:
            writer.write(frame)
        writer.end()
        with _mi.AnimatedImageReader(path, path) as reader:
            self.assertAlmostEqual(reader.fps, 24.0, delta=0.6)
            self.assertNotAlmostEqual(reader.fps, 25.0, delta=0.2)
            self.assertEqual(len(list(reader)), 24)

    def test_cancelled_mp4_write_does_not_leave_a_partial_file(self):
        path = self._path('cancel.mp4')
        with self.assertRaises(RuntimeError):
            with _mo.VideoWriter(path, 8) as writer:
                writer.write(PIL.Image.new('RGB', (16, 16), 'red'))
                raise RuntimeError('cancelled')
        self.assertFalse(os.path.isfile(path))

    def test_cancelled_gif_write_does_not_leave_a_partial_file(self):
        path = self._path('cancel.gif')
        with open(path, 'wb') as handle:
            handle.write(b'partial')
        with self.assertRaises(RuntimeError):
            with _mo.AnimatedImageWriter(path, 40) as writer:
                writer.write(PIL.Image.new('RGB', (8, 8), 'blue'))
                raise RuntimeError('cancelled')
        self.assertFalse(os.path.isfile(path))

    def test_terminal_line_reader_survives_trailing_cr_at_eof(self):
        reader = _files.TerminalLineReader(io.BytesIO(b'progress\r'))
        self.assertEqual(reader.readline(), b'progress\r')
        self.assertEqual(reader.readline(), b'')
        self.assertEqual(reader.readline(), b'')


if __name__ == '__main__':
    unittest.main()
