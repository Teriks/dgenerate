import os
import pathlib
import tempfile
import unittest
from unittest.mock import patch

import PIL.Image

import dgenerate.image_process as _image_process
import dgenerate.image_process.renderloop as _renderloop
import dgenerate.mediainput as _mediainput


class TestImageProcessOutputs(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        self.directory = pathlib.Path(directory.name).resolve()
        os.chdir(self.directory)

    @staticmethod
    def _image(path):
        PIL.Image.new('RGB', (16, 16), (255, 0, 0)).save(path)

    @staticmethod
    def _animation(path):
        frames = [PIL.Image.new('RGB', (16, 16), (i * 80, 0, 0)) for i in range(3)]
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=100)

    def _files(self):
        return sorted(p.relative_to(self.directory).as_posix()
                      for p in self.directory.rglob('*') if p.is_file())

    def test_one_new_directory_per_input(self):
        self._image('a.png')
        self._image('b.png')
        _image_process.invoke_image_process(['a.png', 'b.png', '-o', 'd1/', 'd2/'], throw=True)
        self.assertEqual(self._files(), [
            'a.png', 'b.png', 'd1/a_processed_1.png', 'd2/b_processed_2.png'])

    def test_de_duplicated_animation_path_is_reported(self):
        self._animation('in.gif')
        for expected in ('out.gif', 'out_duplicate_1.gif'):
            render_loop = _renderloop.ImageProcessRenderLoop()
            events = list(_image_process.invoke_image_process_events(
                ['in.gif', '-o', 'out.gif', '--no-frames'], render_loop=render_loop, throw=True))
            finished = [e.path for e in events if isinstance(e, _renderloop.AnimationFileFinishedEvent)]
            self.assertEqual(finished, [expected])
            self.assertEqual([pathlib.Path(p) for p in render_loop.written_animations],
                             [self.directory / expected])

    def test_no_animation_file_leaves_only_frames(self):
        self._animation('in.gif')
        _image_process.invoke_image_process(
            ['in.gif', '-o', 'out.gif', '--no-animation-file'], throw=True)
        self.assertEqual(self._files(), [
            'in.gif', 'out_frame_1.png', 'out_frame_2.png', 'out_frame_3.png'])

    def test_url_without_output(self):
        self._image('source.png')
        source = pathlib.Path('source.png').read_bytes()

        def fetch(path, **kwargs):
            import io
            return 'image/png', io.BytesIO(source)

        url = 'https://example.com/images/horse.png?size=1'
        with patch.object(_mediainput, 'request_mimetype', lambda path, **kwargs: 'image/png'), \
                patch.object(_mediainput, 'fetch_media_data_stream', fetch):
            for _ in range(2):
                _image_process.invoke_image_process([url, '--output-overwrite'], throw=True)
        self.assertEqual(self._files(), ['horse_processed_1.png', 'source.png'])

    def test_local_file_is_overwritten_in_place(self):
        self._image('a.png')
        _image_process.invoke_image_process(['a.png', '--resize', '8', '-ox'], throw=True)
        self.assertEqual(self._files(), ['a.png'])
        with PIL.Image.open('a.png') as image:
            self.assertEqual(image.size, (8, 8))


class TestImageProcessConfigErrors(unittest.TestCase):

    def test_frame_slice_error_from_the_command_line(self):
        with self.assertRaises(_image_process.ImageProcessUsageError) as error:
            _image_process.parse_args(
                ['a.gif', '--frame-start', '5', '--frame-end', '2'], log_error=False)
        self.assertIn('--frame-start', str(error.exception))

    def test_frame_format_rejects_tensor_names(self):
        with self.assertRaises(_image_process.ImageProcessUsageError) as error:
            _image_process.parse_args(
                ['a.gif', '--frame-format', 'pt'], log_error=False)
        self.assertIn('png', str(error.exception))

    def test_frame_slice_error_from_the_library(self):
        config = _image_process.ImageProcessRenderLoopConfig()
        config.frame_start = 5
        config.frame_end = 2
        with self.assertRaises(_image_process.ImageProcessRenderLoopConfigError):
            config.check()


if __name__ == '__main__':
    unittest.main()
