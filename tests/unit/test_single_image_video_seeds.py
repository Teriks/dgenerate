import unittest

import PIL.Image

import dgenerate.mediainput as _mediainput
import dgenerate.pipelinewrapper as _pipelinewrapper
import dgenerate.pipelinewrapper.videopipelines.single_image_video as _single_image_video


class TestSingleImageVideoSeeds(unittest.TestCase):

    def test_classifier_rejects_standalone_end_control_and_reference(self):
        for model_type in (
                _pipelinewrapper.ModelType.HUNYUAN_VIDEO_15,
                _pipelinewrapper.ModelType.MOTIF_VIDEO,
                _pipelinewrapper.ModelType.KANDINSKY5_VIDEO,
                _pipelinewrapper.ModelType.KANDINSKY6_VIDEO):
            for uri in ('last-frame=examples/media/earth.jpg',
                        'control=examples/media/earth.jpg',
                        'reference=examples/media/earth.jpg'):
                parsed = _mediainput.parse_image_seed_uri(uri)
                with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError):
                    _single_image_video._classify_single_image_video_seed(model_type, parsed)

    def test_call_rejects_video_and_other_unread_media(self):
        class Wrapper:
            model_type = _pipelinewrapper.ModelType.HUNYUAN_VIDEO_15

        frame = PIL.Image.new('RGB', (16, 16))
        for attr in ('video_frames', 'end_images', 'end_video_frames',
                     'reference_video_frames', 'vace_reference_images', 'mask_video_frames'):
            args = _pipelinewrapper.GenerationArguments()
            setattr(args, attr, [frame, frame])
            with self.assertRaises(_pipelinewrapper.UnsupportedPipelineConfigError):
                _single_image_video._call_single_image_video(Wrapper(), args)


if __name__ == '__main__':
    unittest.main()
