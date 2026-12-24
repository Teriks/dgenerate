import types
import unittest
import unittest.mock

import huggingface_hub.errors
import numpy

import dgenerate.exceptions as _exceptions
import dgenerate.hfhub as _hfhub
import dgenerate.image as _image
import dgenerate.memoize as _memoize
import dgenerate.messages as _messages
import dgenerate.pipelinewrapper as _pipelinewrapper
import dgenerate.prompt as _prompt
import dgenerate.textprocessing as _textprocessing


class MemoizeExtraIdentitiesTests(unittest.TestCase):
    def test_member_identifies_the_object_without_metadata(self):
        for extra_result in ((), ('second',)):
            with self.subTest(extra_result=extra_result):
                cache = _memoize.ObjectCache('test')
                held = types.SimpleNamespace(member=object())

                class Result(tuple):
                    member = held.member

                value = Result(extra_result) if extra_result else held

                @_memoize.memoize(cache, extra_identities=[lambda v: v.member])
                def create(name):
                    return value

                self.assertIs(create('a'), value)
                self.assertIs(create('a'), value)
                self.assertEqual(cache.get_hash_key(held.member), cache.get_hash_key(value))
                self.assertIsNone(cache.get_metadata(value))
                cache.un_cache(value)
                self.assertEqual(len(cache), 0)


class HfErrorContextTests(unittest.TestCase):
    def test_missing_local_entry_is_translated(self):
        def catch_all(e):
            self.fail('should not be handled as another exception')

        for context, error in (
                (_hfhub.with_hf_errors_as_model_not_found, _exceptions.ModelNotFoundError),
                (_hfhub.with_hf_errors_as_config_not_found, _exceptions.ConfigNotFoundError)):
            for args in ((), (catch_all,)):
                with self.subTest(context=context.__name__, args=args):
                    with self.assertRaises(error), context(*args):
                        raise huggingface_hub.errors.LocalEntryNotFoundError('missing')


class ConceptUriParserBooleanTests(unittest.TestCase):
    def test_true_applies_to_every_argument(self):
        def parse(**kwargs):
            return _textprocessing.ConceptUriParser('test', ['a', 'b'], **kwargs).parse(
                'concept;a="1", 2;b="3"').args

        self.assertEqual(parse(args_lists=True), {'a': ['1', '2'], 'b': '3'})
        self.assertEqual(parse(args_raw=True), {'a': '"1", 2', 'b': '"3"'})

        plain = _textprocessing.ConceptUriParser('test', ['a'], args_lists=False, args_raw=False)
        self.assertEqual(plain.parse('concept;a="1"').args, {'a': '1'})


class DebugLogTests(unittest.TestCase):
    def test_level_is_a_bitfield(self):
        for level, expected in ((_messages.DEBUG, 1),
                                (_messages.DEBUG | _messages.ERROR, 1),
                                (_messages.INFO, 0)):
            with self.subTest(level=level), _messages.silence(), _messages.with_level(level):
                func = unittest.mock.Mock(return_value='text')
                _messages.debug_log(func)
                self.assertEqual(func.call_count, expected)


class CvResizeTests(unittest.TestCase):
    def test_same_size_is_copied(self):
        img = numpy.arange(8 * 16 * 3, dtype=numpy.uint8).reshape((8, 16, 3))
        with unittest.mock.patch.object(_image.cv2, 'resize') as resize:
            result = _image.cv2_resize_image(img, (16, 8))
        resize.assert_not_called()
        self.assertTrue(numpy.array_equal(result, img))
        self.assertIsNot(result, img)


class EmbeddedBooleanTests(unittest.TestCase):
    def test_boolean_argument_is_parsed(self):
        args = _pipelinewrapper.GenerationArguments()
        _prompt.Prompt.parse('<hi-diffusion: True> <vae-tiling: false> text').set_embedded_args_on(args)
        self.assertIs(args.hi_diffusion, True)
        self.assertIs(args.vae_tiling, False)

        with self.assertRaises(_prompt.PromptEmbeddedArgumentError):
            _prompt.Prompt.parse('<hi-diffusion: maybe> text').set_embedded_args_on(args)


if __name__ == '__main__':
    unittest.main()
