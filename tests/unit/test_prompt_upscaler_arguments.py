import json
import os
import pathlib
import tempfile
import types
import unittest
from unittest.mock import patch

import dgenerate.promptupscalers as _promptupscalers
import dgenerate.promptupscalers.attentionpromptupscaler as _attention
import dgenerate.promptupscalers.llmupscalermixin as _llmupscalermixin
import dgenerate.promptupscalers.translatepromptupscaler as _translate
from dgenerate.prompt import Prompt
from dgenerate.promptupscalers import PromptUpscalerArgumentError


class TestAttentionUpscaler(unittest.TestCase):

    @staticmethod
    def _load(uri):
        names = []

        def load_spacy_model(name, **kwargs):
            names.append(name)
            return lambda text: types.SimpleNamespace(noun_chunks=text.split(', '))

        with patch.object(_attention._spacycache, 'load_spacy_model', load_spacy_model):
            upscaler = _promptupscalers.create_prompt_upscaler(uri)
        return upscaler, names[0]

    def test_float_range(self):
        upscaler, _ = self._load('attention;min=0.5;max=0.5')
        self.assertEqual(upscaler.upscale(Prompt('horse'))[0].positive, '(horse:0.5)')

    def test_seed_fixes_the_chunk(self):
        prompt = Prompt(', '.join(f'thing{i}x' for i in range(50)))
        first, second = (
            [upscaler.upscale(prompt)[0].positive for _ in range(5)]
            for upscaler, _ in (self._load('attention;seed=1') for _ in range(2)))
        self.assertEqual(first, second)
        self.assertGreater(len(set(first)), 1)

    def test_model_names(self):
        for lang, name in (('en', 'en_core_web_sm'), ('DE', 'de_core_news_sm'), ('es', 'es_core_news_sm'),
                           ('fr', 'fr_core_news_sm'), ('it', 'it_core_news_sm'), ('nl', 'nl_core_news_sm'),
                           ('pt', 'pt_core_news_sm')):
            with self.subTest(lang=lang):
                self.assertEqual(self._load(f'attention;lang={lang}')[1], name)

    def test_languages_have_noun_chunk_rules(self):
        import spacy
        for lang in _attention.AttentionUpscaler.OPTION_ARGS['lang']:
            with self.subTest(lang=lang):
                self.assertIsNotNone(spacy.blank(lang).vocab.get_noun_chunks)

    def test_languages_without_noun_chunk_rules(self):
        for lang in ('ru', 'zh'):
            with self.subTest(lang=lang), self.assertRaises(PromptUpscalerArgumentError):
                self._load(f'attention;lang={lang}')


class TestTranslateUpscaler(unittest.TestCase):

    @staticmethod
    def _translator(sizes):
        def translate(texts):
            sizes.append(len(texts))
            return [text.upper() for text in texts]

        return types.SimpleNamespace(translate=translate)

    def _upscale(self, arguments):
        sizes = []
        translator = self._translator(sizes)
        with patch.object(_translate.TranslatePromptUpscaler, 'load_object_cached',
                          lambda self, *args, **kwargs: translator):
            prompts = _promptupscalers.upscale_prompts(
                [Prompt('a'), Prompt('b'), Prompt('c')], f'translate;input=de;{arguments}')
        self.assertEqual([p.positive for p in prompts], ['A', 'B', 'C'])
        return sizes

    def test_batch(self):
        self.assertEqual(self._upscale('batch=True'), [3])
        self.assertEqual(self._upscale('batch=False'), [1, 1, 1])

    def test_max_batch(self):
        self.assertEqual(self._upscale('max-batch=2'), [2, 1])
        self.assertEqual(self._upscale('max-batch=None'), [3])


class TestDynamicPromptsVariations(unittest.TestCase):

    @staticmethod
    def _upscale(uri, positive='{a|b|c|d} horse', negative='{e|f|g|h} dog'):
        return _promptupscalers.upscale_prompts([Prompt(positive, negative)], uri)

    def test_random_variation_count(self):
        for part in ('both', 'positive', 'negative'):
            with self.subTest(part=part):
                self.assertEqual(len(self._upscale(
                    f'dynamicprompts;random=True;variations=3;part={part}')), 3)

    def test_random_without_negative(self):
        self.assertEqual(len(self._upscale('dynamicprompts;random=True;variations=3', negative=None)), 3)

    def test_combinatorial_is_a_product(self):
        self.assertEqual(len(self._upscale('dynamicprompts')), 16)


class _Upscaler(_llmupscalermixin.LLMPromptUpscalerMixin, _promptupscalers.PromptUpscaler):
    NAMES = ['test-llm']

    def __init__(self, outputs=(), **kwargs):
        arguments = dict(part='both', block_regex=None, max_attempts=1, cleanup_mode='other', cleanup_config=None)
        super().__init__(loaded_by_name='test-llm', **{**arguments, **kwargs})
        self._outputs = list(outputs)

    def _generate_prompts(self, orig_prompts):
        return [self._outputs.pop(0) for _ in orig_prompts]

    def upscale(self, prompt):
        return self._process_prompts([prompt])


class TestBlockRegex(unittest.TestCase):

    def _upscale(self, outputs, max_attempts):
        upscaler = _Upscaler(outputs, block_regex='BAD', max_attempts=max_attempts)
        with patch.object(_llmupscalermixin._messages, 'warning') as warning:
            result = upscaler.upscale(Prompt('a'))[0].positive
        return result, warning.called

    def test_blocked_prompt_is_generated_again(self):
        self.assertEqual(self._upscale(['bad', 'bad', 'good'], 5), ('good', False))

    def test_no_warning_when_the_last_attempt_succeeds(self):
        self.assertEqual(self._upscale(['bad', 'good'], 1), ('good', False))

    def test_warning_when_every_attempt_is_blocked(self):
        self.assertEqual(self._upscale(['bad', 'bad'], 1), ('bad', True))


class TestCleanupConfigFunction(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        root = pathlib.Path(directory.name).resolve()
        (root / 'config').mkdir()
        (root / 'work').mkdir()
        self.config = root / 'config' / 'cleanup.json'
        self.module = root / 'config' / 'cleanup.py'
        self.module.write_text('def upper(text):\n    return text.upper()\n', encoding='utf-8')
        os.chdir(root / 'work')

    def _write(self, module):
        self.config.write_text(json.dumps([{'function': f'{module}:upper'}]), encoding='utf-8')

    def test_relative_to_the_config_file(self):
        self._write('cleanup.py')
        upscaler = _Upscaler(cleanup_config=str(self.config))
        self.assertEqual(upscaler._execute_custom_cleanup_operations('abc'), 'ABC')

    def test_absolute_path(self):
        self._write(self.module)
        upscaler = _Upscaler(cleanup_config=str(self.config))
        self.assertEqual(upscaler._execute_custom_cleanup_operations('abc'), 'ABC')

    def test_file_only_in_the_current_directory(self):
        pathlib.Path('other.py').write_text('def upper(text):\n    return text\n', encoding='utf-8')
        self._write('other.py')
        with self.assertRaises(PromptUpscalerArgumentError):
            _Upscaler(cleanup_config=str(self.config))


if __name__ == '__main__':
    unittest.main()
