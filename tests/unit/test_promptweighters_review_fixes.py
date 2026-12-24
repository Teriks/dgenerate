import unittest
from unittest import mock

import diffusers
import torch

from dgenerate.extras.compel.prompt_parser import PromptParser
import dgenerate.pipelinewrapper.enums as _enums
import dgenerate.promptweighters.compelpromptweighter as _compel_pw
import dgenerate.promptweighters.exceptions as _exceptions
import dgenerate.promptweighters.llm4genpromptweighter as _llm4gen_pw


class TestPromptWeighterReviewFixes(unittest.TestCase):
    def test_compel_sdwui_exact_weights_and_break(self):
        parser = PromptParser()

        translated = _compel_pw._translate_sdwui_to_compel('a (cat:1.25) BREAK dog')
        self.assertEqual(translated, '("a (cat)1.25", "dog").and()')
        conj = parser.parse_conjunction(translated)
        self.assertEqual(len(conj.prompts), 2)
        self.assertAlmostEqual(conj.prompts[0].children[1].weight, 1.25, places=4)
        self.assertEqual(conj.prompts[1].children[0].text, 'dog')

        nested = _compel_pw._translate_sdwui_to_compel('(a cat BREAK dog:1.2)')
        self.assertEqual(nested, '("(a cat)1.2", "(dog)1.2").and()')
        conj_nested = parser.parse_conjunction(nested)
        self.assertEqual(len(conj_nested.prompts), 2)
        self.assertAlmostEqual(conj_nested.prompts[0].children[0].weight, 1.2, places=4)
        self.assertAlmostEqual(conj_nested.prompts[1].children[0].weight, 1.2, places=4)

        fine = _compel_pw._translate_sdwui_to_compel('(a:1.05) [b]')
        conj_fine = parser.parse_conjunction(fine)
        self.assertAlmostEqual(conj_fine.prompts[0].children[0].weight, 1.05, places=4)
        self.assertAlmostEqual(conj_fine.prompts[0].children[1].weight, 1 / 1.1, places=3)

        digit_after = _compel_pw._translate_sdwui_to_compel('a (b:1.2)5 c')
        conj_digit = parser.parse_conjunction(digit_after)
        self.assertAlmostEqual(conj_digit.prompts[0].children[1].weight, 1.2, places=4)
        self.assertEqual(conj_digit.prompts[0].children[2].text, '5 c')

        escaped = _compel_pw._translate_sdwui_to_compel(r'a \(b\) c')
        conj_escaped = parser.parse_conjunction(escaped)
        self.assertEqual(conj_escaped.prompts[0].children[0].text, 'a (b) c')
        self.assertAlmostEqual(conj_escaped.prompts[0].children[0].weight, 1.0, places=4)

    def test_compel_flux_second_prompt_goes_to_t5(self):
        weighter = _compel_pw.CompelPromptWeighter(
            loaded_by_name='compel',
            model_type=_enums.ModelType.FLUX,
            dtype=_enums.DataType.FLOAT32,
            device='cpu',
            local_files_only=True,
        )

        class FluxFakePipeline(diffusers.FluxPipeline):
            tokenizer = None
            tokenizer_2 = None

            def __init__(self):
                pass

            def maybe_convert_prompt(self, prompt, tokenizer=None):
                return prompt

            def __call__(self, prompt_embeds=None, negative_prompt_embeds=None):
                pass

        captured = {}

        class _FakeCompelForFlux:
            def __init__(self, pipeline, clip_skip=None):
                pass

            def __call__(self, main_prompt, style_prompt=None,
                         negative_prompt=None, negative_style_prompt=None):
                captured['main_prompt'] = main_prompt
                captured['style_prompt'] = style_prompt
                captured['negative_prompt'] = negative_prompt
                captured['negative_style_prompt'] = negative_style_prompt
                return mock.Mock(
                    embeds=torch.zeros(1, 2, 4),
                    pooled_embeds=torch.zeros(1, 4),
                    negative_embeds=torch.zeros(1, 2, 4),
                    negative_pooled_embeds=torch.zeros(1, 4),
                )

        with mock.patch.object(_compel_pw._compel_c, 'CompelForFlux', _FakeCompelForFlux), \
                mock.patch.object(weighter, 'move_text_encoders'):
            weighter.translate_to_embeds(FluxFakePipeline(), {
                'prompt': 'clip prompt',
                'prompt_2': 't5 prompt',
                'negative_prompt': 'neg clip',
                'negative_prompt_2': 'neg t5',
            })

        self.assertEqual(captured['style_prompt'], 'clip prompt')
        self.assertEqual(captured['main_prompt'], 't5 prompt')
        self.assertEqual(captured['negative_style_prompt'], 'neg clip')
        self.assertEqual(captured['negative_prompt'], 'neg t5')

    def test_llm4gen_rejects_upscaler_x4(self):
        with self.assertRaises(_exceptions.PromptWeightingUnsupported):
            _llm4gen_pw.LLM4GENPromptWeighter(
                loaded_by_name='llm4gen',
                model_type=_enums.ModelType.UPSCALER_X4,
                dtype=_enums.DataType.FLOAT32,
                device='cpu',
                local_files_only=True,
            )


if __name__ == '__main__':
    unittest.main()
