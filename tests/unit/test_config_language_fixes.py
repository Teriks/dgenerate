import io
import os
import sys
import tempfile
import unittest
from unittest import mock

import jinja2

import dgenerate.batchprocess as _batchprocess
import dgenerate.batchprocess.configrunnerbuiltins as _builtins
import dgenerate.batchprocess.jinjabalancechecker as _jinjabalancechecker
import dgenerate.eval as _eval
import dgenerate.messages as _messages
import dgenerate.textprocessing as _textprocessing
from dgenerate.prompt import Prompt


class TestShellQuoteRoundTrip(unittest.TestCase):

    def _assert_round_trip(self, value):
        quoted = _textprocessing.shell_quote(value)
        self.assertNotEqual(quoted, value, msg=f'{value!r} should be quoted')
        self.assertEqual(_textprocessing.shell_parse(quoted), [value])

    def test_metacharacters_without_spaces_are_quoted(self):
        for value in (
                '*', '?', '[]', '~', '$HOME', '%PATH%', '-flag',
                'file?.png', 'a[bc]', 'line1\nline2', r'C:\out\\', ''):
            with self.subTest(value=value):
                self._assert_round_trip(value)

    def test_plain_token_is_unchanged(self):
        self.assertEqual(_textprocessing.shell_quote('hello'), 'hello')
        self.assertEqual(_textprocessing.shell_parse('hello'), ['hello'])

    def test_quoted_star_does_not_glob(self):
        quoted = _builtins.quote_prompt('*')
        self.assertEqual(_textprocessing.shell_parse(quoted), ['*'])
        parsed = Prompt.parse(_textprocessing.shell_parse(quoted)[0])
        self.assertEqual(parsed.positive, '*')

    def test_quote_prompt_newline_is_one_token(self):
        quoted = _builtins.quote_prompt('hello\nworld')
        parsed = _textprocessing.shell_parse(quoted)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(Prompt.parse(parsed[0]).positive, 'hello\nworld')

    def test_windows_env_var_with_parentheses(self):
        os.environ['ProgramFiles(x86)'] = 'PF86'
        self.addCleanup(lambda: os.environ.pop('ProgramFiles(x86)', None))
        self.assertEqual(
            _textprocessing.shell_expandvars('%ProgramFiles(x86)%'),
            'PF86')

    def test_format_image_seed_quotes_paths_with_spaces(self):
        uri = _textprocessing.format_image_seed_uri(seed_images='my file.png')
        self.assertEqual(uri, "'my file.png'")


class TestJinjaBalanceChecker(unittest.TestCase):

    def _balanced_after(self, source):
        checker = _jinjabalancechecker.JinjaBalanceChecker(jinja2.Environment())
        for line in source.splitlines(True):
            checker.put_source(line.lstrip())
        return checker.is_balanced()

    def test_multiline_with_raw_and_set_blocks(self):
        self.assertFalse(self._balanced_after('{% with x=1 %}\n'))
        self.assertTrue(self._balanced_after('{% with x=1 %}\n{% endwith %}\n'))
        self.assertFalse(self._balanced_after('{% raw %}\n'))
        self.assertTrue(self._balanced_after('{% raw %}\n{% endraw %}\n'))
        self.assertFalse(self._balanced_after('{% set x %}\n'))
        self.assertTrue(self._balanced_after('{% set x %}\n{% endset %}\n'))
        self.assertTrue(self._balanced_after('{% set x = 1 %}\n'))
        self.assertFalse(self._balanced_after('{% autoescape true %}\n'))
        self.assertTrue(self._balanced_after(
            '{% autoescape true %}\n{% endautoescape %}\n'))
        self.assertFalse(self._balanced_after('{% trans %}\n'))
        self.assertTrue(self._balanced_after('{% trans %}\nhi\n{% endtrans %}\n'))


class TestBatchProcessorLanguage(unittest.TestCase):

    def _processor(self, injected=None):
        seen = []
        processor = _batchprocess.BatchProcessor(
            invoker=lambda args: seen.append(list(args)) or 0,
            name='test',
            version='1.0.0',
            injected_args=injected or [])
        return processor, seen

    def test_injected_path_with_spaces_stays_one_argument(self):
        processor, seen = self._processor(
            injected=['--output-path', r'C:\Users\Eric\My Documents\out'])
        processor.run_string('model --prompts hello')
        self.assertEqual(
            seen[0][-2:],
            ['--output-path', r'C:\Users\Eric\My Documents\out'])

    def test_quoted_set_backslash_continuation_joins_lines(self):
        processor, seen = self._processor()
        processor.run_string(
            '\\set my_prompt "my very very very very very very very \\\n'
            '                very very very very very very very very \\\n'
            '                long long long long long prompt"\n')
        self.assertEqual(
            processor.template_variables['my_prompt'],
            '"my very very very very very very very '
            'very very very very very very very very '
            'long long long long long prompt"')
        self.assertNotIn('\n', processor.template_variables['my_prompt'])
        self.assertNotIn('\\', processor.template_variables['my_prompt'])

    def test_windows_directory_uses_forward_slash(self):
        processor, seen = self._processor()
        processor.run_string('--output-path C:/Users/Eric/out/\nprint next')
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0], ['--output-path', 'C:/Users/Eric/out/'])
        self.assertEqual(seen[1], ['print', 'next'])
        self.assertEqual(
            _textprocessing.shell_parse('--output-path C:\\Users\\Eric\\out\\ --seeds 1'),
            ['--output-path', 'C:\\Users\\Eric\\out\\', '--seeds', '1'])

    def test_quoted_trailing_backslash_keeps_closing_quote(self):
        quoted = _textprocessing.shell_quote('C:\\out\\', double=True)
        self.assertEqual(_textprocessing.shell_parse(quoted), ['C:\\out\\'])

    def test_setfoo_does_not_run_set(self):
        processor, seen = self._processor()
        with self.assertRaises(_batchprocess.BatchProcessError):
            processor.run_string('\\setfoo name value')
        self.assertNotIn('name', processor.template_variables)

    def test_quoted_newline_does_not_split_invocation(self):
        processor, seen = self._processor()
        processor.template_functions['quote_prompt'] = _builtins.quote_prompt
        processor.template_variables['caption'] = 'hello\nworld'
        processor.run_string('--prompts {{ quote_prompt(caption) }}')
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0][1], 'hello\nworld')

    def test_missing_variable_fails_when_rendered(self):
        processor, seen = self._processor()
        with self.assertRaises(_batchprocess.BatchProcessError):
            processor.run_string('--output-path {{ missing_output }}')
        self.assertEqual(seen, [])

    def test_optional_undefined_flag_can_be_tested(self):
        processor, seen = self._processor()
        processor.run_string(
            '{% if quantizer %}--quantizer {{ quantizer }}{% endif %}\n'
            'model --prompts hello')
        self.assertEqual(seen[0], ['model', '--prompts', 'hello'])

    def test_multiline_with_block_runs(self):
        processor, seen = self._processor()
        processor.run_string(
            '{% with prompt="hello" %}\n'
            'model --prompts {{ prompt }}\n'
            '{% endwith %}\n')
        self.assertEqual(seen[0], ['model', '--prompts', 'hello'])

    def test_setp_rejects_getattr(self):
        processor, seen = self._processor()
        with self.assertRaises(_batchprocess.BatchProcessError):
            processor.run_string('\\setp x getattr("", "upper")')

    def test_jinja_comments_are_not_tail_comments(self):
        self.assertEqual(
            _textprocessing.remove_tail_comments('{# hello #}'),
            (True, '{# hello #}'))
        self.assertEqual(
            _textprocessing.remove_tail_comments('model --prompts hello {# hello #}'),
            (True, 'model --prompts hello {# hello #}'))
        self.assertEqual(
            _textprocessing.remove_tail_comments('foo {# a #} # tail'),
            (True, 'foo {# a #}'))
        processor, seen = self._processor()
        processor.run_string('{# hello #}\nmodel --prompts hi\n')
        self.assertEqual(seen, [['model', '--prompts', 'hi']])
        processor, seen = self._processor()
        processor.run_string('model --prompts hi {# hello #}\n')
        self.assertEqual(seen, [['model', '--prompts', 'hi']])

    def test_multiline_quoted_string_then_flags(self):
        processor, seen = self._processor()
        processor.run_string(
            'some-model --prompts "hello\n'
            'world"\n'
            '--seeds 1\n'
            '--output-path out\n')
        self.assertEqual(
            seen,
            [['some-model', '--prompts', 'hello\nworld', '--seeds', '1',
              '--output-path', 'out']])

    def test_trailing_backslash_continues_the_next_line(self):
        processor, seen = self._processor()
        processor.run_string('--output-path out\\\nprint next')
        self.assertEqual(seen, [['--output-path', 'outprint', 'next']])

        processor, seen = self._processor()
        processor.run_string('--output-path out/\nprint next')
        self.assertEqual(seen, [['--output-path', 'out/'], ['print', 'next']])

    def test_trailing_empty_quoted_argument_is_kept(self):
        self.assertEqual(_textprocessing.shell_parse("--foo ''"), ['--foo', ''])
        self.assertEqual(_textprocessing.shell_parse('--foo ""'), ['--foo', ''])
        self.assertEqual(
            _textprocessing.shell_parse("--foo '' ''"),
            ['--foo', '', ''])

    def test_missing_name_fails_for_length_or_and_iteration(self):
        processor, seen = self._processor()
        with self.assertRaises(_batchprocess.BatchProcessError):
            processor.run_string('{{ missing|length }}')
        with self.assertRaises(_batchprocess.BatchProcessError):
            processor.run_string('{% if missing or true %}ok{% endif %}')
        with self.assertRaises(_batchprocess.BatchProcessError):
            processor.run_string('{% for x in missing %}{{ x }}{% endfor %}')
        processor.run_string('{% if missing %}no{% else %}yes{% endif %}')
        self.assertEqual(seen[-1], ['yes'])

    def test_trailing_backslash_token_still_processes_escapes(self):
        self.assertEqual(
            _textprocessing.shell_parse('foo\\\\bar\\'),
            ['foo\\bar\\'])
        self.assertEqual(
            _textprocessing.shell_parse('--output-path C:\\Users\\Eric\\out\\ --seeds 1'),
            ['--output-path', 'C:\\Users\\Eric\\out\\', '--seeds', '1'])

    def test_print_and_echo_redact_secrets(self):
        previous = os.environ.get('HF_TOKEN')
        os.environ['HF_TOKEN'] = 'logged_hf_token_value'
        buffer = io.StringIO()
        previous_file = _messages.get_message_file()
        try:
            _messages.set_message_file(buffer)
            processor, seen = self._processor()
            processor.run_string(
                '\\print logged_hf_token_value\n'
                '\\echo logged_hf_token_value\n')
            self.assertEqual(buffer.getvalue(), '***\n***\n')
        finally:
            _messages.set_message_file(previous_file)
            if previous is None:
                os.environ.pop('HF_TOKEN', None)
            else:
                os.environ['HF_TOKEN'] = previous


class TestConfigRunnerDirectives(unittest.TestCase):

    def _runner(self):
        return _batchprocess.ConfigRunner(injected_args=[])

    def test_gen_seeds_rejects_reserved_name_and_non_positive_count(self):
        runner = self._runner()
        with self.assertRaises(_batchprocess.BatchProcessError):
            runner.run_string('\\gen_seeds injected_args 2')
        with self.assertRaises(_batchprocess.BatchProcessError):
            runner.run_string('\\gen_seeds seeds 0')
        with self.assertRaises(_batchprocess.BatchProcessError):
            _builtins.gen_seeds(-1)

    def test_ls_missing_path_fails(self):
        with self.assertRaises(_batchprocess.BatchProcessError):
            self._runner().run_string('\\ls does-not-exist-xyz')

    def test_download_failure_is_reported_once(self):
        runner = self._runner()
        with mock.patch.object(
                _builtins, 'download',
                side_effect=_batchprocess.BatchProcessError('Failed to download "x"')):
            with self.assertRaises(_batchprocess.BatchProcessError) as raised:
                runner.run_string('\\download dest http://example.invalid/file')
        self.assertIn('Failed to download "x"', str(raised.exception))
        self.assertNotIn('error return code', str(raised.exception))

    def test_exec_pipeline_fails_when_an_earlier_stage_fails(self):
        python = sys.executable.replace('\\', '/')
        runner = self._runner()
        with self.assertRaises(_batchprocess.BatchProcessError):
            runner.run_string(
                f'\\exec "{python}" -c "raise SystemExit(7)" | '
                f'"{python}" -c "raise SystemExit(0)"')

    def test_last_empty_list_raises_batch_process_error(self):
        with self.assertRaises(_batchprocess.BatchProcessError):
            _builtins.last([])

    def test_frange_rejects_zero_and_wrong_sign(self):
        with self.assertRaises(_batchprocess.BatchProcessError):
            list(_builtins.frange(0, 1, 0))
        with self.assertRaises(_batchprocess.BatchProcessError):
            list(_builtins.frange(0, 1, -0.1))

    def test_safe_builtins_omit_getattr_type_and_object(self):
        builtins = _eval.safe_builtins()
        self.assertNotIn('getattr', builtins)
        self.assertNotIn('type', builtins)
        self.assertNotIn('object', builtins)

    def test_prompt_upscale_setp_rejects_reserved_name(self):
        runner = self._runner()
        with self.assertRaises(_batchprocess.BatchProcessError):
            runner.run_string('\\prompt_upscale --setp injected_args --prompts hello')

    def test_prompt_upscale_setp_does_not_publish_on_failure(self):
        runner = self._runner()

        class _FailingUpscale:
            def __init__(self, output_list):
                self.output_list = output_list

            def __call__(self):
                self.output_list.append('should-not-publish')
                return 1

        def _load(name, **kwargs):
            return _FailingUpscale(kwargs.get('output_list', []))

        with mock.patch(
                'dgenerate.batchprocess.prompt_upscale_directive._subcommandloader.SubCommandLoader.load',
                side_effect=_load):
            with self.assertRaises(_batchprocess.BatchProcessError):
                runner.run_string('\\prompt_upscale --setp upscaled --prompts hello')
        self.assertNotIn('upscaled', runner.template_variables)


if __name__ == '__main__':
    unittest.main()
