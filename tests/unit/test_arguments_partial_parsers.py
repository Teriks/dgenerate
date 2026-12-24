import unittest

import dgenerate.arguments as _arguments
import dgenerate.invoker as _invoker
import dgenerate.messages as _messages


class ParseVerboseTests(unittest.TestCase):
    def test_every_option_starting_with_v_survives(self):
        options = [o for o in _arguments._all_valid_options
                   if o.startswith('-v') and o != '-v']
        self.assertIn('-var', options)
        for option in options:
            with self.subTest(option=option):
                args = ['model', option, 'value']
                self.assertEqual(_arguments.parse_verbose(args), (False, args))
                self.assertEqual(_arguments.parse_verbose([*args, '-v']), (True, args))

    def test_accepted_forms(self):
        for form in ('-v', '--verbose', '-vv'):
            with self.subTest(form=form):
                self.assertEqual(_arguments.parse_verbose(['a', form, 'b']), (True, ['a', 'b']))

    def test_tokens_after_double_dash_are_kept(self):
        self.assertEqual(_arguments.parse_verbose(['a', '--', '-v']), (False, ['a', '--', '-v']))


class ParseDeviceTests(unittest.TestCase):
    def test_other_options_starting_with_d_survive(self):
        options = [o for o in _arguments._all_valid_options
                   if o.startswith('-d') and o != '-d']
        self.assertIn('-dci', options)
        for option in options:
            with self.subTest(option=option):
                args = ['model', option, 'value']
                self.assertEqual(_arguments.parse_device(args), (None, args))
                self.assertEqual(_arguments.parse_device([*args, '-d', 'cpu']), ('cpu', args))

    def test_accepted_forms(self):
        for form in (['-d', 'cpu'], ['-dcpu'], ['--device', 'cpu'], ['--device=cpu']):
            with self.subTest(form=form):
                self.assertEqual(_arguments.parse_device(['a', *form, 'b']), ('cpu', ['a', 'b']))


class SubCommandVerboseTests(unittest.TestCase):
    @staticmethod
    def _load(name, args, verbose=True):
        return _invoker._load_sub_command(
            uri=name, plugin_module_paths=None, args=args, verbose=verbose, local_files_only=False)

    def test_defined_option_is_returned_to_the_sub_command(self):
        for name in ('assistant', 'to-diffusers', 'auto1111-metadata'):
            with self.subTest(name=name):
                self.assertEqual(list(self._load(name, ['x', '--', 'y']).args), ['-v', 'x', '--', 'y'])
                self.assertEqual(list(self._load(name, ['x'], verbose=False).args), ['x'])

    def test_other_sub_commands_do_not_receive_it(self):
        for name in ('civitai-links', 'quantize', 'transpile', 'prompt-upscale', 'image-process', 'kernel-warmup'):
            with self.subTest(name=name):
                self.assertEqual(list(self._load(name, ['x']).args), ['x'])

    def test_invoker_still_raises_the_message_level(self):
        seen = []

        def load(**kwargs):
            def run():
                seen.append((_messages.LEVEL, kwargs['args'], kwargs['verbose']))
                return 0

            return run

        original = _invoker._load_sub_command
        _invoker._load_sub_command = load
        try:
            code = _invoker.invoke_dgenerate(['--sub-command', 'quantize', 'm', '-var', 'fp16', '-v'])
        finally:
            _invoker._load_sub_command = original
        self.assertEqual(code, 0)
        self.assertEqual(seen, [(_messages.DEBUG, ['m', '-var', 'fp16'], True)])


if __name__ == '__main__':
    unittest.main()
