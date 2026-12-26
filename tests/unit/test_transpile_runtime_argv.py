import unittest
from unittest.mock import Mock, patch

from dgenerate.transpile.runtime import Script


class TestTranspileRuntimeArgv(unittest.TestCase):
    def test_run_argv_applies_verbose_and_plugin_modules(self):
        script = Script()
        script.render_loop = Mock()
        entered = {}

        class Options:
            def __enter__(self_inner):
                entered['yes'] = True
                return self_inner

            def __exit__(self_inner, *args):
                return False

        with patch.object(script, 'options', return_value=Options()) as options, \
                patch.object(script, '_refresh_templates'):
            script.run_argv(
                ['stabilityai/sd-turbo', '-v', '--plugin-modules', 'foo.py'])
        options.assert_called_once_with(verbose=True, plugin_module_paths=['foo.py'])
        self.assertTrue(entered.get('yes'))
        script.render_loop.run.assert_called_once()
        parsed = script.render_loop.config
        self.assertTrue(parsed.verbose)
        self.assertEqual(list(parsed.plugin_module_paths), ['foo.py'])
