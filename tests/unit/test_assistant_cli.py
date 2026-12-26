import os
import unittest
from unittest import mock

from dgenerate.assistant.cli import deep_check


class TestAssistantDeepCheck(unittest.TestCase):

    def test_offline_sets_hf_hub_offline_in_the_subprocess(self):
        captured = {}

        def run(command, cwd=None, env=None, capture_output=None, text=None, timeout=None):
            captured['env'] = env
            result = mock.Mock()
            result.returncode = 0
            result.stdout = '{"ok": true, "errors": [], "warnings": [], "invocations": 1}\n'
            result.stderr = ''
            return result

        with mock.patch('dgenerate.assistant.cli.subprocess.run', side_effect=run):
            report = deep_check('stabilityai/stable-diffusion-xl-base-1.0\n', os.getcwd(), offline=True)
        self.assertTrue(report['ok'], report)
        self.assertEqual(captured['env'].get('HF_HUB_OFFLINE'), '1')

    def test_submit_does_not_skip_deep_check(self):
        import inspect
        from dgenerate.assistant import cli
        source = inspect.getsource(cli.main)
        self.assertNotIn('config_was_submitted', source)
        self.assertIn('deep_check(config, run_dir, offline=args.offline)', source)


if __name__ == '__main__':
    unittest.main()
