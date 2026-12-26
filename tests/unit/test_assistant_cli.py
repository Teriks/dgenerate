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

    def test_deep_check_resolves_inputs_in_run_dir(self):
        import tempfile
        from pathlib import Path

        run = tempfile.mkdtemp()
        Path(run, 'photo.png').write_bytes(
            b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01'
            b'\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0'
            b'\x00\x00\x00\x03\x00\x01\x00\x05\xfe\xd4\xef\x00\x00\x00\x00IEND\xaeB`\x82')
        config = (
            '#! /usr/bin/env dgenerate --file\n'
            '#! dgenerate 6.0.0\n\n'
            'stabilityai/stable-diffusion-xl-base-1.0\n'
            '--model-type sdxl --image-seeds photo.png --prompts "a fox"\n'
        )
        report = deep_check(config, run)
        self.assertTrue(report['ok'], report)
        self.assertFalse(
            any('photo.png' in (entry.get('message') or '') for entry in report.get('warnings') or []),
            report)

    def test_deep_check_redacts_tokens_from_the_report(self):
        previous = os.environ.get('HF_TOKEN')
        os.environ['HF_TOKEN'] = 'hf_secret_token_ABC123XYZ'
        try:
            report = deep_check(
                '#! /usr/bin/env dgenerate --file\n'
                '#! dgenerate 6.0.0\n\n'
                '\\set token %HF_TOKEN%\n'
                '{{ token }}\n'
                '--model-type flux --prompts "a fox"\n',
                os.getcwd())
        finally:
            if previous is None:
                os.environ.pop('HF_TOKEN', None)
            else:
                os.environ['HF_TOKEN'] = previous
        self.assertNotIn('hf_secret_token_ABC123XYZ', str(report))


if __name__ == '__main__':
    unittest.main()
