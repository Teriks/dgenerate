import os
import shlex
import sys
import tempfile
import time
import unittest

import dgenerate.batchprocess as _batchprocess

_LINES = 2000


class TestExecRedirection(unittest.TestCase):

    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.directory = temp_dir.name.replace('\\', '/')

        self.script = f'{self.directory}/script.py'
        with open(self.script, 'w') as file:
            file.write(
                'import sys\n'
                f'for _ in range({_LINES}):\n'
                '    sys.stdout.write("OUT\\n")\n'
                '    sys.stderr.write("ERR\\n")\n')

    def _exec(self, redirects):
        """Run the script, and return the OUT and ERR line counts in each file."""
        paths = {name: f'{self.directory}/{name}' for name in ('a', 'b')}
        redirects = ' '.join(
            shlex.quote(paths[token]) if token in paths else token for token in redirects.split())
        python = sys.executable.replace('\\', '/')

        runner = _batchprocess.ConfigRunner(injected_args=[])
        runner.run_string(
            f'\\exec {shlex.quote(python)} {shlex.quote(self.script)} {redirects}')

        result = {}
        for name, path in paths.items():
            if os.path.exists(path):
                with open(path, 'rb') as file:
                    content = file.read()
                result[name] = (content.count(b'OUT'), content.count(b'ERR'))
        return result

    def test_separate_files(self):
        for redirects in ('> a 2> b', '1> a 2> b', '2> b > a', '2> b 1> a'):
            with self.subTest(redirects=redirects):
                self.assertEqual(self._exec(redirects), {'a': (_LINES, 0), 'b': (0, _LINES)})

    def test_append_to_separate_files(self):
        self._exec('> a 2> b')
        self.assertEqual(
            self._exec('>> a 2>> b'), {'a': (_LINES * 2, 0), 'b': (0, _LINES * 2)})

    def test_both_streams_to_one_file(self):
        for redirects in ('&> a', '> a 2>&1', '2> a 1>&2'):
            with self.subTest(redirects=redirects):
                self.assertEqual(self._exec(redirects), {'a': (_LINES, _LINES)})

    def _pipeline(self, line):
        python = shlex.quote(sys.executable.replace('\\', '/'))
        for name in ('a', 'b'):
            line = line.replace(f'{{file:{name}}}', f'{self.directory}/{name}')
        runner = _batchprocess.ConfigRunner(injected_args=[])
        runner.run_string(f'\\exec {line.replace("PY", python)}')

    def _read(self, name):
        with open(f'{self.directory}/{name}', 'rb') as file:
            return file.read()

    def test_redirect_applies_to_its_own_command_in_a_pipeline(self):
        self._pipeline(
            f'PY {shlex.quote(self.script)} > {{file:a}} | PY -c "import sys; sys.stdout.write(sys.stdin.read())"')
        self.assertEqual(self._read('a').count(b'OUT'), _LINES)

    def test_pipeline_reads_the_stderr_of_earlier_commands(self):
        # more than a pipe buffer of stderr, which blocks the first command
        # unless it is read
        noisy = f'{self.directory}/noisy.py'
        with open(noisy, 'w') as file:
            file.write(
                'import sys\n'
                'sys.stderr.write("E" * 200000 + "\\n")\n'
                'sys.stdout.write("OUT\\n")\n')
        self._pipeline(
            f'PY {shlex.quote(noisy)} 2> {{file:b}} | PY -c "import sys; sys.stdout.write(sys.stdin.read())" > {{file:a}}')
        self.assertEqual(self._read('a').replace(b'\r\n', b'\n'), b'OUT\n')
        self.assertEqual(self._read('b').count(b'E'), 200000)

    def test_returns_when_a_child_keeps_the_pipe_open(self):
        script = f'{self.directory}/spawner.py'
        with open(script, 'w') as file:
            file.write(
                'import subprocess, sys\n'
                'print("OUT", flush=True)\n'
                'subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])\n')
        python = sys.executable.replace('\\', '/')
        output = f'{self.directory}/a'

        runner = _batchprocess.ConfigRunner(injected_args=[])
        start = time.monotonic()
        runner.run_string(
            f'\\exec {shlex.quote(python)} {shlex.quote(script)} > {shlex.quote(output)}')

        self.assertLess(time.monotonic() - start, 20)
        with open(output, 'rb') as file:
            self.assertEqual(file.read().count(b'OUT'), 1)


if __name__ == '__main__':
    unittest.main()
