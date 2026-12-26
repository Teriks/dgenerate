import os
import sys
import tempfile
import time
import unittest
from unittest import mock

import psutil

from dgenerate.console.procmon import ProcessMonitor


def _running(pid):
    try:
        return psutil.Process(pid).is_running()
    except psutil.NoSuchProcess:
        return False


class TestProcessMonitorTreeKill(unittest.TestCase):

    def test_close_kills_descendants(self):
        pid_file = tempfile.NamedTemporaryFile(delete=False)
        pid_file.close()
        monitor = ProcessMonitor()
        parent_pid = None
        child_pid = None
        try:
            code = (
                'import subprocess, sys, time\n'
                'child = subprocess.Popen([sys.executable, "-c", '
                '"import time; time.sleep(120)"])\n'
                'open(sys.argv[1], "w", encoding="utf-8").write(str(child.pid))\n'
                'time.sleep(120)\n'
            )
            monitor.popen([sys.executable, '-c', code, pid_file.name])
            parent_pid = monitor._process.pid

            deadline = time.time() + 10
            while time.time() < deadline and not os.path.getsize(pid_file.name):
                time.sleep(0.05)
            self.assertTrue(os.path.getsize(pid_file.name), 'child pid was not written')

            with open(pid_file.name, encoding='utf-8') as handle:
                child_pid = int(handle.read().strip())

            self.assertTrue(_running(parent_pid))
            self.assertTrue(_running(child_pid))

            monitor.close()

            deadline = time.time() + 5
            while time.time() < deadline and (_running(parent_pid) or _running(child_pid)):
                time.sleep(0.05)

            self.assertFalse(_running(parent_pid))
            self.assertFalse(_running(child_pid))
        finally:
            for pid in (child_pid, parent_pid):
                if not pid or not _running(pid):
                    continue
                try:
                    psutil.Process(pid).kill()
                except psutil.Error:
                    pass
            try:
                os.remove(pid_file.name)
            except OSError:
                pass


class TestProcessMonitorDrain(unittest.TestCase):
    def _collect_until(self, monitor, lines, needle, timeout=8):
        deadline = time.time() + timeout
        while time.time() < deadline:
            monitor.process_events()
            if any(needle in line for line in lines):
                return True
            time.sleep(0.05)
        return False

    def test_trailing_output_is_kept_after_exit(self):
        monitor = ProcessMonitor()
        lines = []
        monitor.stdout_callback = lambda data: lines.append(data)
        try:
            monitor.popen([
                sys.executable, '-c',
                'import sys; sys.stdout.write("Wrote Image File: out.png\\n"); sys.stdout.flush()'
            ])
            monitor._closed = True
            self.assertTrue(
                self._collect_until(monitor, lines, b'Wrote Image File'),
                lines)
        finally:
            monitor.close()

    def test_trailing_output_is_kept_after_kill(self):
        monitor = ProcessMonitor()
        lines = []
        monitor.stdout_callback = lambda data: lines.append(data)
        try:
            monitor.popen([
                sys.executable, '-c',
                'import sys, time; sys.stdout.write("Wrote Image File: late.png\\n"); '
                'sys.stdout.flush(); time.sleep(30)'
            ])
            time.sleep(0.5)
            monitor.restart()
            monitor._closed = True
            self.assertTrue(
                self._collect_until(monitor, lines, b'Wrote Image File'),
                lines)
        finally:
            monitor.close()

    def test_cwd_falls_back_to_last_known_directory(self):
        monitor = ProcessMonitor()
        monitor._last_cwd = os.getcwd()
        self.assertEqual(monitor.cwd(), os.getcwd())

        process = mock.Mock()
        process.children.side_effect = psutil.AccessDenied(pid=1)
        process.cwd.side_effect = psutil.AccessDenied(pid=1)
        monitor._process = process
        self.assertEqual(monitor.cwd(), os.getcwd())
        self.assertEqual(monitor.cwd(deep=True), os.getcwd())
