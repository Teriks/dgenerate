# Copyright (c) 2023, Teriks
#
# dgenerate is distributed under the following BSD 3-Clause License
#
# Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in
#    the documentation and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
# ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import ctypes
import platform
import queue
import subprocess
import threading
import time

import psutil
from dgenerate.console.stdinpipe import StdinPipe
from dgenerate.files import TerminalLineReader


class ProcessMonitor:
    def __init__(self, events_per_tick=50):
        self.events_per_tick = events_per_tick

        self._closed = False

        self._process: psutil.Popen | None = None
        self._read_stderr_thread: threading.Thread | None = None
        self._read_stdout_thread: threading.Thread | None = None
        self._stderr_queue: queue.Queue | None = None
        self._stdout_queue: queue.Queue | None = None
        self.stdin_pipe: StdinPipe | None = None
        self.popen_kwargs: dict = {}
        self.popen_args: list = []
        self._last_cwd: str | None = None
        self._exit_seen_at: float | None = None

        # Callbacks for handling stdout, stderr, process exit, and restart events
        self.stderr_callback = lambda data: None
        self.stdout_callback = lambda data: None
        self.process_exit_callback = lambda return_code: None
        self.process_restarting_callback = lambda: None
        self.process_restarted_callback = lambda: None

    @property
    def process(self) -> psutil.Popen | None:
        """The shell process, or ``None`` before it is started."""
        return self._process

    def cwd(self, deep=False):
        if self._process is None:
            return self._last_cwd
        try:
            if deep:
                p = self._process
                while p.children():
                    p = p.children()[0]
                directory = p.cwd()
            else:
                if platform.system() == 'Windows':
                    try:
                        # pyinstaller console mode weirdness
                        directory = self._process.children()[0].children()[0].cwd()
                    except IndexError:
                        directory = self._process.cwd()
                else:
                    directory = self._process.cwd()
        except (psutil.Error, OSError, KeyboardInterrupt):
            return self._last_cwd
        if directory:
            self._last_cwd = directory
        return directory or self._last_cwd

    def popen(self, *args, **kwargs):
        self.popen_args = args
        self.popen_kwargs = kwargs
        if self.stdin_pipe is not None:
            self.stdin_pipe.close()
        self.stdin_pipe = StdinPipe()

        try:
            self._process = psutil.Popen(
                *args,
                **kwargs,
                stdin=self.stdin_pipe.pipe_read,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except Exception:
            self.stdin_pipe.close()
            self.stdin_pipe = None
            raise

        # The child inherited its own copy of the read end.
        self.stdin_pipe.close_read()

        self._stderr_queue = queue.Queue()
        self._stdout_queue = queue.Queue()

        process = self._process
        stderr_queue = self._stderr_queue
        stdout_queue = self._stdout_queue
        self._read_stderr_thread = threading.Thread(
            target=self._read_stderr, args=(process, stderr_queue), daemon=True)
        self._read_stdout_thread = threading.Thread(
            target=self._read_stdout, args=(process, stdout_queue), daemon=True)

        self._read_stderr_thread.start()
        self._read_stdout_thread.start()
        self._exit_seen_at = None

    def _kill_process_tree(self):
        """
        Stop the shell and every process it started.

        ``kill`` on the top process leaves descendants running. A download
        or other child keeps the console's pipes open and the window alive
        until that child finishes.
        """
        proc = self._process
        if proc is None:
            return

        try:
            descendants = proc.children(recursive=True)
        except psutil.Error:
            descendants = []

        for child in descendants:
            try:
                child.kill()
            except psutil.Error:
                pass

        try:
            proc.kill()
        except psutil.Error:
            pass

        try:
            proc.wait(timeout=1)
        except psutil.TimeoutExpired:
            pass

        # Leave stdout/stderr open so reader threads can finish the last
        # lines after the process exits. Closing the pipes here drops that
        # unread output. The pipes are closed after the readers hit EOF.

    def restart(self):
        self._kill_process_tree()

    def close(self):
        self._closed = True
        self._kill_process_tree()
        for thread in (self._read_stdout_thread, self._read_stderr_thread):
            if thread is not None and thread.is_alive():
                thread.join(timeout=0.5)
        if self._readers_alive():
            self._close_process_pipes()
            for thread in (self._read_stdout_thread, self._read_stderr_thread):
                if thread is not None and thread.is_alive():
                    thread.join(timeout=0.5)
        self._close_process_pipes()
        self._close_stdin_pipe()

    def _close_stdin_pipe(self):
        pipe = self.stdin_pipe
        self.stdin_pipe = None
        if pipe is None:
            return
        try:
            pipe.close()
        except OSError:
            pass

    def _drain_queue(self, output_queue, callback, events):
        if output_queue is None:
            return events
        while events <= self.events_per_tick:
            try:
                data = output_queue.get_nowait()
            except queue.Empty:
                break
            callback(data)
            events += 1
        return events

    def _queues_empty(self):
        stdout_empty = self._stdout_queue is None or self._stdout_queue.empty()
        stderr_empty = self._stderr_queue is None or self._stderr_queue.empty()
        return stdout_empty and stderr_empty

    def _readers_alive(self):
        for thread in (self._read_stdout_thread, self._read_stderr_thread):
            if thread is not None and thread.is_alive():
                return True
        return False

    def process_events(self):
        if self._process is None:
            return

        events = 0
        events = self._drain_queue(self._stdout_queue, self.stdout_callback, events)
        events = self._drain_queue(self._stderr_queue, self.stderr_callback, events)

        return_code = self._process.poll()
        if return_code is None:
            self._exit_seen_at = None
            return

        if self._exit_seen_at is None:
            self._exit_seen_at = time.monotonic()

        # The process has exited, but reader threads may still be pushing
        # trailing lines such as "Wrote Image File". Drain those before restart.
        if self._readers_alive():
            if time.monotonic() - self._exit_seen_at > 1.0:
                self._close_process_pipes()
            return
        if not self._queues_empty():
            return

        self._kill_threads()
        self._close_process_pipes()
        self._close_stdin_pipe()
        self._exit_seen_at = None

        if self._closed:
            return

        self.process_exit_callback(return_code)

        working_dir = self.process_restarting_callback()

        # Restart the process
        popen_kwargs = self.popen_kwargs.copy()
        if working_dir is not None:
            popen_kwargs['cwd'] = working_dir

        self.popen(*self.popen_args, **popen_kwargs)
        self.process_restarted_callback()

    def _close_process_pipes(self):
        proc = self._process
        if proc is None:
            return
        for stream in (proc.stdout, proc.stderr, proc.stdin):
            if stream is None:
                continue
            try:
                stream.close()
            except OSError:
                pass

    def _kill_threads(self):
        reader_threads = [self._read_stdout_thread, self._read_stderr_thread]
        for thread in reader_threads:
            if thread is None or not thread.is_alive() or thread.native_id is None:
                continue
            # there is no better way than to raise an exception on the thread,
            # the threads will live forever if they are blocking on read even if they are daemon threads,
            # and there is no platform independent non-blocking read IO with a subprocess
            res = ctypes.pythonapi.PyThreadState_SetAsyncExc(thread.native_id, ctypes.py_object(SystemExit))
            if res > 1:
                ctypes.pythonapi.PyThreadState_SetAsyncExc(thread.native_id, 0)
                raise SystemError('PyThreadState_SetAsyncExc failed')

    def _read_stderr(self, process, output_queue):
        line_reader = TerminalLineReader(process.stderr)

        try:
            while True:
                line = line_reader.readline()
                if not line:
                    break
                output_queue.put(line)
        except (OSError, ValueError):
            # The pipe is closed when the process tree is killed.
            return

    def _read_stdout(self, process, output_queue):
        line_reader = TerminalLineReader(process.stdout)

        try:
            while True:
                line = line_reader.readline()
                if not line:
                    break
                output_queue.put(line)
        except (OSError, ValueError):
            return
