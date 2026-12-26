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

"""Generation preview window.

A generating process starts this window as its own process and writes frames
to its stdin. Each frame is a 4 byte big-endian header length, a JSON header
with ``width``, ``height``, and the status fields, then ``width * height * 3``
bytes of RGB pixels. The window closes when stdin ends.

The window uses the console's icon, its themed frame, and the theme selected
in the console settings.
"""

import json
import os
import pathlib
import platform
import struct
import sys
import threading
import tkinter as tk

import PIL.Image
import PIL.ImageTk

import dgenerate.console.fonts as _fonts
import dgenerate.console.resources as _resources
import dgenerate.console.themechrome as _themechrome
import dgenerate.console.themedialog as _themedialog

PROCESS_ENVIRONMENT_VARIABLE = '_DGENERATE_PREVIEW_WINDOW_PROCESS'
"""Set in the environment of the process that runs :py:func:`main`."""

_TITLE = 'Dgenerate Preview'
_SETTINGS_PATH = pathlib.Path.home() / '.dgenerate' / 'console_settings.json'


def _theme_name() -> str:
    try:
        with _SETTINGS_PATH.open('r', encoding='utf-8') as file:
            config = json.load(file)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return 'dgenerate'
    name = config.get('theme', 'dgenerate') if isinstance(config, dict) else 'dgenerate'
    return name if isinstance(name, str) else 'dgenerate'


def _theme_colors(root: tk.Tk, name: str):
    """Editor and window colors of the theme, the way the console applies them."""
    probe = tk.Text(root)
    background = probe.cget('bg')
    foreground = probe.cget('fg')
    select_background = probe.cget('selectbackground')
    select_foreground = probe.cget('selectforeground')
    probe.destroy()

    editor = {}
    if name != 'none':
        editor = dict(_resources.get_themes()).get(name, {}).get('editor', {})
    background = editor.get('bg', background)
    foreground = editor.get('fg', foreground)
    select_background = editor.get('select_bg', select_background)
    select_foreground = editor.get('select_fg', editor.get('fg', select_foreground))
    return (background, foreground, select_background, select_foreground,
            editor.get('window_bg', background), editor.get('window_chrome'))


def _read_exact(fd: int, count: int) -> bytes | None:
    # os.read on the descriptor, not sys.stdin.buffer: a daemon thread blocked
    # inside a buffered read aborts interpreter shutdown when the window closes.
    data = bytearray()
    while len(data) < count:
        chunk = os.read(fd, count - len(data))
        if not chunk:
            return None
        data.extend(chunk)
    return bytes(data)


class _PreviewWindow(tk.Tk):
    def __init__(self):
        super().__init__()
        self.withdraw()
        _fonts.set_tkinter_font_defaults()
        _themechrome.install(self)
        self.title(_TITLE)
        _resources.set_window_icon(self)

        self._lock = threading.Lock()
        self._frame = None
        self._ended = False
        self._shown = False

        self._picture = tk.Label(self, borderwidth=0, highlightthickness=0)
        self._picture.pack(fill=tk.BOTH, expand=True)
        self._photos = ()
        self._fitted = False
        self._photo_index = 0
        self._anim_tick = 0
        self._status = tk.Label(self, anchor=tk.W, padx=8, pady=4, text='Waiting for the first step...')
        self._status.pack(fill=tk.X)

        colors = _theme_colors(self, _theme_name())
        background, foreground, select_background, select_foreground, window_background, window_chrome = colors
        _themedialog.apply(self, background, foreground, select_background, select_foreground,
                           window_background=window_background, window_chrome=window_chrome)
        _themechrome.apply(background, foreground,
                           window_background=window_background, window_chrome=window_chrome)
        self.configure(background=window_background)
        self._picture.configure(background=window_background)
        self._status.configure(background=window_background, foreground=foreground)

        self._failed = False
        threading.Thread(target=self._read, name='preview-frames', daemon=True).start()
        self.after(0, self._poll)

    def _read(self):
        try:
            stream = sys.stdin.fileno()
        except (AttributeError, OSError, ValueError) as e:
            print(f'Generation preview window has no input: {e}', file=sys.stderr)
            with self._lock:
                self._failed = True
                self._ended = True
            return
        try:
            while True:
                length = _read_exact(stream, 4)
                if length is None:
                    break
                header = _read_exact(stream, struct.unpack('>I', length)[0])
                if header is None:
                    break
                meta = json.loads(header)
                count = max(int(meta.get('count', 1)), 0)
                pixels = _read_exact(stream, count * int(meta['width']) * int(meta['height']) * 3)
                if pixels is None:
                    break
                with self._lock:
                    self._frame = (meta, pixels)
        except Exception as e:
            print(f'Generation preview window stopped reading: {e}', file=sys.stderr)
            with self._lock:
                self._failed = True
        with self._lock:
            self._ended = True

    def _poll(self):
        ended = False
        frame = None
        try:
            with self._lock:
                frame, self._frame = self._frame, None
                ended = self._ended
            if frame is not None:
                try:
                    self._show(*frame)
                except Exception as e:
                    print(f'Generation preview window skipped a frame: {e}', file=sys.stderr)
            elif self._photos:
                self._anim_tick += 1
                # About 8fps. A video latent has far fewer frames than the finished clip.
                if self._anim_tick % 4 == 0:
                    self._photo_index = (self._photo_index + 1) % len(self._photos)
                    self._picture.configure(image=self._photos[self._photo_index])
                    self._picture.image = self._photos[self._photo_index]
        except Exception as e:
            print(f'Generation preview window poll failed: {e}', file=sys.stderr)
        if ended and frame is None:
            try:
                self.destroy()
            except tk.TclError:
                pass
            return
        try:
            self.after(30, self._poll)
        except tk.TclError:
            return

    def _show(self, meta, pixels):
        try:
            width = int(meta['width'])
            height = int(meta['height'])
            count = max(int(meta.get('count', 1)), 0)
            if width > 0 and height > 0 and count:
                frame_bytes = width * height * 3
                photos = []
                for index in range(count):
                    image = PIL.Image.frombytes(
                        'RGB', (width, height), pixels[index * frame_bytes:(index + 1) * frame_bytes])
                    photos.append(PIL.ImageTk.PhotoImage(image, master=self))
                self._photos = tuple(photos)
                self._photo_index = 0
                self._anim_tick = 0
                self._picture.configure(image=photos[0])
                self._picture.image = photos[0]

            step = meta.get('step')
            total = meta.get('total_steps')
            if step is None:
                status = 'Waiting for the first step...'
            else:
                steps = f'{step}/{total}' if total else str(step)
                status = f'{meta.get("pipeline", "")}: step {steps}'
                if count > 1:
                    status += f', {count} frames'
                if not meta.get('calibrated', True):
                    status += ', false color until this model finishes once'
            self._status.configure(text=status)

            # The loading placeholder is shown once. The first real frame
            # places the window again, at the size of that picture.
            if not self._shown or (self._photos and not self._fitted):
                self._shown = True
                if self._photos:
                    self._fitted = True
                self._place()
        except Exception as e:
            print(f'Generation preview window could not show a frame: {e}', file=sys.stderr)

    def _place(self):
        self.update_idletasks()
        width = self.winfo_reqwidth()
        height = self.winfo_reqheight()
        if self._photos:
            image = self._photos[self._photo_index]
            width = max(width, image.width() + 16)
            height = max(height, image.height() + 48)
        else:
            # Visible while the model is still loading and no frame has arrived.
            width, height = max(width, 480), max(height, 300)
        left = max((self.winfo_screenwidth() - width) // 2, 0)
        top = max((self.winfo_screenheight() - height) // 2, 0)
        self.geometry(f'{width}x{height}+{left}+{top}')
        chrome = getattr(self, '_chrome', None)
        if chrome is not None:
            chrome['placed'] = True
        # Map first. Setting topmost on a withdrawn window leaves it
        # hidden on Windows after deiconify.
        self.deiconify()
        self.lift()
        self.attributes('-topmost', True)
        self.update_idletasks()


def main() -> int:
    """Show frames from stdin until it ends or the window is closed."""
    if platform.system() == 'Windows':
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('Teriks.dgenerate.preview')
        except Exception:
            pass
    try:
        window = _PreviewWindow()
    except tk.TclError as e:
        print(f'Generation preview window could not be opened: {e}', file=sys.stderr)
        return 1
    window.mainloop()
    return 1 if window._failed else 0
