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

import json
import os
import pathlib
import platform
import queue
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
import tkinter.font as tkfont
import uuid
import tkinter.ttk as ttk

import dgenerate.console.appearance as _appearance
import dgenerate.console.themedialog as _themedialog
import dgenerate.console.thememenu as _thememenu
import typing

import psutil

import dgenerate.assistant.catalog as _catalog
import dgenerate.console.combobox as _combobox
import dgenerate.console.filedialog as _filedialog
import dgenerate.console.helpdialog as _helpdialog
import dgenerate.console.scrolledtext as _scrolledtext
import dgenerate.console.spinbox as _spinbox
import dgenerate.console.terminaltext as _terminaltext
import dgenerate.console.themetext as _themetext
import dgenerate.console.util as _util
import dgenerate.files as _files
import dgenerate.textprocessing as _textprocessing

_dialog_state = _util.DialogState(save_position=True, save_size=True)

_POLL_MS = 100

_SETTINGS_CHAT = 'assistant_chat_model'
_SETTINGS_EMBED = 'assistant_embed_model'
_SETTINGS_CTX = 'assistant_ctx'
_SETTINGS_THINK = 'assistant_think'
_SETTINGS_EFFORT = 'assistant_reasoning_effort'
_SETTINGS_EDIT = 'assistant_editor_in_context'
_SETTINGS_DEBUG = 'assistant_debug_tools'
_SETTINGS_FREE_SHELL = 'assistant_free_shell_memory'
_FREE_SHELL_MESSAGE = (
    'Freeing CPU/GPU memory used by the dgenerate shell process. '
    'If you are generating something and do not want to wait, manually kill the shell.')
# Same default as assistant --ctx. The upper bound is Qwen3.8-27B's native
# context (qwen35.context_length). Past that needs YaRN, which this command
# does not enable.
_DEFAULT_CTX = _catalog.DEFAULT_CTX
_MAX_CTX = 262144
_EFFORT_LABELS = {'low': 'Low', 'medium': 'Medium', 'xhigh': 'Extra high'}

_PROMPT_HISTORY_FILE = 'assistant_prompt_history.json'
_DEFAULT_PROMPT_HISTORY = 500

# CSI the progress pane maps to theme tags. 0 clears the tag. The assistant
# writes these only because this dialog passes them. ESC [ 1 t and ESC [ 2 t
# are also xterm window commands.
_PROGRESS_PLAIN = '\x1b[0t'
_PROGRESS_THOUGHT = '\x1b[1t'
_PROGRESS_TALK = '\x1b[2t'
_PROGRESS_TOOL = '\x1b[3t'
_LOG_STYLE_TAGS = {1: 'assistant_thought', 2: 'assistant_talk', 3: 'assistant_tool'}


def _settings_path() -> pathlib.Path:
    return pathlib.Path.home() / '.dgenerate' / 'console_settings.json'


def _saved_model(key: str, default: str) -> str:
    try:
        with _settings_path().open(encoding='utf-8') as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return default
    value = data.get(key) if isinstance(data, dict) else None
    return value if isinstance(value, str) and value.strip() else default


def ctx_value(text: str) -> int:
    """Context tokens from the Assistant field. Invalid text uses the default."""
    try:
        value = int(str(text).strip())
    except ValueError:
        return _DEFAULT_CTX
    if value < 1 or value > _MAX_CTX:
        return _DEFAULT_CTX
    return value


def _saved_int(key: str, default: int) -> int:
    try:
        with _settings_path().open(encoding='utf-8') as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return default
    value = data.get(key) if isinstance(data, dict) else None
    if isinstance(value, bool) or not isinstance(value, int):
        return default
    return ctx_value(str(value))


def _saved_bool(key: str, default: bool = False) -> bool:
    try:
        with _settings_path().open(encoding='utf-8') as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return default
    value = data.get(key) if isinstance(data, dict) else None
    return value if isinstance(value, bool) else default


def _remember(key: str, value) -> None:
    path = _settings_path()
    try:
        with path.open(encoding='utf-8') as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    data[key] = value
    try:
        path.parent.mkdir(exist_ok=True)
        with path.open('w', encoding='utf-8') as handle:
            json.dump(data, handle)
    except OSError:
        pass


def _model_name(spec: str) -> str:
    return os.path.splitext(os.path.basename(spec))[0]


def _prompt_history_path() -> pathlib.Path:
    return pathlib.Path.home() / '.dgenerate' / _PROMPT_HISTORY_FILE


def _max_prompt_history_from_environ() -> int:
    raw = os.environ.get('DGENERATE_ASSISTANT_MAX_HISTORY', _DEFAULT_PROMPT_HISTORY)
    try:
        value = int(raw)
    except ValueError:
        print(
            f'WARNING: environmental variable DGENERATE_ASSISTANT_MAX_HISTORY '
            f'set to invalid value: "{raw}", defaulting to {_DEFAULT_PROMPT_HISTORY}',
            file=sys.stderr)
        return _DEFAULT_PROMPT_HISTORY
    if value < 0:
        print(
            f'WARNING: environmental variable DGENERATE_ASSISTANT_MAX_HISTORY '
            f'set to invalid value: "{raw}", defaulting to {_DEFAULT_PROMPT_HISTORY}. '
            f'Value must be greater than or equal to "0"',
            file=sys.stderr)
        return _DEFAULT_PROMPT_HISTORY
    return value


def _request_intro_task(editing: bool) -> str:
    return (
        'Describe the change to make to the config in the editor.'
        if editing else
        'Describe what the config script should do.')


_INTRO_HISTORY = (
    'Previous prompts are saved, use the up and down arrow keys '
    'on the first and last line to recall them.')

# Section titles in _ASSISTANT_HELP. Each one is a line by itself.
_ASSISTANT_HELP_HEADINGS = (
    'How to run it',
    'What to write',
    'How to describe it',
    'Files',
    'CivitAI',
    'Hugging Face',
    'Offline mode',
    'Options',
)

_ASSISTANT_HELP = """\
The Assistant writes a dgenerate config from your request and puts that config in the editor.

How to run it

• Generate replaces the editor with a new config.
• Editor in context (edit mode) revises the config already in the editor. Describe the change. The rest of the config stays, and the button reads Edit.
• Ctrl+Enter runs the request.
• On the first line, Up Arrow recalls an older request. On the last line, Down Arrow steps forward.

What to write

Describe the picture or the clip. Name a model family when you care which one is used.

Families: SD 1.5, SDXL, SD3, Flux, Flux Fill, Flux Kontext, Flux.2, Flux.2 Klein, Flux.3, Krea 2, Qwen-Image, Qwen-Image-Edit, Z-Image, Wan, Wan-Animate, LTX-Video, LTX-2.5, Kandinsky 5, Kandinsky 6, Kolors, Hunyuan-DiT, HunyuanImage 2.1, HunyuanVideo 1.5.

You can also name:

• Size, steps, seed, and how many images. One image is the default.
• Video length in seconds, a scheduler, a LoRA scale, or ControlNet.
• More than one step, such as a picture followed by an upscale, or a still followed by a video.

How to describe it

• A still: the subject, the action, the setting, the light, and the style.
• A video: the action, in the order it happens.
• An edit: what should change, what should stay, and which picture to edit.
• What to avoid goes in the negative prompt. Flux and some other models have none.
• A prompt you paste is kept as the picture description.
• Emphasis written as (subject:1.3) is kept on models that support a prompt weighter.

Files

An image, video, or audio path is an input. Quote a path that contains spaces, or right-click the request and choose Insert Path.

A missing file stays in the config so you can see its path. Paths are relative to the console's working directory.

CivitAI

Paste a full https link to civitai.com or civitai.red.

• A model page.
• A version of that page. modelVersionId in the link selects the version.
• An /api/download link. fileId on the link selects that file.

The page supplies the base model, the kind of file, the trigger words, and the download address.

• A checkpoint becomes the model.
• A LoRA or an embedding is added to the checkpoint for that base, and the trigger words go in the prompt.
• Leave your token out of the link. Set CIVIT_AI_TOKEN, and dgenerate appends it when the config runs.
• A model dgenerate cannot run is explained in a comment.

Hugging Face

Paste a full https link.

• A repository, such as https://huggingface.co/org/name.
• One file, as a blob or resolve link.

A repository link lists the weight files, including other GGUF and Comfy quant files, and can read a model card note such as a trigger word.

• Name the quant you want, such as Q4_K_M, Q5, fp8, nvfp4, or int8. With no quant named, the file from the closest example is kept.
• A link to one file uses that file.
• Copy the organization and the repository name as they are published.
• A gated repository needs HF_TOKEN, or --auth-token, before it can be downloaded.

Offline mode

Offline Mode, in the Run menu, skips CivitAI. A Hugging Face link then lists only files already in the local cache. A quant that is not cached is skipped, and the example file is kept.

Options

• Chat model and Embedding model are local Qwen models. They download from Hugging Face the first time you generate.
• Context tokens is the room for your request, the editor, and the retrieved examples. Extra VRAM is the video memory that size adds. Default and Max set the usual size and the largest size.
• Reason before answering takes longer. Use it for a long edit or a link. Reasoning Effort applies only while it is on.
• Free shell CPU/GPU memory unloads models the console has already loaded, so the assistant has room to run.
• The config is checked before it is written. Progress shows the check, each link lookup, and the reply.
• Show full tool calls (debug mode) prints each tool's arguments and its whole result. A token in a URL is still removed.
"""


class _AssistantForm(tk.Toplevel):
    """
    Runs ``dgenerate --sub-command assistant`` on a plain language request
    and hands the resulting config to ``populate``.
    """

    def __init__(self,
                 populate: typing.Callable[[str], None],
                 dgenerate_exe: str,
                 get_cwd: typing.Callable[[], str | None],
                 get_offline: typing.Callable[[], bool],
                 get_editor: typing.Callable[[], str],
                 release_shell_memory: typing.Callable[[typing.Callable[[], None]], None] | None = None,
                 master=None,
                 position: tuple[int, int] = None,
                 size: tuple[int, int] = None):
        super().__init__(master)
        # Measuring the window paints it. Hide it until it is placed, or
        # macOS shows it and then shifts it onto the saved position.
        self.withdraw()
        self.title('Assistant')
        self.configure(padx=5, pady=5)
        self.transient(master)

        self._populate = populate
        self._dgenerate_exe = dgenerate_exe
        self._get_cwd = get_cwd
        self._get_offline = get_offline
        self._get_editor = get_editor
        self._release_shell_memory = release_shell_memory
        self._edit_file: str | None = None
        self._preparing = False
        self._launch_token = 0

        self._process: subprocess.Popen | None = None
        self._stderr_queue: queue.Queue = queue.Queue()
        self._stdout_chunks: list[bytes] = []
        self._readers: list[threading.Thread] = []

        self._max_prompt_history = _max_prompt_history_from_environ()
        self._prompt_history: list[str] = []
        self._prompt_history_index = 0
        self._prompt_history_draft = ''
        self._load_prompt_history()

        self._create_widgets()
        self._theme_text_boxes()
        _themetext.listen(self._theme_text_boxes)

        _appearance.install(self)
        self.update_idletasks()
        # A saved or dragged size below the requested width clips the options.
        # Context tokens sit on their own row so that request stays with the text panes.
        min_width = self.winfo_reqwidth()
        self.minsize(min_width, 420)
        open_size = size if size else (720, 520)
        open_size = (max(open_size[0], min_width), open_size[1])
        _util.position_toplevel(master, self, size=open_size, position=position)
        self._fit_intro_now()
        self.after_idle(self._fit_intro_now)

        self._request_text.text.focus_set()

    def _create_widgets(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self.grid_rowconfigure(4, weight=1)

        self._intro = ttk.Frame(self)
        self._intro.grid(row=0, column=0, sticky=tk.EW)
        self._intro.grid_columnconfigure(0, weight=1)
        self._intro_task = ttk.Label(
            self._intro, anchor=tk.W, justify=tk.LEFT,
            text=_request_intro_task(False))
        self._intro_task.grid(row=0, column=0, sticky=tk.EW)
        self._intro_history = ttk.Label(
            self._intro, anchor=tk.W, justify=tk.LEFT, text=_INTRO_HISTORY)
        self._intro_history.grid(row=1, column=0, sticky=tk.EW)
        self._intro.bind('<Configure>', self._fit_intro)

        self._request_border, self._request_text = self._bordered_text()
        self._request_text.text.configure(height=6)
        self._request_border.grid(row=1, column=0, sticky=tk.NSEW, pady=(4, 8))
        self._request_text.text.bind('<Control-Return>', lambda e: (self._generate(), 'break')[1])
        self._request_text.text.bind('<Up>', self._show_previous_prompt)
        self._request_text.text.bind('<Down>', self._show_next_prompt)
        self._request_context_menu = self._create_request_context_menu()
        self._request_text.text.bind(
            '<Button-3>',
            lambda e: self._show_request_context_menu(e))
        if platform.system() == 'Darwin':
            self._request_text.text.bind(
                '<Control-x>', lambda e: (self._request_cut(), 'break')[1])
            self._request_text.text.bind(
                '<Control-c>', lambda e: (self._request_copy(), 'break')[1])
            self._request_text.text.bind(
                '<Control-v>', lambda e: (self._request_paste(), 'break')[1])
            self._request_text.text.bind(
                '<Control-a>', lambda e: (self._request_select_all(), 'break')[1])

        options = ttk.LabelFrame(self, text='Options', padding=(8, 6))
        options.grid(row=2, column=0, sticky=tk.EW, pady=(0, 8))
        options.grid_columnconfigure(1, weight=1)

        ttk.Label(options, text='Chat model').grid(row=0, column=0, sticky=tk.E, padx=(0, 8), pady=2)

        self._model_specs: list[str] = []
        self._model_labels: list[str] = []
        for spec, size, note in _catalog.CHAT_MODELS:
            self._add_model(spec, f'{_model_name(spec)}, {size:.1f} GB, {note}')

        self._model_var = tk.StringVar()
        self._model_combo = _combobox.ComboBox(options, textvariable=self._model_var,
                                               values=self._model_labels)
        self._model_combo.grid(row=0, column=1, sticky=tk.EW, pady=2)

        chosen = _saved_model(_SETTINGS_CHAT, _catalog.DEFAULT_CHAT_MODEL)
        if chosen not in self._model_specs:
            chosen = _catalog.DEFAULT_CHAT_MODEL
        self._model_var.set(self._model_labels[self._model_specs.index(chosen)])
        self._model_var.trace_add('write', lambda *_: _remember(_SETTINGS_CHAT, self._selected_model()))

        ttk.Label(options, text='Embedding model').grid(row=1, column=0, sticky=tk.E, padx=(0, 8), pady=2)

        self._embed_specs: list[str] = []
        self._embed_labels: list[str] = []
        for spec, size, note in _catalog.EMBED_MODELS:
            self._add_embed_model(spec, f'{_model_name(spec)}, {size:.1f} GB, {note}')

        self._embed_var = tk.StringVar()
        self._embed_combo = _combobox.ComboBox(options, textvariable=self._embed_var,
                                               values=self._embed_labels)
        self._embed_combo.grid(row=1, column=1, sticky=tk.EW, pady=2)

        embed_chosen = _saved_model(_SETTINGS_EMBED, _catalog.DEFAULT_EMBED_MODEL)
        if embed_chosen not in self._embed_specs:
            embed_chosen = _catalog.DEFAULT_EMBED_MODEL
        self._embed_var.set(self._embed_labels[self._embed_specs.index(embed_chosen)])
        self._embed_var.trace_add('write', lambda *_: _remember(_SETTINGS_EMBED, self._selected_embed_model()))

        ttk.Label(options, text='Context tokens').grid(row=2, column=0, sticky=tk.E, padx=(0, 8), pady=2)
        context = ttk.Frame(options)
        context.grid(row=2, column=1, sticky=tk.W, pady=2)
        self._ctx_var = tk.StringVar(value=str(_saved_int(_SETTINGS_CTX, _DEFAULT_CTX)))
        self._ctx_entry = _spinbox.IntSpinbox(
            context, textvariable=self._ctx_var,
            from_=1, to=_MAX_CTX, increment=1024, width=8)
        self._ctx_entry.grid(row=0, column=0, sticky=tk.W)
        self._ctx_entry.create_spin_buttons(context).grid(row=0, column=1, sticky=tk.W, padx=(2, 0))
        self._ctx_var.trace_add('write', self._on_ctx_changed)
        ttk.Button(context, text='Default', command=self._set_default_ctx).grid(
            row=0, column=2, sticky=tk.W, padx=(8, 0))
        ttk.Button(context, text='Max', command=self._set_max_ctx).grid(
            row=0, column=3, sticky=tk.W, padx=(4, 0))
        ttk.Label(context, text='Extra VRAM').grid(row=0, column=4, sticky=tk.E, padx=(8, 4))
        self._ctx_vram_var = tk.StringVar()
        ttk.Label(context, textvariable=self._ctx_vram_var, width=8, anchor=tk.W).grid(
            row=0, column=5, sticky=tk.W)
        self._free_shell_var = tk.BooleanVar(value=_saved_bool(_SETTINGS_FREE_SHELL, True))
        self._free_shell_check = ttk.Checkbutton(
            context, text='Free shell CPU/GPU memory before generating',
            variable=self._free_shell_var)
        self._free_shell_check.grid(row=0, column=6, sticky=tk.W, padx=(4, 0))
        self._free_shell_var.trace_add(
            'write', lambda *_: _remember(_SETTINGS_FREE_SHELL, bool(self._free_shell_var.get())))
        self._update_ctx_vram()

        checks = ttk.Frame(options)
        checks.grid(row=3, column=0, columnspan=2, sticky=tk.W, pady=(8, 0))
        self._think_var = tk.BooleanVar(value=_saved_bool(_SETTINGS_THINK))
        self._think_check = ttk.Checkbutton(
            checks, text='Reason before answering (slower)', variable=self._think_var)
        self._think_check.grid(row=0, column=0, sticky=tk.W)
        self._think_var.trace_add('write', self._remember_think)
        effort = ttk.Frame(checks)
        effort.grid(row=0, column=1, rowspan=2, sticky=tk.NW, padx=(18, 0))
        ttk.Label(effort, text='Reasoning Effort').grid(row=0, column=0, sticky=tk.W, padx=(0, 6))
        self._effort_var = tk.StringVar()
        self._effort_combo = _combobox.ComboBox(
            effort, textvariable=self._effort_var, width=12,
            values=[_EFFORT_LABELS[name] for name in _catalog.REASONING_EFFORTS])
        self._effort_combo.grid(row=0, column=1, sticky=tk.W)
        saved_effort = _saved_model(_SETTINGS_EFFORT, _catalog.DEFAULT_REASONING_EFFORT)
        if saved_effort not in _catalog.REASONING_EFFORTS:
            saved_effort = _catalog.DEFAULT_REASONING_EFFORT
        self._effort_var.set(_EFFORT_LABELS[saved_effort])
        self._effort_var.trace_add('write', lambda *_: _remember(_SETTINGS_EFFORT, self._selected_effort()))
        self._set_effort_enabled()

        self._edit_var = tk.BooleanVar(value=_saved_bool(_SETTINGS_EDIT))
        self._edit_check = ttk.Checkbutton(
            checks, text='Editor in context (edit mode)', variable=self._edit_var)
        self._edit_check.grid(row=1, column=0, sticky=tk.W, pady=(4, 0))
        self._edit_var.trace_add('write', self._sync_edit_mode)
        self._debug_var = tk.BooleanVar(value=_saved_bool(_SETTINGS_DEBUG))
        self._debug_check = ttk.Checkbutton(
            effort, text='Show full tool calls (debug mode)', variable=self._debug_var)
        self._debug_check.grid(row=1, column=0, columnspan=2, sticky=tk.W, pady=(4, 0))
        self._debug_var.trace_add(
            'write', lambda *_: _remember(_SETTINGS_DEBUG, bool(self._debug_var.get())))

        ttk.Label(self, text='Progress', anchor=tk.W).grid(row=3, column=0, sticky=tk.EW)
        self._log_border, self._log_text = self._bordered_text()
        self._log_text.text.configure(height=8, state=tk.DISABLED)
        self._log_border.grid(row=4, column=0, sticky=tk.NSEW, pady=(2, 8))
        self._log_terminal = _terminaltext.StyledTerminalText(
            self._log_text.text, _LOG_STYLE_TAGS)
        self._log_context_menu = self._create_log_context_menu()
        self._log_text.text.bind(
            '<Button-3>',
            lambda e: self._show_log_context_menu(e))
        self._log_text.text.bind(
            '<Control-c>', lambda e: (self._log_copy(), 'break')[1])
        self._log_text.text.bind(
            '<Control-a>', lambda e: (self._log_select_all(), 'break')[1])

        buttons = ttk.Frame(self)
        buttons.grid(row=5, column=0)
        self._generate_button = ttk.Button(buttons, text='Generate', command=self._generate)
        self._generate_button.pack(side=tk.LEFT, padx=5)
        self._cancel_button = ttk.Button(buttons, text='Cancel', command=self._cancel, state=tk.DISABLED)
        self._cancel_button.pack(side=tk.LEFT, padx=5)
        self._help_button = ttk.Button(buttons, text='Help', command=self._show_help)
        self._help_button.pack(side=tk.LEFT, padx=5)
        self._help_dialog = None
        self._sync_edit_mode()

    def _show_help(self):
        existing = self._help_dialog
        if existing is not None:
            try:
                if existing.top.winfo_exists():
                    existing.top.lift()
                    existing.top.focus_force()
                    return
            except tk.TclError:
                pass
        self._help_dialog = _helpdialog.show_help_dialog(
            parent=self,
            title='Assistant',
            help_text=_ASSISTANT_HELP,
            size=(680, 640),
            dock_to_right=True,
            position_widget=self,
            wrap=tk.WORD)
        self._style_assistant_help(self._help_dialog.text_widget)

    def _style_assistant_help(self, widget):
        heading_font = tkfont.Font(font=widget.cget('font'))
        size = heading_font.cget('size')
        if isinstance(size, int) and size > 0:
            heading_font.configure(weight='bold', size=size + 1)
        else:
            heading_font.configure(weight='bold')
        widget.tag_configure('heading', font=heading_font, spacing1=12, spacing3=2)
        widget.tag_configure('bullet', lmargin1=16, lmargin2=30, spacing1=1)
        widget.configure(state='normal')
        last_line = int(widget.index('end-1c').split('.')[0])
        for line_no in range(1, last_line + 1):
            line = widget.get(f'{line_no}.0', f'{line_no}.end')
            if line in _ASSISTANT_HELP_HEADINGS:
                widget.tag_add('heading', f'{line_no}.0', f'{line_no}.end')
            elif line.startswith('• '):
                widget.tag_add('bullet', f'{line_no}.0', f'{line_no}.end')
        widget.configure(state='disabled')

    def _fit_intro(self, event):
        if event.widget is not self._intro or event.width <= 1:
            return
        self._apply_intro_wrap(event.width)

    def _fit_intro_now(self):
        width = self._intro.winfo_width()
        if width <= 1:
            return
        self._apply_intro_wrap(width)

    def _apply_intro_wrap(self, width):
        wrap = max(width, 200)
        self._intro_task.configure(wraplength=wrap)
        self._intro_history.configure(wraplength=wrap)

    def _load_prompt_history(self):
        if self._max_prompt_history == 0:
            self._prompt_history_index = 0
            return
        history_path = _prompt_history_path()
        try:
            with history_path.open(encoding='utf-8') as handle:
                loaded = json.load(handle)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            self._prompt_history = []
            self._prompt_history_index = 0
            return
        if not isinstance(loaded, list):
            self._prompt_history = []
            self._prompt_history_index = 0
            return
        self._prompt_history = [
            item for item in loaded
            if isinstance(item, str)
        ][-self._max_prompt_history:]
        self._prompt_history_index = len(self._prompt_history)

    def _save_prompt_history(self):
        if self._max_prompt_history == 0:
            return
        history_path = _prompt_history_path()
        try:
            history_path.parent.mkdir(exist_ok=True)
            with history_path.open('w', encoding='utf-8') as handle:
                json.dump(self._prompt_history[-self._max_prompt_history:], handle)
        except OSError:
            pass

    def _append_prompt_history(self, prompt: str):
        if self._max_prompt_history == 0:
            return
        if self._prompt_history:
            if self._prompt_history[-1] != prompt:
                self._prompt_history.append(prompt)
        else:
            self._prompt_history.append(prompt)
        self._prompt_history_index = len(self._prompt_history)
        self._save_prompt_history()

    def _browsing_prompt_history(self) -> bool:
        return self._prompt_history_index < len(self._prompt_history)

    def _prompt_on_first_line(self) -> bool:
        return int(self._request_text.text.index('insert').split('.')[0]) == 1

    def _prompt_on_last_line(self) -> bool:
        insert_line = int(self._request_text.text.index('insert').split('.')[0])
        end_line = int(self._request_text.text.index('end-1c').split('.')[0])
        return insert_line == end_line

    def _set_request_prompt(self, text: str):
        text_widget = self._request_text.text
        text_widget.replace('1.0', tk.END, text)
        text_widget.mark_set('insert', tk.END)
        text_widget.see(tk.END)

    def _show_previous_prompt(self, event):
        if event.state & 0x0004:
            return
        if str(self._request_text.text.cget('state')) == tk.DISABLED:
            return 'break'
        if not self._browsing_prompt_history() and not self._prompt_on_first_line():
            return
        if self._prompt_history_index == len(self._prompt_history):
            self._prompt_history_draft = self._request_text.text.get('1.0', 'end-1c')
        if self._prompt_history_index > 0:
            self._prompt_history_index -= 1
            self._set_request_prompt(self._prompt_history[self._prompt_history_index])
        return 'break'

    def _show_next_prompt(self, event):
        if event.state & 0x0004:
            return
        if str(self._request_text.text.cget('state')) == tk.DISABLED:
            return 'break'
        if not self._browsing_prompt_history() and not self._prompt_on_last_line():
            return
        if self._prompt_history_index < len(self._prompt_history) - 1:
            self._prompt_history_index += 1
            self._set_request_prompt(self._prompt_history[self._prompt_history_index])
        elif self._prompt_history_index == len(self._prompt_history) - 1:
            self._prompt_history_index = len(self._prompt_history)
            self._set_request_prompt(self._prompt_history_draft)
        return 'break'

    def _request_initial_dir(self) -> str:
        return self._get_cwd() or os.getcwd()

    def _insert_or_replace_request_text(self, text: str):
        text_widget = self._request_text.text
        try:
            selection_start = text_widget.index('sel.first')
            selection_end = text_widget.index('sel.last')
        except tk.TclError:
            selection_start = selection_end = None
        if selection_start and selection_end:
            text_widget.replace(selection_start, selection_end, text)
        else:
            text_widget.insert('insert', text)

    def _request_insert_directory_path(self):
        directory = _filedialog.open_directory_dialog(initialdir=self._request_initial_dir())
        if directory is None:
            return
        self._insert_or_replace_request_text(_textprocessing.shell_quote(directory))

    def _request_insert_file_path(self):
        path = _filedialog.open_file_dialog(initialdir=self._request_initial_dir())
        if path is None:
            return
        self._insert_or_replace_request_text(_textprocessing.shell_quote(path))

    def _request_insert_file_path_save(self):
        path = _filedialog.open_file_save_dialog(initialdir=self._request_initial_dir())
        if path is None:
            return
        self._insert_or_replace_request_text(_textprocessing.shell_quote(path))

    def _request_cut(self):
        self._request_text.text.event_generate('<<Cut>>')

    def _request_copy(self):
        self._request_text.text.event_generate('<<Copy>>')

    def _request_paste(self):
        self._request_text.text.event_generate('<<Paste>>')

    def _request_delete(self):
        try:
            self._request_text.text.delete('sel.first', 'sel.last')
        except tk.TclError:
            pass

    def _request_select_all(self):
        self._request_text.text.event_generate('<<SelectAll>>')

    def _update_request_context_menu(self):
        text_widget = self._request_text.text
        disabled = str(text_widget.cget('state')) == tk.DISABLED
        try:
            text_widget.index('sel.first')
            has_selection = not disabled
        except tk.TclError:
            has_selection = False
        has_clipboard = False
        if not disabled:
            try:
                self.clipboard_get()
                has_clipboard = True
            except tk.TclError:
                pass
        for label, enabled in (
            ('Cut', has_selection),
            ('Copy', has_selection),
            ('Paste', has_clipboard),
            ('Delete', has_selection),
        ):
            self._request_context_menu.entryconfigure(
                label, state=tk.NORMAL if enabled else tk.DISABLED)
        self._request_context_menu.entryconfigure(
            'Select All', state=tk.NORMAL if not disabled else tk.DISABLED)
        self._request_context_menu.entryconfigure(
            'Insert Path', state=tk.NORMAL if not disabled else tk.DISABLED)

    def _create_request_context_menu(self) -> tk.Menu:
        menu = _thememenu.ThemeMenu(self._request_text, tearoff=0)
        menu.add_command(label='Cut', accelerator='Ctrl+X', command=self._request_cut)
        menu.add_command(label='Copy', accelerator='Ctrl+C', command=self._request_copy)
        menu.add_command(label='Paste', accelerator='Ctrl+V', command=self._request_paste)
        menu.add_command(label='Delete', accelerator='DEL', command=self._request_delete)
        menu.add_command(label='Select All', accelerator='Ctrl+A', command=self._request_select_all)
        menu.add_separator()
        path_submenu = _thememenu.ThemeMenu(menu, tearoff=0)
        path_submenu.add_command(
            label='File Path (Open)', command=self._request_insert_file_path)
        path_submenu.add_command(
            label='File Path (Save)', command=self._request_insert_file_path_save)
        path_submenu.add_command(
            label='Directory Path', command=self._request_insert_directory_path)
        menu.add_cascade(label='Insert Path', menu=path_submenu)
        menu.configure(postcommand=self._update_request_context_menu)
        return menu

    def _show_request_context_menu(self, event):
        self._request_text.text.focus_set()
        try:
            self._request_context_menu.tk_popup(event.x_root, event.y_root)
        finally:
            self._request_context_menu.grab_release()

    def _log_copy(self):
        text_widget = self._log_text.text
        try:
            if text_widget.tag_ranges(tk.SEL):
                selected = text_widget.get(tk.SEL_FIRST, tk.SEL_LAST)
                text_widget.clipboard_clear()
                text_widget.clipboard_append(selected)
        except tk.TclError:
            pass

    def _log_select_all(self):
        text_widget = self._log_text.text
        if not text_widget.get('1.0', 'end-1c'):
            return
        text_widget.focus_set()
        text_widget.tag_remove(tk.SEL, '1.0', tk.END)
        text_widget.tag_add(tk.SEL, '1.0', 'end-1c')
        text_widget.mark_set('insert', '1.0')
        text_widget.see('insert')

    def _update_log_context_menu(self):
        text_widget = self._log_text.text
        has_selection = bool(text_widget.tag_ranges(tk.SEL))
        has_content = bool(text_widget.get('1.0', 'end-1c'))
        self._log_context_menu.entryconfigure(
            'Copy', state=tk.NORMAL if has_selection else tk.DISABLED)
        self._log_context_menu.entryconfigure(
            'Select All', state=tk.NORMAL if has_content else tk.DISABLED)

    def _create_log_context_menu(self) -> tk.Menu:
        menu = _thememenu.ThemeMenu(self._log_text, tearoff=0)
        menu.add_command(label='Copy', accelerator='Ctrl+C', command=self._log_copy)
        menu.add_command(label='Select All', accelerator='Ctrl+A', command=self._log_select_all)
        menu.configure(postcommand=self._update_log_context_menu)
        return menu

    def _show_log_context_menu(self, event):
        self._log_text.text.focus_set()
        try:
            self._log_context_menu.tk_popup(event.x_root, event.y_root)
        finally:
            self._log_context_menu.grab_release()

    def _syntax_color(self, *tags: str) -> str:
        fallback = self._log_text.text.cget('fg')
        editor = getattr(self.master, '_input_text', None)
        if editor is None or not getattr(editor, '_highlighting', False):
            return fallback
        for tag in tags:
            try:
                color = editor.text.tag_cget(tag, 'foreground')
            except tk.TclError:
                continue
            if color:
                return color
        return fallback

    def _bordered_text(self):
        """A scrolled text with a 1px edge, so the box reads against the dialog."""
        border = tk.Frame(self, borderwidth=0, highlightthickness=1, takefocus=0)
        scrolled = _scrolledtext.ScrolledText(border)
        scrolled.pack(fill=tk.BOTH, expand=True)
        return border, scrolled

    def _paint_text_border(self, border):
        edge = _themedialog.edge()
        fill = _themedialog.background()
        if edge and fill:
            border.configure(
                background=fill,
                highlightbackground=edge,
                highlightcolor=edge,
                highlightthickness=1,
                borderwidth=0,
            )
            return
        _appearance.configure_viewport(border)

    def _theme_text_boxes(self):
        if not self.winfo_exists():
            return
        for border in (self._request_border, self._log_border):
            self._paint_text_border(border)
        for text in (self._request_text.text, self._log_text.text):
            try:
                text.configure(insertbackground=text.cget('fg'))
            except tk.TclError:
                return
        log = self._log_text.text
        log.tag_configure(
            'assistant_thought',
            foreground=self._syntax_color('Token.Comment.Single', 'Token.Comment'))
        log.tag_configure(
            'assistant_talk',
            foreground=self._syntax_color('Token.Literal.String.Double', 'Token.Literal.String'))
        log.tag_configure(
            'assistant_tool',
            foreground=self._syntax_color('Token.Name.Builtin'))

    def _add_embed_model(self, spec: str, label: str):
        if _catalog.is_downloaded(spec):
            label += ' (downloaded)'
        self._embed_specs.append(spec)
        self._embed_labels.append(label)

    def _selected_embed_model(self) -> str:
        label = self._embed_var.get()
        if label in self._embed_labels:
            return self._embed_specs[self._embed_labels.index(label)]
        return _catalog.DEFAULT_EMBED_MODEL

    def _add_model(self, spec: str, label: str):
        if _catalog.is_downloaded(spec):
            label += ' (downloaded)'
        self._model_specs.append(spec)
        self._model_labels.append(label)

    def _selected_model(self) -> str:
        label = self._model_var.get()
        if label in self._model_labels:
            return self._model_specs[self._model_labels.index(label)]
        return _catalog.DEFAULT_CHAT_MODEL

    def _log(self, line: str):
        if not line.endswith('\n'):
            line += '\n'
        self._write_status(line, stream='status')

    def _write_status(self, data: str, stream: str = 'stderr'):
        self._log_text.text.configure(state=tk.NORMAL)
        self._log_terminal.write(data, stream=stream)
        self._log_text.text.see(tk.END)
        self._log_text.text.configure(state=tk.DISABLED)

    def _clear_log(self):
        self._log_text.text.configure(state=tk.NORMAL)
        self._log_text.text.delete('1.0', tk.END)
        self._log_terminal.reset()
        self._log_text.text.configure(state=tk.DISABLED)

    def _set_running(self, running: bool):
        self._generate_button.configure(state=tk.DISABLED if running else tk.NORMAL)
        self._cancel_button.configure(state=tk.NORMAL if running else tk.DISABLED)
        self._request_text.text.configure(state=tk.DISABLED if running else tk.NORMAL)

    def _sync_edit_mode(self, *_):
        editing = bool(self._edit_var.get())
        _remember(_SETTINGS_EDIT, editing)
        self._intro_task.configure(text=_request_intro_task(editing))
        if self._process is None:
            self._generate_button.configure(text='Edit' if editing else 'Generate')

    def _command(self, edit_path: str | None = None) -> list[str]:
        # Without --no-stdin, dgenerate runs piped stdin as a config instead of leaving it for the assistant.
        command = [self._dgenerate_exe, '--no-stdin']
        if self._get_offline():
            command.append('--offline-mode')
        command += ['--sub-command', 'assistant', '--model', self._selected_model(),
                    '--embed-model', self._selected_embed_model(),
                    '--ctx', str(self._selected_ctx()),
                    '--progress-plain', _PROGRESS_PLAIN,
                    '--progress-thought', _PROGRESS_THOUGHT,
                    '--progress-talk', _PROGRESS_TALK,
                    '--progress-tool', _PROGRESS_TOOL]
        if edit_path:
            command += ['--edit', edit_path]
        if self._think_var.get():
            command += ['--think', '--reasoning-effort', self._selected_effort()]
        if self._debug_var.get():
            command.append('--debug')
        return command

    def _clear_edit_file(self):
        path = self._edit_file
        self._edit_file = None
        if path:
            try:
                os.unlink(path)
            except OSError:
                pass

    def _selected_ctx(self) -> int:
        return ctx_value(self._ctx_var.get())

    def _set_default_ctx(self):
        self._ctx_var.set(str(_DEFAULT_CTX))

    def _set_max_ctx(self):
        self._ctx_var.set(str(_MAX_CTX))

    def _on_ctx_changed(self, *_):
        self._update_ctx_vram()
        self._remember_ctx()

    def _update_ctx_vram(self):
        self._ctx_vram_var.set(_catalog.format_context_vram(self._selected_ctx()))

    def _remember_ctx(self):
        raw = self._ctx_var.get().strip()
        value = ctx_value(raw)
        if raw != str(value):
            return
        _remember(_SETTINGS_CTX, value)

    def _remember_think(self, *_):
        _remember(_SETTINGS_THINK, bool(self._think_var.get()))
        self._set_effort_enabled()

    def _set_effort_enabled(self):
        self._effort_combo.configure(state='readonly' if self._think_var.get() else tk.DISABLED)

    def _selected_effort(self) -> str:
        label = self._effort_var.get()
        for name, text in _EFFORT_LABELS.items():
            if text == label:
                return name
        return _catalog.DEFAULT_REASONING_EFFORT

    def _generate(self):
        if self._process is not None or self._preparing:
            return
        request = self._request_text.text.get('1.0', 'end-1c').strip()
        if not request:
            self._request_text.text.focus_set()
            return

        self._append_prompt_history(request)

        edit_path = None
        if self._edit_var.get():
            editor = self._get_editor().replace('\r\n', '\n').strip()
            if not editor:
                self._log('Edit mode is on, but the editor is empty.')
                self._request_text.text.focus_set()
                return
            fd, edit_path = tempfile.mkstemp(suffix='.dgen', prefix='dgenerate-edit-')
            with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as handle:
                handle.write(editor)
                if not editor.endswith('\n'):
                    handle.write('\n')
            self._edit_file = edit_path

        cwd = self._get_cwd() or os.getcwd()
        self._preparing = True
        self._launch_token += 1
        token = self._launch_token
        self._clear_log()
        self._set_running(True)

        def launch():
            if token != self._launch_token:
                return
            self._preparing = False
            self._launch(request, edit_path, cwd)

        if self._release_shell_memory is None or not self._free_shell_var.get():
            launch()
            return
        self._log(_FREE_SHELL_MESSAGE)
        self._release_shell_memory(launch)

    def _launch(self, request: str, edit_path: str | None, cwd: str):
        env = os.environ.copy()
        env['PYTHONIOENCODING'] = 'utf-8'
        env['PYTHONUNBUFFERED'] = '1'
        env['COLUMNS'] = '80'

        kwargs = {}
        if platform.system() == 'Windows':
            kwargs['creationflags'] = subprocess.CREATE_NO_WINDOW

        self._stdout_chunks = []
        self._stderr_queue = queue.Queue()

        try:
            # The request goes through stdin so no part of it is parsed as an option.
            self._process = subprocess.Popen(
                self._command(edit_path), cwd=cwd, env=env,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kwargs)
        except OSError as e:
            self._clear_edit_file()
            self._set_running(False)
            self._log(f'Could not start dgenerate: {e}')
            return

        process = self._process
        process.stdin.write(request.encode('utf-8'))
        process.stdin.close()

        def read_stdout():
            self._stdout_chunks.append(process.stdout.read())

        def read_stderr():
            # Break on carriage return so a tqdm bar is delivered on each redraw, not only when it finishes.
            reader = _files.TerminalLineReader(process.stderr)
            while True:
                line = reader.readline()
                if not line:
                    break
                self._stderr_queue.put(line.decode('utf-8', errors='replace'))

        self._readers = [threading.Thread(target=read_stdout, daemon=True),
                         threading.Thread(target=read_stderr, daemon=True)]
        for reader in self._readers:
            reader.start()

        self.after(_POLL_MS, self._poll)

    def _drain_stderr(self):
        while True:
            try:
                self._write_status(self._stderr_queue.get_nowait())
            except queue.Empty:
                break

    def _poll(self):
        if self._process is None:
            return
        self._drain_stderr()
        if self._process.poll() is None or any(r.is_alive() for r in self._readers):
            self.after(_POLL_MS, self._poll)
            return

        self._drain_stderr()
        return_code = self._process.returncode
        self._process = None
        self._clear_edit_file()
        self._set_running(False)
        self._sync_edit_mode()

        config = b''.join(self._stdout_chunks).decode('utf-8', errors='replace').replace('\r\n', '\n')
        if return_code == 0 and config.strip():
            self._populate(config)
            self._log('The config script is in the input pane.')
        else:
            self._log(f'The assistant failed (return code {return_code}).')

    def _kill(self):
        if self._process is None:
            return
        try:
            parent = psutil.Process(self._process.pid)
            for child in parent.children(recursive=True):
                child.kill()
            parent.kill()
        except psutil.NoSuchProcess:
            pass
        self._process = None

    def _cancel(self):
        self._launch_token += 1
        self._preparing = False
        self._kill()
        self._clear_edit_file()
        self._set_running(False)
        self._sync_edit_mode()
        self._log('Cancelled.')

    def destroy(self):
        self._launch_token += 1
        self._preparing = False
        _themetext.unlisten(self._theme_text_boxes)
        self._kill()
        self._clear_edit_file()
        super().destroy()


def release_shell_device_cache(procmon, schedule, done) -> None:
    """
    Ask the shell to drop every cached model off the GPU, then call ``done``.

    ``\\clear_device_cache`` with no device clears every GPU cache, then
    ``\\clear_object_cache`` drops the CPU-side model cache. A following
    ``\\print`` is how this process knows the shell has finished; that line is
    not written to the console. If the shell is gone, ``done`` runs immediately
    so the assistant is not left waiting.
    """
    process = getattr(procmon, 'process', None)
    pipe = getattr(procmon, 'stdin_pipe', None)
    if process is None or pipe is None or process.poll() is not None:
        done()
        return

    marker = f'dgenerate-device-cache-cleared-{uuid.uuid4().hex}'
    previous = procmon.stdout_callback
    state = {'done': False}

    def finish():
        if state['done']:
            return
        state['done'] = True
        if procmon.stdout_callback is wrapped:
            procmon.stdout_callback = previous
        done()

    def wrapped(data):
        text = data.decode('utf-8', errors='replace') if isinstance(data, (bytes, bytearray)) else str(data)
        if marker in text:
            finish()
            return
        previous(data)

    def poll():
        if state['done']:
            return
        current = getattr(procmon, 'process', None)
        if current is not process or current is None or current.poll() is not None:
            finish()
            return
        schedule(200, poll)

    procmon.stdout_callback = wrapped
    try:
        pipe.write(
            f'\\clear_device_cache\n\\clear_object_cache\n\\print {marker}\n\n'.encode('utf-8'))
    except Exception:
        finish()
        return
    schedule(200, poll)


def request_config(master,
                   populate: typing.Callable[[str], None],
                   dgenerate_exe: str,
                   get_cwd: typing.Callable[[], str | None],
                   get_offline: typing.Callable[[], bool],
                   get_editor: typing.Callable[[], str],
                   release_shell_memory: typing.Callable[[typing.Callable[[], None]], None] | None = None):
    """
    Open the assistant dialog, or focus it if it is already open.

    :param master: The console window.
    :param populate: Receives the generated config.
    :param dgenerate_exe: The dgenerate executable to run the assistant sub-command with.
    :param get_cwd: Returns the directory the config will run from.
    :param get_offline: Returns whether the console is in offline mode.
    :param get_editor: Returns the config currently in the editor.
    :param release_shell_memory: Called with a continuation that starts the
        assistant. The console uses this to run ``\\clear_device_cache`` and
        ``\\clear_object_cache`` in the shell first, so models already loaded
        are gone before xllamacpp loads. The form can skip this when its
        free-shell-memory option is off.
    """
    return _util.create_singleton_dialog(
        master=master,
        dialog_class=_AssistantForm,
        state=_dialog_state,
        dialog_kwargs={'populate': populate,
                       'dgenerate_exe': dgenerate_exe,
                       'get_cwd': get_cwd,
                       'get_offline': get_offline,
                       'get_editor': get_editor,
                       'release_shell_memory': release_shell_memory}
    )
