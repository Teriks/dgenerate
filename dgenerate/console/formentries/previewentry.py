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

import tkinter as tk
import tkinter.ttk as ttk

import dgenerate.console.formentries.entry as _entry
import dgenerate.console.resources as _resources
from dgenerate.console.spinbox import IntSpinbox

_HELP = (
    'Show a live preview while the generation denoises. '
    'The number is how many scheduler steps pass between refreshes. '
    '1 refreshes every step.'
)


class _PreviewEntry(_entry._Entry):
    """Checkbox that inserts ``--preview``, with a spinbox for the step interval."""

    NAME = 'preview'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, widget_rows=1)

        if self.arg is None:
            self.arg = '--preview'

        self.bool_var = tk.BooleanVar(value=self.config.get('default', False))
        self.steps_var = tk.StringVar(value=str(self.config.get('steps', 1)))

        self.label_widget = ttk.Label(
            self.master,
            text=self.get_label('Preview') + ' Every N Steps (int)',
            anchor='e')
        self.label_widget.grid(row=self.row, column=0, padx=_entry.ROW_XPAD, sticky='e')

        # The checkbox stays at the left of the value column, where the other
        # checkboxes sit. The spinbox fills the rest of that column, and the
        # spin buttons stay in the button column with every other spinbox.
        field = ttk.Frame(self.master)
        field.grid(row=self.row, column=1, sticky='ew')
        field.columnconfigure(1, weight=1)

        self.checkbox = ttk.Checkbutton(field, variable=self.bool_var)
        self.steps_entry = IntSpinbox(field, textvariable=self.steps_var, from_=1)
        self.spin_buttons = self.steps_entry.create_spin_buttons(self.master)

        self.checkbox.grid(row=0, column=0, sticky='w')
        self.steps_entry.grid(row=0, column=1, padx=(4, _entry.ROW_XPAD[1]), sticky='ew')
        self.spin_buttons.grid(row=self.row, column=2, sticky='w')

        self.bool_var.trace_add('write', lambda *_args: self._sync_steps())
        self.steps_var.trace_add('write', lambda *_args: self.valid())
        self._sync_steps()

    def is_active(self):
        return self.bool_var.get()

    def is_valid(self):
        if not self.bool_var.get():
            return True
        return self.steps_entry.is_valid()

    def invalid(self):
        if not self.steps_entry.is_valid():
            _entry.invalid_colors(self.steps_entry)

    def valid(self):
        if self.steps_entry.is_valid():
            _entry.valid_colors(self.steps_entry)

    def sync_widget_states(self):
        self._sync_steps()

    def _sync_steps(self):
        state = tk.NORMAL if self.bool_var.get() else tk.DISABLED
        self.steps_entry.configure(state=state)
        for child in self.spin_buttons.winfo_children():
            child.configure(state=state)
        self.valid()

    def template(self, content):
        replacement = ''
        if self.bool_var.get():
            steps = self.steps_var.get().strip()
            if not steps or steps == '1':
                replacement = self.arg
            else:
                replacement = f'{self.arg} {steps}'
        return _entry.replace_first(content, self.placeholder, replacement)

    def install_argument_help(self) -> None:
        help_text = _resources.get_dgenerate_arguments().get(self.arg) or _HELP
        _entry._bind_argument_help(self.label_widget, self.arg, help_text, self.form)
