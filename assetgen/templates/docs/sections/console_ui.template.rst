Console UI
==========

.. image:: https://raw.githubusercontent.com/Teriks/dgenerate-readme-embeds/master/ui6.gif
   :alt: console ui

You can launch a cross platform Tkinter GUI for interacting with a
live dgenerate process using ``dgenerate --console`` or via the optionally
installed desktop shortcut on Windows.

This provides a basic REPL for the dgenerate config language utilizing
a ``dgenerate --shell`` subprocess to act as the live interpreter, it
also features full context aware syntax highlighting for the dgenerate
config language.

It can be used to work with dgenerate without encountering the startup
overhead of loading large python modules for every command line invocation.

The GUI console supports command history via the up and down arrow keys as a
normal terminal would, optional multiline input for sending multiline commands / configuration
to the shell. And various editing niceties such as GUI file / directory path insertion,
the ability to insert templated command recipes for quickly getting started and getting results,
and a selection menu for inserting karras schedulers by name.

Also supported is the ability to view the latest image as it is produced by ``dgenerate`` or
``\image_process`` via an image pane or standalone window.

``--preview`` and the recipe Preview control open a live denoising window
while a generation is running. That window is separate from the finished
output pane.

The recipe form can edit ``--sigmas`` and ``--timesteps`` schedules. File →
Transpile writes a config out as Python. The Assistant menu writes a config
from a plain language request with a local Qwen model; that needs the
``xllamacpp`` extra.

The image viewer features bounding box and coordinate selection which can be helpful for
interactive use, as well as loading arbitrary images, and a few other helpful things such as the
ability to show the current image file in the system's file explorer,
all via the right click context menu.

Vulkan is the default preview on Windows and Linux when the
``console_ui_vulkan`` extra is installed. On macOS the preview is Metal,
using the system Metal framework, and it does not need an extra.
``DGENERATE_CONSOLE_UI_METAL=0`` leaves macOS on Vulkan when
``DGENERATE_CONSOLE_UI_VULKAN=1`` and that extra is installed, and
otherwise on the plain Tk canvas. ``DGENERATE_CONSOLE_UI_VULKAN=0``
selects OpenGL on Windows and Linux when ``console_ui_opengl`` is
installed, or the plain Tk canvas when it is not.
``DGENERATE_CONSOLE_UI_OPENGL=0`` disables the OpenGL viewer on its
own. The plain Tk canvas does not play video. Linux presents through
X11, including a Wayland desktop that is running the window under
XWayland. macOS Vulkan, when selected, presents through MoltenVK.

The Metal, Vulkan, and OpenGL previews play finished animations (GIF, WebP, APNG, and
MP4, including audio). Move the pointer over the picture to show the timeline
under it. The picture stays above that bar. The bar has a play button, a scrub
track, elapsed time, duration, a loop button, a speaker button, and a volume slider. The
speaker draws sound waves while audio is on, and a red X while muted. Click it
to mute or unmute. Drag the slider to set the loudness; raising it above zero
turns mute off. Space pauses and resumes.

Zoom and pan in those previews are hardware accelerated. (Mouse Wheel or
Ctrl+/Ctrl-), (Ctrl+LeftClick or Middle Click), respectively. The Metal
preview pans with Cmd+LeftClick instead of Ctrl+LeftClick.

The console UI always starts in single line entry mode (terminal mode), multiline input mode
is activated via the insert key (``Command+i`` on macOS) and indicated by the presence of line numbers, you must
deactivate this mode to submit commands via the enter key, however you can use the run button from the run menu
(or ``Ctrl+Space``, ``Command+r`` on macOS) to run code in this mode. You cannot page through command history in this mode, and code will remain in the
console input pane upon running it making the UI function more like a code editor than a terminal.

The console can be opened with a file loaded in multiline input mode
by using the command: ``dgenerate --console filename.dgen``

``Ctrl+Q`` can be used in the input pane for killing and then restarting the background interpreter process.

``Ctrl+F`` (find) is supported for both the input and output panes, ``Ctrl+R`` (find/replace) is supported
for the input pane.

All common text editing features that you would expect to find in a basic text editor are present,
as well as python regex support for find / replace, with group substitution supporting the syntax
``\n`` or ``\{n}`` where ``n`` is the match group number.

Scroll back history in the output window is currently limited to 10000 lines however the console
app itself echoes all ``stdout`` and ``stderr`` of the interpreter, so you can save all output to a log
file via file redirection if desired when launching the console from the terminal.

This can be configured by setting the environmental variable ``DGENERATE_CONSOLE_MAX_SCROLLBACK=10000``

Command history is currently limited to 500 commands, multiline commands are also
saved to command history.  The command history file is stored at ``~/.dgenerate/console_history.json``,
on Windows this equates to ``%USERPROFILE%\.dgenerate\console_history.json``

This can be configured by setting the environmental variable ``DGENERATE_CONSOLE_MAX_HISTORY=500``

Any UI settings that persist on startup are stored in ``~/.dgenerate/console_settings.json`` or
on Windows ``%USERPROFILE%\.dgenerate\console_settings.json``

If you have existing console settings or history files in the old locations
(``~/.dgenerate_console_settings`` and ``~/.dgenerate_console_history``), they will be
automatically migrated to the new locations when the console UI starts. The old files
will be removed after successful migration.

