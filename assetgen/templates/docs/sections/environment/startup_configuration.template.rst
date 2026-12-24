Startup Configuration
=====================

dgenerate supports automatic execution of a startup configuration file located at ``~/.dgenerate/init.dgen``
(on Windows: ``%USERPROFILE%\.dgenerate\init.dgen``).

This file is executed every time dgenerate starts up, before processing any user commands. It can be used to:

* Set environment variables using the ``\env`` directive 
* Import plugins with ``\import_plugins``
* Set up any other initialization logic

Example ``~/.dgenerate/init.dgen`` for setting environment variables:

.. code-block:: jinja

    # Cache directories
    \env DGENERATE_CACHE=/path/to/my/cache
    \env HF_HOME=/path/to/hf/cache
    
    # Authentication tokens
    \env HF_TOKEN=your_huggingface_token_here
    \env CIVIT_AI_TOKEN=your_civitai_token_here
    
    # Performance and behavior
    \env DGENERATE_TORCH_COMPILE=1
    \env DGENERATE_FORCE_TQDM=1

    # Never download anything, the same as passing --offline-mode every time.
    # \env DGENERATE_OFFLINE_MODE=1

    # Web cache expiry. The default keeps model files and expires every other file after 12 hours.
    # "models;forever,images;days=1,videos;days=2,.png;hours=1,other;hours=12"
    \env DGENERATE_WEB_CACHE_EXPIRY_DELTA=models;forever,other;hours=12

    # Interrupted downloads of files kept forever. One interval, not a rule list.
    \env DGENERATE_WEB_CACHE_PARTIAL_EXPIRY_DELTA=hours=12

Quote a value that contains spaces, for example ``\env DGENERATE_CACHE="D:\My Cache\dgenerate"``.
Backslashes are always literal, and single quotes prevent environmental variable expansion.

The web cache is set up after ``init.dgen`` has been executed, so its settings apply before any
expired file is removed. If ``init.dgen`` itself downloads files, for example with ``\download``,
set these variables above that line. An expiry value that cannot be parsed stops dgenerate with an error.
See `File Cache Control`_.

``DGENERATE_OFFLINE_MODE`` set to ``1``, ``true``, ``yes``, or ``on`` is the same as passing ``--offline-mode`` to
every ``dgenerate`` command. It is read when dgenerate starts, from ``init.dgen`` or from your system or shell
environment, and changing it with ``\env`` in any other config has no effect on the running process.

The ``~/.dgenerate/`` directory and a default ``init.dgen`` file are created automatically when 
dgenerate runs for the first time. The default file contains helpful comments and examples.

If there are any other errors executing the ``init.dgen`` file, warnings will be logged but dgenerate
will continue to start normally.