File Cache Control
==================

The base directory for files cached by dgenerate can be controlled with the environmental
variable ``DGENERATE_CACHE``, which defaults to: ``~/.cache/dgenerate``, on Windows this equates
to: ``%USERPROFILE%\.cache\dgenerate``.


Web Cache
---------

dgenerate will cache downloaded non hugging face models, downloaded ``--image-seeds`` files,
files downloaded by the ``\download`` directive, ``download`` template function, and downloaded
files used by image processors in the directory ``$DGENERATE_CACHE/web``. A model
argument or a ``\download`` URL that is a Hugging Face ``/blob/`` or ``/resolve/`` link is stored in
the Hugging Face cache instead, and a download given an output path is written to that path.

Files are cleared from the web cache automatically after an expiry time upon running dgenerate or
when downloading additional files. The default is ``models;forever,other;hours=12``: model files
are kept, and every other file is removed after 12 hours.

This can be controlled with the environmental variable ``DGENERATE_WEB_CACHE_EXPIRY_DELTA``.

The value is either one expiry interval for every cached file, or a comma-separated list of rules.
Intervals use the named arguments of Python's
`datetime.timedelta <https://docs.python.org/3/library/datetime.html#timedelta-objects>`_ class,
separated by semicolons. This is the same syntax accepted by
:py:func:`dgenerate.textprocessing.parse_timedelta`.

For example: ``DGENERATE_WEB_CACHE_EXPIRY_DELTA="days=5;hours=6"``

Specifying ``"forever"`` or an empty string disables cache expiration for every downloaded file.

A rule list gives different intervals to different kinds of files. Each rule is a selector,
a semicolon, and an interval:

``DGENERATE_WEB_CACHE_EXPIRY_DELTA="models;forever,images;days=1,videos;days=2,.png;hours=1,other;hours=12"``

* ``models`` matches every model file dgenerate can open: ``.safetensors``, ``.gguf``,
  ``.pt``, ``.pth``, ``.bin``, ``.ckpt``, ``.param``, ``.yaml``, and ``.yml``.
* ``images`` matches every image format dgenerate can read.
* ``videos`` matches every video format dgenerate can read.
* An extension such as ``.png`` matches that extension and overrides ``models``, ``images``,
  and ``videos`` for it. Several timedelta arguments are written with semicolons, for example
  ``.jpg;days=1;hours=6``.
* ``other`` matches files that no other rule matched.

A file that matches no rule is left in the cache. ``other`` is how those files receive an expiry.
When a file matches more than one of ``models``, ``images``, and ``videos``, the earliest of
those rules is used.

When ``DGENERATE_WEB_CACHE_EXPIRY_DELTA`` is a rule list, an interrupted download whose finished
file would be kept forever by a rule is removed after ``DGENERATE_WEB_CACHE_PARTIAL_EXPIRY_DELTA``.
The default is ``hours=12``. The value is one interval, such as ``days=2`` or ``days=1;hours=6``, and a rule list is not accepted.
``forever`` or an empty string keeps that partial. Other interrupted downloads follow the
rule for their finished file. When one interval is set for every file, interrupted downloads
use that interval, and ``forever`` keeps them.

spaCy Model Cache
-----------------

spaCy models that need to be downloaded by dgenerate for NLP tasks are stored under ``$DGENERATE_CACHE/spacy``.

These models are not stored in the python environment's ``site-packages`` as is normal for spaCy.

spaCy relies on ``pip`` to install these models, which are packaged as wheel files.

Instead of being installed by ``pip``, the models are extracted into this directory by dgenerate and loaded
directly.


Hugging Face Cache
------------------

Files downloaded from huggingface by the diffusers/huggingface_hub library are cached under
``HF_HOME`` when that variable is set. Otherwise the cache is
``$XDG_CACHE_HOME/huggingface`` when ``XDG_CACHE_HOME`` is set, and
``~/.cache/huggingface/`` when it is not. On Windows, with those variables unset,
that default is ``%USERPROFILE%\.cache\huggingface\``.

This is controlled by the environmental variable ``HF_HOME``

In order to specify that all large model files be stored in another location,
for example on another disk, simply set ``HF_HOME`` to a new path in your environment.

You can read more about environmental variables that affect huggingface libraries on this
`huggingface documentation page <https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables>`_.


Checkpoint Conversion Cache
---------------------------

In order to support quantization on single-file checkpoints from sources such as CivitAI, or
in the case of quantization with LoRAs and ``--lora-disk-fuse``, dgenerate will load and then save the checkpoint
sub-modules into diffusers format to an on disk cache before reloading them with
quantization pre-processing applied.

In the case of single file checkpoints, this is just to get the checkpoint into diffusers
format so that it can be processed by the auto quantizer, when LoRAs are involved, the
LoRAs are first merged into the applicable checkpoint sub-modules at the desired scale
values before being saved in diffusers format.

For LoRAs, this process allows for improved numerical stability, LoRAs are first
merged with the applicable checkpoint sub-modules in original precision before
the quantization pre-process occurs. If you change your LoRA scale values,
this will equate to a cache miss, and the merge and save process will be repeated
for the new scale values.

These converted module checkpoints exist in the directory ``$DGENERATE_CACHE/diffusers_converted``.

They are not removed automatically, and will remain on disk until you manually delete them
similar to the huggingface cache. If you use quantization with many different LoRAs or LoRA
scale values, this directory can grow large over time.
