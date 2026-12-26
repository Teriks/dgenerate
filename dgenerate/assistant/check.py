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

"""
Validate a dgenerate config without loading any models.

The config runs through dgenerate's own batch processor, so templates,
directives, and line continuations are handled exactly as dgenerate handles
them. Invocations are captured instead of executed and then validated with
dgenerate's argument parser. Directives with side effects are replaced by
no-ops.

Run as ``python -m dgenerate.assistant.check config.dgen`` in the directory the
config will run from. Prints a JSON report on stdout.
"""

import contextlib
import inspect
import io
import json
import os
import re
import sys

import collections.abc

from dgenerate.assistant.corpus import media_kind

# Secrets the checker must not copy into assistant-facing reports.
_SECRET_ENV_VARS = (
    'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'HUGGINGFACE_HUB_TOKEN', 'HF_API_TOKEN',
    'CIVIT_AI_TOKEN', 'CIVITAI_TOKEN',
)
_SECRET_ENV_NAME = re.compile(r'(?:^|_)(?:TOKEN|SECRET|PASSWORD|API_KEY)$', re.IGNORECASE)
_CENSORED = '***'
_MIN_SECRET_LEN = 4
_TOOL_RUN_DIR: str | None = None

# Directives that may run during validation. Everything else is a no-op, including
# \cd, \pushd, \popd, \import, \env, \assistant, \quantize, \to_diffusers,
# \kernel_warmup, and any plugin directive that mutates the process.
_SAFE_DIRECTIVES = frozenset({
    'help', 'templates_help', 'directives_help', 'functions_help',
    'quantizer_help', 'image_processor_help', 'latents_processor_help',
    'prompt_weighter_help', 'prompt_upscaler_help',
    'pwd', 'ls', 'list_object_caches', 'download', 'image_process',
})

# Transformer pipelines that accept a .gguf file as the model path.
_GGUF_AS_MODEL_TYPES = frozenset({
    'sd3', 'sd3-pix2pix', 'flux', 'flux-fill', 'flux-kontext', 'flux2', 'flux2-klein-kv',
    'flux3', 'z-image', 'z-image-omni', 'qwen-image', 'qwen-image-edit', 'qwen-image-layered',
    'qwen-image-21', 'krea2', 'kandinsky5-image', 'kandinsky5-video', 'kandinsky6-video',
    'hydit', 'hyimage-21', 'hyimage-21-refiner', 'minimax-h3-image', 'minimax-h3-video',
    'ltx2', 'ltx-video', 'wan', 'wan-animate', 'wan-animate-2', 'hyvideo-15', 'motif-video',
})

_ASSIGN_DIRECTIVE = re.compile(
    r'^[ \t]*\\(set[ep]?|gen_seeds|download)[ \t]+(\w+)', re.MULTILINE)
_FOR_VAR = re.compile(r'\{%[ \t]+for[ \t]+(\w+)[ \t]+in[ \t]+')
_JINJA_EXPR = re.compile(r'\{\{(.*?)\}\}', re.DOTALL)
# Official in-block form: {{ '{{ name }}' }} or {{ '{{ quote(name) }}' }} renders
# to {{ name }} after the continuation, so \set in the block is visible.
_DELAYED_ESCAPE = re.compile(
    r"""\{\{[ \t]*(['\"])\{\{.*?\}\}[ \t]*\1[ \t]*\}\}""", re.DOTALL)
_LAST_STAR = re.compile(r'\b(last_images|last_animations)\b')
# {% if token.strip() %} wrapping work, not {% if not token.strip() %} \exit.
_POSITIVE_TOKEN_IF = re.compile(
    r'\{%[ \t]*if[ \t]+(?!not\b).*\b(civit_ai_token|civitai_token|hf_token|\btoken\b)',
    re.IGNORECASE | re.DOTALL)
_WORK_IN_BLOCK = re.compile(
    r'^[ \t]*(\\(set[ep]?|download)[ \t]+\w+|{{|[\w.-]+/[\w.-]+)', re.MULTILINE)
_PRINT_EXAMPLE = re.compile(r'\\print\b[^\n]*\bexample\b', re.IGNORECASE)
# sd-embed: (phrase), ((phrase)), (phrase:1.3), [phrase]. word+ is compel, so C++ is not a weight.
_SD_EMBED_WEIGHT = re.compile(
    r'\(\([^()\n]+\)\)|\([^()\n]+:\s*\d+(?:\.\d+)?\)|\([^()\n]+\)|\[[^\[\]\n]+\]')
_COMPEL_WEIGHT = re.compile(
    r'(?<!\w)\w+\+\+?(?!\w)|\([^()\n]+\)\s*(?:\+\+?|\d+(?:\.\d+)?)')
_FLUX_NO_NEGATIVE = frozenset({
    'flux-fill', 'flux2', 'flux2-klein-kv'})
_FLUX_TRUE_CFG_NEGATIVE = frozenset({
    'flux', 'flux-kontext'})

_MISSING_FILE = re.compile(r'(does not exist|not found|no such file|could not find)', re.IGNORECASE)

_MEDIA_EXT = re.compile(
    r'\.(png|jpe?g|webp|gif|bmp|tiff?|mp4|webm|mov|mkv|avi|apng|wav|mp3|flac|ogg|txt|safetensors|gguf|pt)$',
    re.IGNORECASE)

def set_tool_run_dir(path: str | None) -> None:
    """Directory ``check_config`` / ``submit_config`` resolve input paths against."""
    global _TOOL_RUN_DIR
    _TOOL_RUN_DIR = path


def _secret_values() -> list[str]:
    values = []
    seen = set()

    def add(value: str | None) -> None:
        if not isinstance(value, str):
            return
        value = value.strip()
        if len(value) < _MIN_SECRET_LEN or value in seen:
            return
        seen.add(value)
        values.append(value)

    for name in _SECRET_ENV_VARS:
        add(os.environ.get(name))
    try:
        import dgenerate.hfhub as _hfhub
        add(_hfhub.resolve_auth_token())
    except Exception:
        pass
    try:
        import dgenerate.messages as _messages
        for secret in getattr(_messages, '_SENSITIVE_ENV_VARS', ()):
            add(os.environ.get(secret))
    except Exception:
        pass
    values.sort(key=len, reverse=True)
    return values


def redact_secrets(text: str) -> str:
    """Replace environment tokens and similar secrets in checker output."""
    if not text:
        return text
    for secret in _secret_values():
        text = text.replace(secret, _CENSORED)
    text = re.sub(
        r'(?P<name>HF_TOKEN|HUGGING_FACE_HUB_TOKEN|CIVIT_AI_TOKEN|CIVITAI_TOKEN)=(?P<value>[^\s"\']+)',
        lambda match: f'{match.group("name")}={_CENSORED}',
        text,
        flags=re.IGNORECASE)
    lowered = text.lower()
    if 'civitai.com' in lowered or 'civitai.red' in lowered:
        text = re.sub(r'([?&]token=)([^&\s"\']+)', rf'\1{_CENSORED}', text)
    return text


def _redact_report(report: dict) -> dict:
    for key in ('errors', 'warnings'):
        for entry in report.get(key) or []:
            if isinstance(entry, dict) and entry.get('message'):
                entry['message'] = redact_secrets(str(entry['message']))
            if isinstance(entry, dict) and entry.get('placeholder'):
                entry['placeholder'] = redact_secrets(str(entry['placeholder']))
    if report.get('failure'):
        report['failure'] = redact_secrets(str(report['failure']))
    return report


@contextlib.contextmanager
def _in_run_dir(run_dir: str | None):
    if not run_dir:
        yield
        return
    start = os.getcwd()
    os.chdir(run_dir)
    try:
        yield
    finally:
        if os.getcwd() != start:
            os.chdir(start)


class _CheckerEnv:
    """Jinja ``env`` namespace that does not expose API tokens."""

    def __getattr__(self, name):
        if name in _SECRET_ENV_VARS or _SECRET_ENV_NAME.search(name):
            return ''
        return os.environ.get(name, '')


def _blocked_import_module(module_name: str):
    raise RuntimeError(
        f'import_module is not available while checking a config ({module_name}).')


def _blocked_read_text(file: str, encoding: str = 'utf-8') -> str:
    raise RuntimeError(
        f'read_text is not available while checking a config ({file}).')


def _sandbox_runner(runner) -> None:
    """
    Keep Jinja and ``\\setp`` from running privileged config code.

    Real configs still get quote, first, have_cuda, total_memory, and the
    other template helpers. ``os``, ``import_module``, and ``read_text`` do not
    run. User ``.dgen`` execution outside this checker stays privileged.
    """
    import jinja2
    import jinja2.sandbox
    import dgenerate.batchprocess.batchprocessor as _batchprocessor

    runner.template_variables.pop('os', None)
    runner.template_functions['import_module'] = _blocked_import_module
    runner.template_functions['read_text'] = _blocked_read_text

    original_generate = runner._generate_template_variables

    def generate():
        values = original_generate()
        values.pop('os', None)
        return values

    runner._generate_template_variables = generate

    original_setp = runner._intepret_setp_value

    def interpret_setp(value):
        runner.template_variables.pop('os', None)
        runner.template_functions['import_module'] = _blocked_import_module
        runner.template_functions['read_text'] = _blocked_read_text
        return original_setp(value)

    runner._intepret_setp_value = interpret_setp

    def render_template(string: str, stream: bool = False):
        jinja_env = jinja2.sandbox.SandboxedEnvironment(
            undefined=_batchprocessor._ConfigUndefined)

        for name, func in runner.builtins.items():
            if name in jinja_env.globals:
                continue
            jinja_env.globals[name] = func

        for name, func in runner.template_functions.items():
            if name in ('import_module', 'read_text'):
                continue
            jinja_env.globals[name] = func
            try:
                takes_args = len(inspect.signature(func).parameters) > 0
            except (TypeError, ValueError):
                takes_args = False
            if takes_args:
                jinja_env.filters[name] = func

        jinja_env.globals['env'] = _CheckerEnv()
        context = dict(runner.template_variables)
        context.pop('os', None)

        if stream:
            def stream_generator():
                buffer = ''
                try:
                    for piece in jinja_env.from_string(string).stream(**context):
                        buffer += piece
                        while '\n' in buffer:
                            line, buffer = buffer.split('\n', 1)
                            yield line + '\n'
                    if buffer:
                        yield buffer
                except Exception as e:
                    raise _batchprocessor.BatchProcessError(
                        f'Template Render Error: {str(e).strip()}') from e

            return stream_generator()
        try:
            return jinja_env.from_string(string).render(**context)
        except Exception as e:
            raise _batchprocessor.BatchProcessError(
                f'Template Render Error: {str(e).strip()}') from e

    runner.render_template = render_template


def _template_continuations(text: str) -> list[tuple[int, str]]:
    """
    Blocks that start with ``{`` and run as one Jinja render, the same way
    :py:class:`dgenerate.batchprocess.BatchProcessor` collects them.
    """
    import jinja2
    import dgenerate.batchprocess.jinjabalancechecker as _jinjabalancechecker

    blocks = []
    lines = text.splitlines(keepends=True)
    i = 0
    line_no = 0
    while i < len(lines):
        line_no += 1
        if lines[i].lstrip().startswith('{'):
            lexer = _jinjabalancechecker.JinjaBalanceChecker(jinja2.Environment())
            start = line_no
            chunk = lines[i]
            try:
                lexer.put_source(lines[i].lstrip())
                while not lexer.is_balanced() and i + 1 < len(lines):
                    i += 1
                    line_no += 1
                    chunk += lines[i]
                    lexer.put_source(lines[i].lstrip())
            except Exception:
                i += 1
                continue
            blocks.append((start, chunk))
        i += 1
    return blocks


def _jinja_uses(expr: str, name: str) -> bool:
    return re.search(rf'(?<![\w.]){re.escape(name)}(?![\w])', expr) is not None


def _unescaped_jinja_matches(block: str):
    """
    ``{{ expr }}`` spans that are not the delayed-escape
    ``{{ '{{ expr }}' }}`` form from the download examples.
    """
    escapes = [m.span() for m in _DELAYED_ESCAPE.finditer(block)]
    for match in _JINJA_EXPR.finditer(block):
        if any(start <= match.start() < end for start, end in escapes):
            continue
        yield match


def _template_delayed_expansion(text: str) -> list[dict]:
    """
    Delayed expansion inside a ``{{% %}}`` continuation: the whole block is
    rendered before any directive in it runs. Nested ``if`` / ``for`` are
    still one continuation.
    """
    errors = []
    for start, block in _template_continuations(text):
        if not block.lstrip().startswith('{%'):
            continue
        if _POSITIVE_TOKEN_IF.search(block) and _WORK_IN_BLOCK.search(block):
            errors.append({
                'line': start,
                'message': (
                    'When CIVIT_AI_TOKEN or HF_TOKEN is required, \\set it at the top of the config, then '
                    '{% if not token.strip() %} \\print ... \\exit {% endif %} once only. Do not '
                    'repeat the gating check later in the file or inside {% for %}. Do not '
                    'wrap \\set, \\download, or the generation in {% if token %}. After the '
                    'exit, \\set model and invoke at the top level.'
                ),
            })
        loop_vars = set(_FOR_VAR.findall(block))
        assigned = []
        for match in _ASSIGN_DIRECTIVE.finditer(block):
            name = match.group(2)
            if name not in loop_vars:
                assigned.append((name, match.start(), match.group(1)))
        assigned_names = {name for name, _, _ in assigned}

        for expr_match in _unescaped_jinja_matches(block):
            expr, pos = expr_match.group(1), expr_match.start()
            line_start = block.rfind('\n', 0, pos) + 1
            assign_line = _ASSIGN_DIRECTIVE.match(block, line_start)
            for name, assign_at, directive in assigned:
                if name not in assigned_names or not _jinja_uses(expr, name):
                    continue
                if assign_line and assign_line.group(2) == name:
                    continue
                if pos < assign_at:
                    continue
                line = start + block[:pos].count('\n')
                errors.append({
                    'line': line,
                    'message': (
                        f'\\{directive} {name} and {{{{ {name} }}}} are in the same {{% %}} '
                        f'continuation. The whole block is rendered before any \\{directive} '
                        f'in it runs, so {{{{ {name} }}}} is empty. For a token, \\set it at '
                        f'the top and {{% if not token.strip() %}} \\exit {{% endif %}}, then '
                        f'\\{directive} {name} after that block. Otherwise move '
                        f'\\{directive} {name} above the {{% if %}} / {{% for %}}. Do not '
                        f'write {{{{ {name} }}}} for a name you set in this block.'
                    ),
                })
                break

        finished_invocation = False
        in_invocation = False
        for i, raw in enumerate(block.splitlines()):
            strip = raw.lstrip()
            if not strip or strip.startswith('#') or strip.startswith('{%'):
                if in_invocation:
                    finished_invocation = True
                    in_invocation = False
                continue
            if strip.startswith('\\'):
                if in_invocation:
                    finished_invocation = True
                    in_invocation = False
                continue
            if strip.startswith('-'):
                if finished_invocation and _LAST_STAR.search(strip):
                    errors.append({
                        'line': start + i,
                        'message': (
                            'last_images / last_animations inside this {{% %}} continuation is '
                            'the value from before the block. Invocations in the block have not '
                            'run yet, including earlier iterations of a {{% for %}}. Use the '
                            'loop variable for this item, or put the next step after the '
                            '{{% endfor %}} / {{% endif %}} so last_images can update.'
                        ),
                    })
                continue
            if in_invocation:
                finished_invocation = True
            if finished_invocation and _LAST_STAR.search(strip):
                errors.append({
                    'line': start + i,
                    'message': (
                        'last_images / last_animations inside this {{% %}} continuation is '
                        'the value from before the block. Invocations in the block have not '
                        'run yet. Put the next step after the {{% endfor %}} / {{% endif %}}.'
                    ),
                })
            in_invocation = True
    return errors


@contextlib.contextmanager
def _assume_media_exists():
    """
    Make dgenerate's argument parsers accept media files that do not exist yet, usually
    files an earlier step writes, so the rest of the invocation is still validated.
    Missing files are reported separately by :py:func:`_missing_local_files`.
    """
    exists, isfile = os.path.exists, os.path.isfile

    def assumed(path):
        return isinstance(path, str) and not exists(path) and _MEDIA_EXT.search(path) is not None

    os.path.exists = lambda path: exists(path) or assumed(path)
    os.path.isfile = lambda path: isfile(path) or assumed(path)
    try:
        yield
    finally:
        os.path.exists, os.path.isfile = exists, isfile


@contextlib.contextmanager
def _quiet():
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), \
            _assume_media_exists():
        yield

# URI arguments that name something inside a model repository, or a file written, rather than a local input.
_REMOTE_URI_KEYS = {'weight-name', 'subfolder', 'revision', 'variant', 'dtype', 'quantizer', 'output-file'}


def _placeholder_download(runner):
    def directive(args: collections.abc.Sequence[str]):
        if args:
            name = os.path.basename(args[1]) if len(args) > 1 else 'download'
            runner.template_variables[args[0]] = os.path.join('downloads', name or 'download')
        return 0

    return directive


def _option_value(argv: list[str], names: tuple[str, ...], default: str) -> str:
    for i, value in enumerate(argv[:-1]):
        if value in names:
            return argv[i + 1]
    return default


def _placeholder_outputs(argv: list[str]) -> tuple[str, str]:
    """
    Stand-in image and animation files for what an invocation would write,
    so later invocations can use ``last_images`` and ``last_animations``.
    """
    folder = _option_value(argv, ('-o', '--output-path'), 'output')
    image_format = _option_value(argv, ('-if', '--image-format'), 'png').strip('.')
    animation_format = _option_value(argv, ('-af', '--animation-format'), 'mp4').strip('.')
    return (f'{folder}/check_output.{image_format}'.replace('\\', '/'),
            f'{folder}/check_output.{animation_format}'.replace('\\', '/'))


def _missing_local_files(argv: list[str], generated: set[str]) -> list[str]:
    """
    Paths in option values that look like local media files and do not exist.
    """
    missing = []
    for value in argv:
        if value.startswith('-') or '://' in value:
            continue
        for piece in re.split(r'[;,|]', value):
            key, _, rest = piece.partition('=')
            if rest and key.strip() in _REMOTE_URI_KEYS:
                continue
            piece = (rest or key).strip().strip('"\'')
            if not _MEDIA_EXT.search(piece) or os.path.exists(piece) or piece.replace('\\', '/') in generated:
                continue
            # org/repo/file.ext is a Hugging Face path, not a local file.
            if piece.replace('\\', '/').count('/') >= 2 and not piece.startswith(('.', '/', '\\', 'path/to/')) \
                    and not os.path.splitdrive(piece)[0]:
                continue
            missing.append(piece)
    return missing


_REPO_ID = re.compile(r'^[\w.-]+/[\w.-]+$')


def _placeholders(argv: list[str]) -> list[str]:
    found = []
    for value in argv:
        for piece in re.split(r'[;,|]', value):
            piece = piece.partition('=')[2] or piece
            piece = piece.strip().strip('"\'').replace('\\', '/')
            if piece.startswith('path/to/') and piece not in found:
                found.append(piece)
    return found


def _repo_problem(repo: str, cache: dict) -> str | None:
    """
    An error message if ``repo`` looks like a Hugging Face repo id and does not exist.
    Network failures are not reported.
    """
    if repo in cache:
        return cache[repo]
    cache[repo] = None
    if not _REPO_ID.match(repo) or os.path.exists(repo):
        return None
    import huggingface_hub
    try:
        if huggingface_hub.repo_exists(repo):
            return None
        similar = [m.id for m in huggingface_hub.HfApi().list_models(
            search=repo.split('/')[1], sort='downloads', limit=3)]
    except Exception:
        return None
    hint = f', did you mean {" or ".join(f"{s!r}" for s in similar)}?' if similar else '.'
    cache[repo] = f'The Hugging Face repo "{repo}" does not exist{hint}'
    return cache[repo]


# Options whose URIs name a model, either first ("repo;scale=0.5") or as model= ("AutoencoderKL;model=repo").
_MODEL_URI_OPTIONS = (
    'sdxl_refiner_uri', 's_cascade_decoder_uri', 'unet_uri', 'second_model_unet_uri', 'transformer_uri',
    'vae_uri', 'lora_uris', 'ltx_ic_lora_uri', 'wan_second_transformer_uri', 'image_encoder_uri',
    'ip_adapter_uris', 'textual_inversion_uris',
    'text_encoder_uris', 'second_model_text_encoder_uris', 'controlnet_uris', 'control_lora_uris',
    't2i_adapter_uris',
)


def _model_uri_syntax(config) -> list[str]:
    """Reject URI arguments the loader would reject, before any model is loaded."""
    import dgenerate.pipelinewrapper.uris as _uris

    problems = []

    def one(flag: str, values, parse) -> None:
        if not values:
            return
        if isinstance(values, str):
            values = [values]
        for uri in values:
            if not isinstance(uri, str) or not uri.strip():
                continue
            try:
                parse(uri)
            except Exception as error:
                problems.append(f'{flag}: {error}')

    one('--loras', getattr(config, 'lora_uris', None), _uris.LoRAUri.parse)
    one('--control-loras', getattr(config, 'control_lora_uris', None), _uris.ControlLoRAUri.parse)
    one('--ltx-ic-lora', getattr(config, 'ltx_ic_lora_uri', None), _uris.ICLoRAUri.parse)
    one('--textual-inversions', getattr(config, 'textual_inversion_uris', None),
        _uris.TextualInversionUri.parse)
    one('--ip-adapters', getattr(config, 'ip_adapter_uris', None), _uris.IPAdapterUri.parse)
    return problems


def _uri_repos(config) -> list[tuple[str, str | None, str | None]]:
    """
    (repo, weight-name, subfolder) for every Hugging Face repo named in a model URI option.
    """
    repos = []
    for name in _MODEL_URI_OPTIONS:
        value = getattr(config, name, None)
        for uri in [value] if isinstance(value, str) else (value or []):
            if not isinstance(uri, str):
                continue
            parts = [p.strip().strip('"\'') for p in uri.split(';')]
            args = {k.strip(): v.strip().strip('"\'') for k, _, v in (p.partition('=') for p in parts[1:] if '=' in p)}
            repo = parts[0] if _REPO_ID.match(parts[0]) else args.get('model', '')
            if _REPO_ID.match(repo):
                entry = (repo, args.get('weight-name') or None, args.get('subfolder') or None)
                if entry not in repos:
                    repos.append(entry)
    return repos


def _repo_file_list(repo: str, cache: dict) -> list[str] | None:
    if repo not in cache:
        cache[repo] = None
        try:
            import huggingface_hub
            cache[repo] = huggingface_hub.HfApi().list_repo_files(repo)
        except Exception:
            pass
    return cache[repo]


# A quoted blob URL keeps spaces in the folder name. The Kandinsky 6 GGUF
# examples use "Diffusion Model/Full/..." and "Text Encoder/...". The path
# runs through that filename. ";" starts another URI argument, and words
# after the file are not part of the path.
_HF_BLOB = re.compile(
    r'https?://(?:www\.)?huggingface\.co/'
    r'(?P<repo_id>[\w.-]+/[\w.-]+)/(?P<kind>blob|resolve)/(?P<revision>[^/]+)/'
    r'(?P<path>[^?;"\'<>]*?\.(?:safetensors|ckpt|gguf|pth|bin|pt))\b',
    re.IGNORECASE)


def _huggingface_blob_files(values) -> list[tuple[str, str, str]]:
    """(repo id, revision, path) for every Hugging Face blob or resolve URL."""
    found = []
    seen = set()
    for value in values:
        if not isinstance(value, str) or 'huggingface.co' not in value:
            continue
        for match in _HF_BLOB.finditer(value):
            path = match.group('path').rstrip('/')
            item = (match.group('repo_id'), match.group('revision'), path)
            if item not in seen:
                seen.add(item)
                found.append(item)
    return found


def _hub_cache_has(repo: str, revision: str, path: str) -> bool:
    """Whether a model file is already in the Hugging Face hub cache. This does not download."""
    import huggingface_hub
    try:
        found = huggingface_hub.try_to_load_from_cache(
            repo_id=repo, filename=path, revision=revision or None)
    except Exception:
        return False
    return isinstance(found, str) and os.path.isfile(found)


def _offline_cache_problem(repo: str, revision: str, path: str) -> str | None:
    """
    Reject a blob or resolve file that is not in the local hub snapshot.

    The snapshot is not the whole repo. The message says the file is not cached.
    """
    from dgenerate.assistant.link_tools import _cached_repo_files

    name = path.replace('\\', '/')
    files = _cached_repo_files(repo, revision or None)
    if name in files or any(item == name or item.endswith('/' + name) for item in files):
        return None
    weights = [item for item in files if item.endswith(('.safetensors', '.bin', '.pt', '.gguf'))]
    shown = ', '.join(weights[:12]) + (', ...' if len(weights) > 12 else '')
    if shown:
        return (
            f'Offline. The local Hugging Face cache for "{repo}" has no file "{name}". '
            f'Cached weight files are: {shown}. Keep one of those files.')
    return (
        f'Offline. "{name}" is not in the local Hugging Face cache for "{repo}". '
        'Keep the example file.')


def _weight_name_problem(repo: str, weight_name: str | None, subfolder: str | None, cache: dict) -> str | None:
    if not weight_name or os.path.exists(repo):
        return None
    files = _repo_file_list(repo, cache)
    if not files:
        return None
    name = os.path.basename(str(weight_name).replace('\\', '/'))
    path = f'{subfolder.strip("/")}/{name}' if subfolder else name
    if path in files or any(f == name or f.endswith('/' + name) for f in files):
        return None
    weights = [f for f in files if f.endswith(('.safetensors', '.bin', '.pt', '.gguf'))]
    shown = ', '.join(weights[:12]) + (', ...' if len(weights) > 12 else '')
    return f'The Hugging Face repo "{repo}" has no file "{path}". Its weight files are: {shown or "none"}.'


# Repo names that the model-type detector can tell apart, but that the
# assistant swaps because the names share a vendor or a prefix. A mismatch
# is reported only when the repo and the written type are different members
# of one of these groups. Versions that share one --model-type, such as
# LTX-2 and LTX-2.5, are not in here.
_TYPE_GROUPS = (
    frozenset({'ltx2', 'ltx-video'}),
    frozenset({
        'krea2', 'flux', 'flux-fill', 'flux-kontext',
        'flux2', 'flux2-klein-kv'}),
    frozenset({'hydit', 'hyvideo-15', 'hyimage-21', 'hyimage-21-refiner'}),
    frozenset({'wan', 'wan-animate', 'wan-animate-2'}),
    frozenset({
        'qwen-image', 'qwen-image-edit',
        'qwen-image-layered', 'qwen-image-21'}),
    frozenset({'sdxl', 'sdxl-pix2pix', 'pix2pix'}),
)


def _model_type_mismatch(model_path: str, model_type: str) -> str | None:
    """
    The repo name implies one ``--model-type`` and the config writes another
    from the same family.
    """
    from dgenerate.assistant.link_tools import (
        _BASE_CHECKPOINT, _specific_model_type)

    implied = _specific_model_type(model_path or '')
    if not implied or not model_type or implied == model_type:
        return None
    if not any(implied in group and model_type in group for group in _TYPE_GROUPS):
        return None
    message = (
        f'"{model_path}" uses --model-type {implied}, not {model_type}. '
        'Keep that repo and change the type, or use a repo for the written type.')
    canonical = _BASE_CHECKPOINT.get(model_type)
    if canonical and canonical.lower() != (model_path or '').strip().lower():
        message += f' For --model-type {model_type} the model path is {canonical}.'
    return message


def _argv_model_type(argv) -> str:
    """``--model-type`` from raw arguments, or ``sd`` when it is omitted."""
    args = list(argv)
    index = 0
    while index < len(args):
        arg = args[index]
        if arg in ('-mt', '--model-type') and index + 1 < len(args):
            return args[index + 1].strip('"\'')
        if arg.startswith('--model-type=') or arg.startswith('-mt='):
            return arg.split('=', 1)[1].strip('"\'')
        index += 1
    return 'sd'


def _argv_type_mismatch(argv) -> str | None:
    """
    The same family check from raw arguments, for an invocation that
    ``parse_args`` rejects before the config object exists.
    """
    model_path = ''
    model_type = ''
    args = list(argv)
    index = 0
    while index < len(args):
        arg = args[index]
        if arg in ('-mt', '--model-type') and index + 1 < len(args):
            model_type = args[index + 1].strip('"\'')
            index += 2
            continue
        if arg.startswith('--model-type=') or arg.startswith('-mt='):
            model_type = arg.split('=', 1)[1].strip('"\'')
        elif not arg.startswith('-') and not model_path:
            model_path = arg.strip('"\'')
        index += 1
    return _model_type_mismatch(model_path, model_type)


def _model_path_without_query(path: str) -> str:
    return str(path or '').split(';', 1)[0].split('?', 1)[0]


def _is_gguf_model_path(path: str) -> bool:
    import dgenerate.hfhub as _hfhub
    return _hfhub.is_gguf_model(path)


def _gguf_as_model_problem(path: str, model_type: str) -> str | None:
    """
    Reject a GGUF model path on a pipeline that cannot load one. Query strings
    are stripped the same way :py:func:`dgenerate.hfhub.is_gguf_model` strips them.
    """
    if not _is_gguf_model_path(path):
        return None
    if model_type in _GGUF_AS_MODEL_TYPES:
        return None
    return ('A .gguf file is a transformer replacement, not the model path for '
            f'--model-type {model_type or "sd"}. Use a Hugging Face repo as the first line and '
            '--transformer path/to/file.gguf, or a --model-type that loads a GGUF as the model.')


def _model_path_problem(path: str) -> str | None:
    """
    An error message for a model path that is not a repo id, an existing path, a URL, or a file.
    """
    cleaned = _model_path_without_query(path)
    if not path or os.path.exists(path) or os.path.exists(cleaned) or '://' in path or _REPO_ID.match(path):
        return None
    if _is_gguf_model_path(path) or os.path.splitext(cleaned)[1].lower() in (
            '.safetensors', '.ckpt', '.bin', '.pt', '.pth', '.gguf'):
        return None
    if path.replace('\\', '/').count('/') < 2 or path.startswith(('.', '/', '\\', 'path/to/')) \
            or os.path.splitdrive(path)[0]:
        return None
    return (f'"{path}" is not a Hugging Face repo, a repo is exactly organization/name, '
            f'for example "{"/".join(path.replace(chr(92), "/").split("/")[-2:])}".')


def _variant_problem(repo: str, variant: str | None, cache: dict) -> str | None:
    """
    An error message if the Hugging Face repo ``repo`` has no weights for ``variant``.
    Network failures are not reported.
    """
    if not variant or not _REPO_ID.match(repo) or os.path.exists(repo):
        return None
    files = _repo_file_list(repo, cache)
    if not files:
        return None
    variants = sorted({m.group(1) for f in files
                       for m in [re.search(r'\.([\w-]+)\.(?:safetensors|bin)$', f.rsplit('/', 1)[-1])] if m})
    if variant in variants:
        return None
    available = f'Its variants are: {", ".join(variants)}.' if variants else \
        'It has no variants, remove --variant.'
    return f'The Hugging Face repo "{repo}" has no "{variant}" variant. {available}'


def _is_inpaint_unet(repo: str, cache: dict) -> bool:
    """
    Whether ``repo`` has a UNet taking the 9 input channels of inpainting
    (latents, mask, and masked image latents).
    """
    if repo not in cache:
        cache[repo] = False
        try:
            if os.path.isdir(repo):
                path = os.path.join(repo, 'unet', 'config.json')
            elif _REPO_ID.match(repo):
                import huggingface_hub
                path = huggingface_hub.hf_hub_download(repo, 'config.json', subfolder='unet')
            else:
                return False
            with open(path, encoding='utf-8') as f:
                cache[repo] = json.load(f).get('in_channels') == 9
        except Exception:
            pass
    return cache[repo]


def _has_mask(image_seeds: list[str] | None) -> bool:
    """
    Whether any seed is ``image;mask``. A template without ``;`` is not a mask;
    a parse failure is only treated as a mask when the seed contains ``;``.
    """
    import dgenerate.mediainput as _mediainput
    for seed in image_seeds or []:
        seed = str(seed)
        try:
            if _mediainput.parse_image_seed_uri(seed).mask_images:
                return True
        except Exception:
            if ';' in seed:
                return True
    return False


def _video_model_types() -> list[str]:
    import dgenerate.pipelinewrapper.enums as _enums
    return [name for name in _enums.supported_model_type_strings() if _enums.model_type_is_video_family(name)]


def _model_type_str(config) -> str:
    import dgenerate.pipelinewrapper.enums as _enums
    try:
        return _enums.get_model_type_string(config.model_type)
    except Exception:
        return str(getattr(config, 'model_type', '')).lower()


def _size_px(size) -> int | None:
    if not size:
        return None
    if isinstance(size, int):
        return size
    try:
        return max(int(size[0]), int(size[1]))
    except (TypeError, IndexError, ValueError):
        return None


def _runaway_comments(text: str) -> list[dict]:
    """
    A long streak of comment-only lines, usually the model looping instead of
    finishing the remaining invocations.
    """
    streak = 0
    start = 0
    for i, line in enumerate(text.splitlines()):
        if line.lstrip().startswith('#'):
            if streak == 0:
                start = i
            streak += 1
            if streak >= 20:
                return [{'line': start + 1,
                         'message': 'This config repeats the same comments instead of '
                                    'finishing the remaining invocations. Delete the '
                                    'repeated comments and write the actual generate / '
                                    '\\image_process / inpaint steps.'}]
        else:
            streak = 0
    return []


def _print_says_example(text: str) -> list[dict]:
    errors = []
    for i, line in enumerate(text.splitlines(), 1):
        if _PRINT_EXAMPLE.search(line):
            errors.append({
                'line': i,
                'message': '\\print should not call this an example. Write '
                           '"Set HF_TOKEN environmental variable or pass --auth-token." '
                           'or "Set CIVIT_AI_TOKEN environmental variable."',
            })
    return errors


def _has_weight_syntax(text: str, weighter: str) -> bool:
    weighter = str(weighter)
    if re.match(r'compel\b', weighter) and 'sdwui' not in weighter:
        return _COMPEL_WEIGHT.search(text) is not None
    return _SD_EMBED_WEIGHT.search(text) is not None


def _missing_weight_marks(config, weighter, names: tuple[str, ...]) -> bool:
    if not weighter:
        return False
    for name in names:
        for prompt in getattr(config, name, None) or []:
            positive = getattr(prompt, 'positive', None) or ''
            if positive.strip() and not _has_weight_syntax(positive, weighter):
                return True
    return False


_IMAGE_MODEL_TYPES = frozenset({
    'sd', 'sdxl', 'sd3', 'flux', 'flux-fill', 'flux-kontext', 'flux2', 'flux2-klein-kv',
    'flux3', 'z-image', 'z-image-omni', 'qwen-image', 'qwen-image-edit', 'qwen-image-layered',
    'qwen-image-21', 'krea2', 'kandinsky5-image', 'hydit', 'hyimage-21', 'hyimage-21-refiner',
    'minimax-h3-image', 'pix2pix', 'sdxl-pix2pix', 'sd3-pix2pix', 'kolors', 'upscaler-x2',
    'upscaler-x4', 'if', 'ifs', 'ifs-img2img', 's-cascade',
})
_NEED_SEEDS = frozenset({
    'flux-fill', 'flux-kontext', 'pix2pix', 'sdxl-pix2pix', 'sd3-pix2pix',
    'upscaler-x2', 'upscaler-x4', 'ifs-img2img',
})
_NEED_MASK_TYPES = frozenset({'flux-fill'})
_NEEDS_ORIGINAL = re.compile(r'\b(letterbox|outpaint-mask)\b', re.IGNORECASE)
_PATCHMATCH = re.compile(r'\bpatchmatch\b', re.IGNORECASE)
_MAKES_MASK = re.compile(r'\boutpaint-mask\b', re.IGNORECASE)
_LAST_ANIM_SEED = re.compile(r'--image-seeds[^\n]*last_animations')
_OUTPUT_FILE_ARG = re.compile(r'output-file\s*=\s*([^;]+)')
_LATENT_FORMATS = frozenset({'pt', 'pth', 'safetensors'})


_IMAGE_PROCESSOR_OPTIONS = ('seed_image_processors', 'mask_image_processors',
                            'control_image_processors', 'last_frame_image_processors',
                            'reference_image_processors', 'adapter_image_processors',
                            'wan_pose_image_processors', 'wan_face_image_processors',
                            'wan_driving_image_processors', 'wan_background_image_processors',
                            'post_processors')
_LATENTS_PROCESSOR_OPTIONS = ('latents_processors', 'latents_post_processors', 'img2img_latents_processors')
_PROMPT_WEIGHTER_OPTIONS = ('prompt_weighter_uri', 'second_model_prompt_weighter_uri')
_PROMPT_UPSCALER_OPTIONS = ('prompt_upscaler_uri', 'second_model_prompt_upscaler_uri', 'second_prompt_upscaler_uri',
                            'second_model_second_prompt_upscaler_uri', 'third_prompt_upscaler_uri')


class _UriChecker:
    """
    Validates plugin URIs with the loaders dgenerate uses, without creating the plugins.
    """

    def __init__(self):
        import dgenerate.imageprocessors as _imageprocessors
        import dgenerate.latentsprocessors as _latentsprocessors
        import dgenerate.promptupscalers as _promptupscalers
        import dgenerate.promptweighters as _promptweighters
        self.image_processors = _imageprocessors.ImageProcessorLoader()
        self.latents_processors = _latentsprocessors.LatentsProcessorLoader()
        self.prompt_weighters = _promptweighters.PromptWeighterLoader()
        self.prompt_upscalers = _promptupscalers.PromptUpscalerLoader()
        self.loaders = (self.image_processors, self.latents_processors,
                        self.prompt_weighters, self.prompt_upscalers)

    def load_plugin_modules(self, paths):
        # Validation must not import --plugin-modules into this process.
        return

    @staticmethod
    def _uris(value) -> list[str]:
        if not value:
            return []
        values = [value] if isinstance(value, str) else list(value)
        return [v for v in values if v and v != '+']

    @staticmethod
    def _problems(loader, uris, **kwargs) -> list[str]:
        problems = []
        for uri in uris:
            try:
                loader.check_uri(uri, **kwargs)
            except Exception as e:
                problems.append(f'{str(e).strip()} (in "{uri}")')
        return problems

    def image_process(self, uris) -> list[str]:
        return self._problems(self.image_processors, self._uris(uris))

    def invocation(self, config) -> list[str]:
        problems = []
        for name in _IMAGE_PROCESSOR_OPTIONS:
            problems += self._problems(self.image_processors, self._uris(getattr(config, name, None)))
        for name in _LATENTS_PROCESSOR_OPTIONS:
            problems += self._problems(self.latents_processors, self._uris(getattr(config, name, None)),
                                       model_type=config.model_type)
        for name in _PROMPT_WEIGHTER_OPTIONS:
            problems += self._problems(self.prompt_weighters, self._uris(getattr(config, name, None)),
                                       model_type=config.model_type, dtype=config.dtype)
        for name in _PROMPT_UPSCALER_OPTIONS:
            problems += self._problems(self.prompt_upscalers, self._uris(getattr(config, name, None)))
        return problems


def check_config(text: str, memory: tuple | None = None, run_dir: str | None = None) -> dict:
    with _in_run_dir(run_dir):
        return _redact_report(_check_config(text, memory))


def _check_config(text: str, memory: tuple | None = None) -> dict:
    if memory is None:
        import dgenerate.assistant.prompt as _prompt
        memory = _prompt.machine_state()
    import dgenerate.arguments as _arguments
    import dgenerate.image_process.arguments as _image_process_arguments
    import dgenerate.batchprocess as _batchprocess
    import dgenerate.messages as _messages
    import dgenerate.pipelinewrapper.help as _help
    import dgenerate.pipelinewrapper.schedulers as _schedulers

    _messages.messages_to_null()
    _messages.errors_to_null()

    errors: list[dict] = []
    warnings: list[dict] = []
    invocations: list[dict] = []
    errors.extend(_template_delayed_expansion(text))
    errors.extend(_runaway_comments(text))
    errors.extend(_comment_between_options(text))
    errors.extend(_print_says_example(text))
    if _LAST_ANIM_SEED.search(text) and not re.search(
            r'--model-type\s+(' + '|'.join(map(re.escape, _video_model_types())) + r')(?![\w-])', text):
        errors.append({
            'line': None,
            'message': '--image-seeds uses last_animations, but this config has no video '
                       'step. Image models and image-to-video take last_images or '
                       'the user photo, never last_animations.',
        })

    runner = _batchprocess.ConfigRunner(throw=True)
    _sandbox_runner(runner)
    generated: set[str] = set()
    directive_inputs: list[dict] = []
    uri_checker = _UriChecker()
    last_from_process = False
    current_last_images: list[str] = []
    last_animation_path: str | None = None
    prev_was_video = False
    process_outputs: set[str] = set()
    mask_outputs: set[str] = set()
    last_process_kind: str | None = None
    prev_image_format: str | None = None
    prev_size: int | None = None
    debug_files: set[str] = set()

    def note_placeholders(argv):
        for path in _placeholders(argv):
            if invocations:
                warnings.append({'line': runner.current_line, 'placeholder': path,
                                 'after_line': invocations[-1]['line'],
                                 'message': f'"{path}" is a placeholder used after an invocation '
                                            f'that generates images.'})
            else:
                warnings.append({'line': runner.current_line, 'placeholder': path, 'after_line': None,
                                 'message': f'"{path}" is a placeholder for an input file.'})

    def invoker(command_line, argv):
        nonlocal last_from_process, current_last_images, last_animation_path, last_process_kind
        if any(a in ('-h', '--help') or (a.startswith('--') and a.endswith('-help')) for a in argv):
            # Help directives such as \image_processor_help run dgenerate with a help option.
            return 0
        note_placeholders(argv)
        invocations.append({'line': runner.current_line, 'argv': list(argv)})
        parsed_type = ''
        try:
            with _quiet():
                runner.render_loop.config = _arguments.parse_args(list(argv), throw=True, log_error=False)
            runner.template_variables.update(runner._generate_template_variables())
            parsed_type = _model_type_str(runner.render_loop.config)
        except (Exception, SystemExit):
            # Reported when the invocation is validated below.
            parsed_type = _argv_model_type(argv)
        image, animation = _placeholder_outputs(list(argv))
        generated.add(image)
        runner.template_variables['last_images'] = [image]
        last_from_process = False
        current_last_images = [image]
        last_process_kind = None
        if parsed_type in _video_model_types():
            generated.add(animation)
            runner.template_variables['last_animations'] = [animation]
            last_animation_path = animation
        else:
            runner.template_variables['last_animations'] = []
            last_animation_path = None
        return 0

    runner.invoker = invoker
    directive_calls = []

    def stub(args):
        directive_calls.append(args)
        return 0

    def image_process(args):
        nonlocal last_from_process, current_last_images, last_process_kind
        directive_calls.append(args)
        args = list(args)
        note_placeholders(args)
        inputs = []
        for arg in args:
            if arg.startswith('-'):
                break
            inputs.append(arg)
        directive_inputs.append({'line': runner.current_line, 'inputs': inputs,
                                 'generated': set(generated)})
        last_set = {p.replace('\\', '/') for p in current_last_images}
        rendered = [i.replace('\\', '/') for i in inputs]
        joined = ' '.join(args)
        uses_last = last_from_process and (
            any(i in last_set for i in rendered) or any('last_images' in i for i in inputs))
        on_process_output = any(i.replace('\\', '/') in process_outputs for i in inputs)
        on_mask = any(i.replace('\\', '/') in mask_outputs for i in inputs)
        if _NEEDS_ORIGINAL.search(joined) and (uses_last or on_process_output or on_mask):
            errors.append({
                'line': runner.current_line,
                'message': '\\image_process letterbox / outpaint-mask needs the generated '
                           'image, not a previous \\image_process output (usually the mask). '
                           'Save the generated file with "\\set input_image '
                           '{{ quote(first(last_images)) }}" after the invocation that creates '
                           'it, and pass {{ input_image }} to every \\image_process that needs '
                           'that image.',
            })
        if _PATCHMATCH.search(joined) and (on_mask or (uses_last and last_process_kind == 'mask')):
            errors.append({
                'line': runner.current_line,
                'message': '\\image_process patchmatch is reading the mask as its input. '
                           'Letterbox the generated image, then patchmatch that letterboxed '
                           'file with mask=mask.png. Do not pass the mask as the '
                           '\\image_process input.',
            })
        try:
            with _quiet():
                parsed = _image_process_arguments.parse_args(
                    args, help_name='\\image_process', throw=True, log_error=False)
            if parsed is not None:
                for uri in parsed.processors or []:
                    for key, value in re.findall(r'(?:^|;)\s*(mask|image)\s*=\s*["\']?([^;"\']+)', uri):
                        if value.strip().replace('\\', '/') in (i.replace('\\', '/') for i in inputs):
                            errors.append({
                                'line': runner.current_line,
                                'message': f'\\image_process processes "{value.strip()}" with itself as {key}=. '
                                           f'last_images is replaced by every invocation and \\image_process, so '
                                           f'it no longer holds the generated image. Save the image with '
                                           f'"\\set input_image {{{{ quote(first(last_images)) }}}}" directly after '
                                           f'the invocation that generates it, and use {{{{ input_image }}}} '
                                           f'as the input of each \\image_process.'})
                for problem in uri_checker.image_process(parsed.processors):
                    errors.append({'line': runner.current_line, 'message': f'\\image_process: {problem}'})
        except Exception as e:
            if not _MISSING_FILE.search(str(e)):
                errors.append({'line': runner.current_line, 'message': f'\\image_process: {str(e).strip()}'})
        output = _option_value(args, ('-o', '--output'), '')
        if not output:
            inputs = [a for a in args if not a.startswith('-')]
            output = f'{os.path.splitext(inputs[0])[0]}_processed.png' if inputs else 'processed.png'
        output = output.replace('\\', '/')
        generated.add(output)
        process_outputs.add(output)
        if _MAKES_MASK.search(joined):
            mask_outputs.add(output)
            last_process_kind = 'mask'
        elif _NEEDS_ORIGINAL.search(joined) and not _PATCHMATCH.search(joined):
            last_process_kind = 'letterbox'
        else:
            last_process_kind = 'other'
        runner.template_variables['last_images'] = [output]
        runner.template_variables['last_animations'] = [output] if media_kind(output) == 'video' else []
        last_from_process = True
        current_last_images = [output]
        return 0

    for name in list(runner.directives):
        if name not in _SAFE_DIRECTIVES:
            runner.directives[name] = stub
    runner.directives['image_process'] = image_process
    runner.directives['download'] = _placeholder_download(runner)
    runner._handle_env_directive = lambda line: True
    runner._handle_unset_env_directive = lambda line: True
    runner.template_functions['download'] = lambda url, *a, **kw: os.path.join('downloads', os.path.basename(url))

    image_size = runner.template_functions['image_size']
    image_width = runner.template_functions['image_width']
    image_height = runner.template_functions['image_height']
    scale_size = runner.template_functions['scale_size']

    def placeholder_image_size(file: str, format_size: bool = True):
        if os.path.exists(file):
            return image_size(file, format_size)
        return '512x512' if format_size else (512, 512)

    def placeholder_image_width(file: str) -> int:
        if os.path.exists(file):
            return image_width(file)
        return 512

    def placeholder_image_height(file: str) -> int:
        if os.path.exists(file):
            return image_height(file)
        return 512

    def placeholder_scale_size(size: str | tuple, scale=1, format_size: bool = True):
        try:
            return scale_size(size, scale, format_size)
        except Exception:
            if isinstance(size, str) and not os.path.exists(size):
                try:
                    return scale_size((512, 512), scale, format_size)
                except Exception:
                    return (512, 512) if not format_size else '512x512'
            raise

    runner.template_functions['image_size'] = placeholder_image_size
    runner.template_functions['image_width'] = placeholder_image_width
    runner.template_functions['image_height'] = placeholder_image_height
    runner.template_functions['scale_size'] = placeholder_scale_size

    start_cwd = os.getcwd()
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            runner.run_string(text)
    except SystemExit:
        pass
    except Exception as e:
        message = f'{type(e).__name__}: {e}'
        if 'empty iterable' in str(e) and 'last_animations' in text:
            message = ('last_animations is empty after a still-image invocation. '
                       'Image models and MiniMax still keyframes use last_images or '
                       'the user photo as --image-seeds, not last_animations.')
        errors.append({'line': runner.current_line, 'message': message})
    finally:
        if os.getcwd() != start_cwd:
            os.chdir(start_cwd)

    if not invocations and not directive_calls and not errors:
        errors.append({'line': None, 'message': 'The config contains no dgenerate invocation.'})

    for call in directive_inputs:
        for path in _missing_local_files(call['inputs'], call['generated']):
            warnings.append({'line': call['line'], 'message': f'Local file "{path}" does not exist.'})

    repo_problems: dict = {}
    repo_files: dict = {}
    inpaint_unets: dict = {}
    prev_animation: str | None = None
    for invocation in invocations:
        argv = invocation['argv']
        line = invocation['line']
        for value in argv:
            if value.replace('\\', '/') in debug_files:
                errors.append({
                    'line': line,
                    'message': f'"{value}" was written with output-file= on a processor, which '
                               f'is a debug dump. It is not an input for a later invocation. '
                               f'Keep --control-image-processors on the invocation that uses '
                               f'--control-nets, or use last_images for the generated image.',
                })
            for match in _OUTPUT_FILE_ARG.finditer(value):
                debug_files.add(match.group(1).strip().strip('"\'').replace('\\', '/'))
        try:
            with _quiet():
                config = _arguments.parse_args(argv, throw=True, log_error=False)
        except SystemExit:
            errors.append({'line': line, 'message': 'dgenerate exited while parsing the invocation.'})
        except Exception as e:
            # The written type can fail its own requirements (Wan-Animate
            # without a pose, Qwen-Image-Edit without a seed) before the
            # repo is compared with that type.
            mismatch = _argv_type_mismatch(argv)
            if mismatch:
                errors.append({'line': line, 'message': mismatch})
            else:
                entry = {'line': line, 'message': _explain_parse_error(str(e).strip())}
                if not _MISSING_FILE.search(entry['message']):
                    errors.append(entry)
                elif not any(path in entry['message'] for path in generated):
                    warnings.append(entry)
        else:
            try:
                for problem in uri_checker.invocation(config):
                    errors.append({'line': line, 'message': problem})
                for problem in _model_uri_syntax(config):
                    errors.append({'line': line, 'message': problem})
                for repo, weight_name, subfolder in _uri_repos(config):
                    uri_problem = _repo_problem(repo, repo_problems) or \
                        _weight_name_problem(repo, weight_name, subfolder, repo_files)
                    if uri_problem:
                        errors.append({'line': line, 'message': uri_problem})
                for repo, revision, path in _huggingface_blob_files(argv):
                    if _hub_cache_has(repo, revision, path):
                        continue
                    import dgenerate.hfhub as _hfhub
                    if _hfhub.is_offline_mode():
                        offline_problem = _offline_cache_problem(repo, revision, path)
                        if offline_problem:
                            errors.append({'line': line, 'message': offline_problem})
                        continue
                    subfolder, _, name = path.rpartition('/')
                    blob_problem = _weight_name_problem(repo, name, subfolder or None, repo_files)
                    # A missing repo makes list_repo_files fail, and that leaves
                    # no file list. Check the repo itself instead of accepting the URL.
                    if blob_problem is None and repo_files.get(repo) is None:
                        blob_problem = _repo_problem(repo, repo_problems)
                    if blob_problem:
                        errors.append({'line': line, 'message': blob_problem})
                model_path = config.model_path or ''
                mt = _model_type_str(config)
                gguf_problem = _gguf_as_model_problem(model_path, mt)
                if gguf_problem:
                    errors.append({'line': line, 'message': gguf_problem})
                problem = _model_path_problem(model_path) or \
                    _repo_problem(model_path, repo_problems) or \
                    _variant_problem(model_path, config.variant, repo_files)
                if problem:
                    errors.append({'line': line, 'message': problem})
                import dgenerate.assistant.prompt as _prompt
                cuda, gib, bitsandbytes, sdnq = memory
                problem = _prompt.memory_problem(
                    mt, model_path,
                    transformer=config.transformer_uri,
                    text_encoders=config.text_encoder_uris,
                    control_loras=config.control_lora_uris,
                    quantizer=config.quantizer_uri,
                    quantizer_map=config.quantizer_map,
                    sequential=bool(config.model_sequential_offload),
                    cpu=bool(config.model_cpu_offload),
                    group=bool(config.model_group_offload),
                    second_sequential=bool(config.second_model_sequential_offload),
                    second_cpu=bool(config.second_model_cpu_offload),
                    cuda=cuda, gib=gib, bitsandbytes=bitsandbytes, sdnq=sdnq)
                if problem:
                    errors.append({'line': line, 'message': problem})
                problem = _model_type_mismatch(model_path, mt)
                if problem:
                    errors.append({'line': line, 'message': problem})
                if mt == 'z-image-omni':
                    errors.append({
                        'line': line,
                        'message': 'Z-Image-Omni-Base is not released on Hugging Face yet. '
                                   'Use --model-type z-image with Tongyi-MAI/Z-Image or '
                                   'Tongyi-MAI/Z-Image-Turbo instead.',
                    })
                seeds = [str(s) for s in (config.image_seeds or [])]
                if _missing_weight_marks(config, config.prompt_weighter_uri,
                                         ('prompts', 'second_prompts', 'third_prompts')) \
                        or _missing_weight_marks(config, config.second_model_prompt_weighter_uri,
                                                 ('second_model_prompts', 'second_model_second_prompts')):
                    errors.append({
                        'line': line,
                        'message': '--prompt-weighter is set but the prompt has no weighting '
                                   'syntax, so it does nothing. With sd-embed write '
                                   '(creatures:1.3) or ((creatures)); with compel write '
                                   'creatures+ or (creatures)++. Drop --prompt-weighter if '
                                   'you do not want weights.',
                    })
                if mt in _FLUX_NO_NEGATIVE:
                    for prompt in config.prompts or []:
                        if getattr(prompt, 'negative', None):
                            errors.append({
                                'line': line,
                                'message': f'--model-type {mt} does not use a negative prompt. '
                                           f'Remove the ; and everything after it from --prompts.',
                            })
                            break
                if mt in _FLUX_TRUE_CFG_NEGATIVE:
                    has_negative = any(
                        getattr(prompt, 'negative', None) for prompt in (config.prompts or []))
                    scales = config.flux_true_cfg_scales or []
                    if has_negative and not any(scale > 1 for scale in scales):
                        errors.append({
                            'line': line,
                            'message': f'--model-type {mt} uses a negative prompt only with '
                                       f'--flux-true-cfg-scales greater than 1. Add that option, '
                                       f'or remove the ; and everything after it from --prompts.',
                        })
                if _is_inpaint_unet(model_path, inpaint_unets) or mt in _NEED_MASK_TYPES \
                        or 'inpaint' in model_path.lower():
                    if not _has_mask(config.image_seeds):
                        errors.append({
                            'line': line,
                            'message': f'"{model_path or mt}" is an inpainting model, it needs '
                                       f'--image-seeds with an image and a mask, like '
                                       f'"image.png;mask.png". Generate from a prompt alone with a '
                                       f'model that is not for inpainting.',
                        })
                if mt in _NEED_SEEDS and not seeds:
                    errors.append({
                        'line': line,
                        'message': f'--model-type {mt} needs --image-seeds.',
                    })
                if mt in _IMAGE_MODEL_TYPES or mt not in _video_model_types():
                    for seed in seeds:
                        if 'last_animations' in seed or (
                                prev_animation and prev_animation.replace('\\', '/')
                                in seed.replace('\\', '/')):
                            errors.append({
                                'line': line,
                                'message': f'--model-type {mt} is an image model. Use last_images '
                                           f'or the user photo as --image-seeds, not last_animations.',
                            })
                            break
                if mt == 'minimax-h3-video':
                    for seed in seeds:
                        if 'reference=' in seed:
                            continue
                        if 'last_animations' in seed or (
                                prev_animation and prev_animation.replace('\\', '/')
                                in seed.replace('\\', '/')):
                            errors.append({
                                'line': line,
                                'message': 'MiniMax still keyframes use last_images or a photo, '
                                           'not last_animations. last_animations is a video file.',
                            })
                            break
                if mt in ('ltx2', 'ltx-video', 'wan') and not prev_was_video:
                    for seed in seeds:
                        if 'last_animations' in seed or (
                                prev_animation and prev_animation.replace('\\', '/')
                                in seed.replace('\\', '/')):
                            errors.append({
                                'line': line,
                                'message': 'Image-to-video uses last_images (the still), not '
                                           'last_animations. last_animations is a video file from '
                                           'the previous step.',
                            })
                            break
                if prev_image_format in _LATENT_FORMATS and any(
                        a in ('-iss', '--image-seed-strengths') for a in argv):
                    if seeds and not any(s.startswith('latents:') for s in seeds):
                        errors.append({
                            'line': line,
                            'message': 'The previous invocation wrote latents (--image-format pt). '
                                       '--image-seed-strengths is for img2img on images. Write a '
                                       'PNG or JPEG in the first step (omit --image-format pt), then '
                                       'img2img with --image-seed-strengths. For a latent handoff to '
                                       'a refiner, use --denoising-start instead of strengths.',
                        })
                if mt == 'sdxl' and 'refiner' in model_path.lower() and seeds and not config.denoising_start:
                    if not any(s.startswith('latents:') or s.endswith('.pt') for s in seeds):
                        errors.append({
                            'line': line,
                            'message': 'The SDXL refiner as its own invocation needs the previous '
                                       'step to write latents (--image-format pt --denoising-end) '
                                       'and this step to use --denoising-start. A PNG --image-seeds '
                                       'without --denoising-start is ordinary img2img. Prefer '
                                       '--sdxl-refiner on the base invocation.',
                        })
                cur_size = _size_px(config.output_size)
                if mt.startswith('upscaler'):
                    if not seeds:
                        errors.append({
                            'line': line,
                            'message': 'An upscaler needs --image-seeds of the image to enlarge.',
                        })
                    if prev_size and cur_size and cur_size < prev_size:
                        errors.append({
                            'line': line,
                            'message': f'The previous image is about {prev_size}px. --output-size '
                                       f'{cur_size} shrinks it before the {mt} upscaler, so the '
                                       f'result is not larger. Set --output-size to the previous '
                                       f'image size, or omit it. --output-size is the size fed in, '
                                       f'not the final size.',
                        })
                    factor = 4 if mt == 'upscaler-x4' else 2
                    prev_size = (cur_size or prev_size or 0) * factor or prev_size
                elif cur_size:
                    prev_size = cur_size
                for uri in (config.scheduler_uri or []) + (config.second_model_scheduler_uri or []):
                    if _help.scheduler_is_help(uri):
                        errors.append({
                            'line': line,
                            'message': '--schedulers help only prints scheduler names; it is not a '
                                       'generation. Remove this invocation or use a real scheduler '
                                       'class name.',
                        })
                        continue
                    try:
                        _schedulers.check_scheduler_uri(uri)
                    except _schedulers.SchedulerLoadError as e:
                        errors.append({'line': line, 'message': str(e).strip()})
                prev_image_format = config.image_format
                prev_was_video = mt in _video_model_types()
                _img, prev_animation = _placeholder_outputs(list(argv))
                if not prev_was_video:
                    prev_animation = None
            except SystemExit:
                errors.append({'line': line, 'message': 'dgenerate exited while parsing the invocation.'})
            except Exception as e:
                entry = {'line': line, 'message': _explain_parse_error(str(e).strip())}
                if not _MISSING_FILE.search(entry['message']):
                    errors.append(entry)
                elif not any(path in entry['message'] for path in generated):
                    warnings.append(entry)
        for path in _missing_local_files(argv, generated):
            warnings.append({'line': line, 'message': f'Local file "{path}" does not exist.'})

    return {
        'ok': not errors,
        'errors': errors,
        'warnings': warnings,
        'invocations': len(invocations),
    }


def _submission_problems(report: dict) -> list[dict]:
    """
    Errors plus missing local files and ``path/to/`` placeholders.

    ``check_config`` keeps those as warnings so an official example can still
    parse. A submitted config is not accepted while they remain.
    """
    problems = list(report.get('errors') or [])
    for entry in report.get('warnings') or []:
        message = entry.get('message') or ''
        if entry.get('placeholder') or 'does not exist' in message or 'placeholder' in message:
            problems.append(entry)
    return problems


def check_config_text(config: str, run_dir: str | None = None) -> str:
    """Short report for the ``check_config`` tool. The model fixes the text and calls again."""
    if not (config or '').strip():
        return 'Missing config text. Pass the complete config in the config argument.'
    report = check_config(config, run_dir=run_dir if run_dir is not None else _TOOL_RUN_DIR)
    errors = _submission_problems(report)
    if not errors:
        return 'No problems. Call submit_config with this config. Do not write it in the message.'
    lines = ['Fix these problems, then call check_config again.']
    for entry in errors[:12]:
        line = entry.get('line')
        where = f'line {line}: ' if line else ''
        lines.append(f'- {where}{entry.get("message")}')
    extra = len(errors) - 12
    if extra > 0:
        lines.append(f'- {extra} more problems.')
    return redact_secrets('\n'.join(lines))


def consider_submission(config: str, run_dir: str | None = None) -> tuple[bool, str, int]:
    """
    Accept a ``submit_config`` payload, or return the problems.

    Comments that sit between options are moved above the model path first,
    so a small model is not asked to repair that itself. Missing files and
    ``path/to/`` placeholders are not accepted.
    """
    from dgenerate.assistant.prompt import lift_comments_between_options
    lifted = lift_comments_between_options(config or '')
    check_dir = run_dir if run_dir is not None else _TOOL_RUN_DIR
    if not lifted.strip():
        return False, check_config_text(lifted, run_dir=check_dir), 0
    report = check_config(lifted, run_dir=check_dir)
    if not _submission_problems(report):
        return True, lifted, int(report.get('invocations') or 0)
    return False, check_config_text(lifted, run_dir=check_dir), 0


def _comment_between_options(text: str) -> list[dict]:
    """A ``#`` comment between options ends the invocation, so the next option has no model path."""
    errors = []
    in_invocation = False
    comment_line = None
    for number, raw in enumerate(text.splitlines(), 1):
        stripped = raw.strip()
        if not stripped:
            in_invocation = False
            comment_line = None
            continue
        if stripped.startswith('#'):
            if in_invocation:
                comment_line = number
            continue
        if stripped.startswith('-'):
            if comment_line is not None:
                errors.append({
                    'line': number,
                    'message': (
                        f'The # comment on line {comment_line} sits between options and ends '
                        'the invocation, so this option runs with no model path. Move that '
                        'comment to above the model path, or delete it. Keep every option on '
                        'the next line, starting with -.'),
                })
            comment_line = None
            continue
        if stripped.startswith(('\\', '{%', '{{', '{#')):
            in_invocation = False
            comment_line = None
            continue
        in_invocation = True
        comment_line = None
    return errors


def _explain_parse_error(message: str) -> str:
    """
    Argparse's missing ``model_path`` means this invocation is only options.

    A blank line, or a wrapped line that does not start with ``-``, ended the
    invocation that holds the model path. The next ``--`` line is then its own
    command.
    """
    bare = message.removeprefix('dgenerate: error: ').strip()
    if bare == 'the following arguments are required: model_path':
        return ('This line was run on its own, with no model path. A # comment, a blank '
                'line, or a wrapped line that does not start with - ended the invocation '
                'above. Move a # comment to above the model path. Put this option back '
                'with that invocation. Do not wrap --prompts, and leave a {{ }} expression '
                'on the line it already occupies.')
    return message


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print('usage: python -m dgenerate.assistant.check CONFIG', file=sys.stderr)
        return 2
    with open(argv[0], encoding='utf-8') as f:
        text = f.read()
    report = check_config(text)
    sys.stdout.write(json.dumps(report) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
