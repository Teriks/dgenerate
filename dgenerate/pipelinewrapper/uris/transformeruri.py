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

import contextlib

import diffusers

import dgenerate.hfhub as _hfhub
import dgenerate.memoize as _d_memoize
import dgenerate.memory as _memory
import dgenerate.messages as _messages
import dgenerate.pipelinewrapper.enums as _enums
import dgenerate.pipelinewrapper.ggufcompat as _ggufcompat
import dgenerate.pipelinewrapper.safetensorscompat as _safetensorscompat
import dgenerate.pipelinewrapper.sdnqload as _sdnqload
import dgenerate.pipelinewrapper.singlefilecompat as _singlefilecompat
import dgenerate.pipelinewrapper.util as _pipelinewrapper_util
import dgenerate.textprocessing as _textprocessing
import dgenerate.types as _types
from dgenerate.memoize import memoize as _memoize
import dgenerate.pipelinewrapper.constants as _constants
import dgenerate.pipelinewrapper.uris.exceptions as _exceptions
import dgenerate.pipelinewrapper.uris.util as _util

# Classes ``load`` is called with. Image pipelines use
# ``diffusion_transformer_class``; video pipelines use their own family class.
TransformerModel = (
    diffusers.SD3Transformer2DModel
    | diffusers.FluxTransformer2DModel
    | diffusers.Flux2Transformer2DModel
    | diffusers.ZImageTransformer2DModel
    | diffusers.QwenImageTransformer2DModel
    | diffusers.QwenImage21Transformer2DModel
    | diffusers.Krea2Transformer2DModel
    | diffusers.HunyuanDiT2DModel
    | diffusers.HunyuanImageTransformer2DModel
    | diffusers.Kandinsky5Transformer3DModel
    | diffusers.LTXVideoTransformer3DModel
    | diffusers.LTX2VideoTransformer3DModel
    | diffusers.WanTransformer3DModel
    | diffusers.WanVACETransformer3DModel
    | diffusers.WanAnimateTransformer3DModel
    | diffusers.WanAnimate2Transformer3DModel
    | diffusers.HunyuanVideo15Transformer3DModel
    | diffusers.MotifVideoTransformer3DModel
)

_transformer_uri_parser = _textprocessing.ConceptUriParser(
    'Transformer', [
        'model',
        'revision',
        'variant',
        'subfolder',
        'weight-name',
        'dtype',
        'quantizer',
        'compile'
    ]
)

_transformer_cache = _d_memoize.create_object_cache(
    'transformer', cache_type=_memory.SizedConstrainedObjectCache
)


class TransformerUri:
    """
    Representation of ``--transformer`` URI.
    """

    # pipelinewrapper.uris.util.get_uri_accepted_args_schema metadata

    NAMES = ['Transformer']

    @staticmethod
    def help():
        import dgenerate.arguments as _a
        return _a.get_raw_help_text('--transformer')

    OPTION_ARGS = {
        'dtype': ['float16', 'bfloat16', 'float32']
    }

    FILE_ARGS = {
        'model': {'mode': ['in', 'dir'], 'filetypes': [('Models', ['*.safetensors', '*.gguf', '*.pt', '*.pth', '*.ckpt', '*.bin'])]}
    }

    # ===

    @property
    def model(self) -> str:
        """
        Model path, huggingface slug
        """
        return self._model

    @property
    def revision(self) -> _types.OptionalString:
        """
        Model repo revision
        """
        return self._revision

    @property
    def variant(self) -> _types.OptionalString:
        """
        Model repo variant
        """
        return self._variant

    @property
    def subfolder(self) -> _types.OptionalPath:
        """
        Model repo subfolder
        """
        return self._subfolder

    @property
    def weight_name(self) -> _types.OptionalName:
        """
        File name inside a repository or folder.
        """
        return self._weight_name

    @property
    def dtype(self) -> _enums.DataType | None:
        """
        Model dtype (precision)
        """
        return self._dtype

    @property
    def quantizer(self) -> _types.OptionalUri:
        """
        ``--quantizer`` URI override
        """
        return self._quantizer

    @quantizer.setter
    def quantizer(self, value: _types.OptionalUri):
        self._quantizer = value

    @property
    def compile(self) -> bool:
        """Compile this transformer's repeated blocks."""
        return self._compile

    def __init__(self,
                 model: str,
                 revision: _types.OptionalString = None,
                 variant: _types.OptionalString = None,
                 subfolder: _types.OptionalString = None,
                 weight_name: _types.OptionalName = None,
                 dtype: _enums.DataType | str | None = None,
                 quantizer: _types.OptionalUri = None,
                 compile: bool = False):
        """
        :param model: model path
        :param revision: model revision (branch name)
        :param variant: model variant, for example ``fp16``
        :param subfolder: model subfolder
        :param weight_name: file name inside a repository or folder
        :param dtype: model data type (precision)
        :param quantizer: ``--quantizer`` URI override
        :param compile: compile this transformer's repeated blocks

        :raises InvalidTransformerUriError: If ``dtype`` is passed an invalid data type string,
            or if ``quantizer`` is specified and ``model`` or ``weight_name`` points to a single file.
        """

        names_file = _hfhub.is_single_file_model_load(model) or (
            bool(weight_name) and _hfhub.is_single_file_model_load(weight_name))
        if names_file and quantizer:
            if _hfhub.is_gguf_model(model) or (weight_name and _hfhub.is_gguf_model(weight_name)):
                raise _exceptions.InvalidTransformerUriError(
                    'A GGUF --transformer file is already quantized. '
                    'Do not set quantizer on the transformer URI.')
            raise _exceptions.InvalidTransformerUriError(
                'specifying a Transformer quantizer URI is only supported for Hugging Face '
                'repository loads.')

        self._model = model
        self._revision = revision
        self._variant = variant
        self._subfolder = subfolder
        self._weight_name = weight_name
        self._quantizer = quantizer
        self._compile = bool(compile)

        try:
            self._dtype = _enums.get_data_type_enum(dtype) if dtype else None
        except ValueError:
            raise _exceptions.InvalidTransformerUriError(
                f'invalid dtype string, must be one of: '
                f'{_textprocessing.oxford_comma(_enums.supported_data_type_strings(), "or")}')

    def load(self,
             variant_fallback: _types.OptionalString = None,
             dtype_fallback: _enums.DataType = _enums.DataType.AUTO,
             original_config: _types.OptionalPath = None,
             auth_token: _types.OptionalString = None,
             local_files_only: bool = False,
             no_cache: bool = False,
             device_map: str | None = None,
             config: _types.OptionalString = None,
             config_subfolder: _types.OptionalString = None,
             dequantize: bool = False,
             model_type: _enums.ModelType | str | None = None,
             transformer_class: type[TransformerModel] = diffusers.SD3Transformer2DModel,
             ) -> TransformerModel:
        """
        Load a Diffusers transformer from a URI.

        :param variant_fallback: If the URI does not specify a variant, use this variant.
        :param dtype_fallback: If the URI does not specify a dtype, use this dtype.
        :param original_config: Path to original model configuration for single file checkpoints, URL or `.yaml` file on disk.
        :param auth_token: optional huggingface auth token.
        :param local_files_only: avoid downloading files and only look for cached files
            when the model path is a huggingface slug or blob link
        :param no_cache: If True, force the returned object not to be cached by the memoize decorator.
        :param device_map: device placement strategy for quantized models, defaults to ``None``
        :param config: Repository or folder that supplies the transformer config for single file loads.
        :param config_subfolder: Transformer directory inside ``config``.
        :param dequantize: Load a ComfyUI pre-quantized ``.safetensors`` checkpoint
            with dense weights instead of keeping them packed, for example so LoRAs can be fused.
        :param model_type: ``--model-type`` hint, mostly for single-file loads.
            When no pipeline config is given and the file's tensors match both
            a base repo and an edit or Klein KV sibling, this picks the sibling.
            A repository plus ``--transformer`` already names the pipeline, so
            the hint is unused.

        :param transformer_class: Diffusers transformer class to construct.
            Image pipelines pass :func:`dgenerate.pipelinewrapper.pipelines.diffusion_transformer_class`.
            Video pipelines pass the class for that family.

        :raises ModelNotFoundError: If the model could not be found.

        :return: an instance of ``transformer_class``
        """
        def cache_all(e):
            raise _exceptions.TransformerUriLoadError(
                f'error loading transformer "{self.model}": {e}') from e

        with _hfhub.with_hf_errors_as_model_not_found(cache_all):
            args = locals()
            args.pop('self')
            args.pop('cache_all')
            loaded = self._load(**args)

            def reload():
                fresh = dict(args)
                fresh['no_cache'] = True
                return self._load(**fresh)

            loaded = _util.reuse_lora_free_module(loaded, reload)
            _util.mark_compile_requested(loaded, self.compile)
            return loaded

    @staticmethod
    def _enforce_cache_size(new_transformer_size):
        _transformer_cache.enforce_cpu_mem_constraints(
            _constants.TRANSFORMER_CACHE_MEMORY_CONSTRAINTS,
            size_var='transformer_size',
            new_object_size=new_transformer_size)

    @_memoize(_transformer_cache,
              exceptions={'local_files_only'},
              # The same file can build a base repo or an edit / Klein KV
              # sibling. Hash the canonical --model-type string so the enum
              # and the string form share one entry.
              hasher=lambda args: _d_memoize.args_cache_key(args, {
                  'self': _d_memoize.property_hasher,
                  'model_type': lambda model_type: (
                      None if model_type is None else _enums.get_model_type_string(model_type)),
              }),
              on_hit=lambda key, hit: _d_memoize.simple_cache_hit_debug("Torch Transformer", key, hit),
              on_create=lambda key, new: _d_memoize.simple_cache_miss_debug("Torch Transformer", key, new))
    def _load(self,
              variant_fallback: _types.OptionalString = None,
              dtype_fallback: _enums.DataType = _enums.DataType.AUTO,
              original_config: _types.OptionalPath = None,
              auth_token: _types.OptionalString = None,
              local_files_only: bool = False,
              no_cache: bool = False,
              device_map: str | None = None,
              config: _types.OptionalString = None,
              config_subfolder: _types.OptionalString = None,
              dequantize: bool = False,
              model_type: _enums.ModelType | str | None = None,
              transformer_class: type[TransformerModel] = diffusers.SD3Transformer2DModel,
              ) -> TransformerModel:

        if self.dtype is None:
            torch_dtype = _enums.get_torch_dtype(dtype_fallback)
        else:
            torch_dtype = _enums.get_torch_dtype(self.dtype)

        if self.variant is None:
            variant = variant_fallback
        elif self.variant == 'null':
            variant = None
        else:
            variant = self.variant

        model_path, component_subfolder = _hfhub.materialize_named_weight(
            self.model,
            weight_name=self.weight_name,
            revision=self.revision,
            subfolder=self.subfolder,
            local_files_only=local_files_only,
            auth_token=auth_token)

        gguf_file = _hfhub.is_gguf_model(model_path) or _hfhub.is_gguf_model(self.model)
        if gguf_file:
            if self.quantizer:
                raise _exceptions.InvalidTransformerUriError(
                    'A GGUF --transformer file is already quantized. '
                    'Do not set quantizer on the transformer URI.')
            if not getattr(diffusers.utils, 'is_gguf_available', lambda: True)():
                raise _exceptions.TransformerUriLoadError(
                    'Loading a GGUF transformer requires the gguf package.')
            quant_config = diffusers.GGUFQuantizationConfig(compute_dtype=torch_dtype)
            # Sequential offload rebuilds parameters on the meta device.
            # GGUFParameter has to keep its quant type across that rebuild.
            _ggufcompat.install_gguf_patches()
        elif self.quantizer:
            quant_config = _util.get_quantizer_uri_class(
                self.quantizer,
                _exceptions.InvalidTransformerUriError
            ).parse(self.quantizer).to_config(torch_dtype)
        else:
            quant_config = None

        prequantized_sdnq = None
        if not gguf_file and not _hfhub.is_single_file_model_load(model_path):
            prequantized_sdnq = _sdnqload.sdnq_config_for_component(
                model_path,
                subfolder=component_subfolder,
                revision=self.revision,
                token=auth_token,
                local_files_only=local_files_only)
            requantize_error = _sdnqload.sdnq_requantize_error(self.quantizer, prequantized_sdnq)
            if requantize_error:
                raise _exceptions.TransformerUriLoadError(requantize_error)
            if prequantized_sdnq is not None:
                # A second SDNQConfig would quantize the checkpoint again.
                quant_config = None

        if quant_config is not None:
            import dgenerate.pipelinewrapper.quant_skips as _quant_skips
            _quant_skips.apply_architecture_quant_skips(quant_config, transformer_class)

        if _hfhub.is_single_file_model_load(model_path):
            try:
                original_config = _hfhub.download_non_hf_slug_config(
                    original_config, local_files_only=local_files_only, auth_token=auth_token) if original_config else None
            except _hfhub.NonHFConfigDownloadError as e:
                raise _exceptions.TransformerUriLoadError(
                    f'original config file "{original_config}" for Transformer could not be downloaded: {e}'
                ) from e

            estimated_memory_use = _pipelinewrapper_util.estimate_model_memory_use(
                repo_id=model_path,
                revision=self.revision,
                local_files_only=local_files_only,
                auth_token=auth_token
            )

            self._enforce_cache_size(estimated_memory_use)

            _singlefilecompat.register_single_file_classes()

            single_file_source = model_path
            already_converted = False
            comfy_quant = None
            if not gguf_file and _safetensorscompat.is_comfy_quantized(model_path):
                # Another quantizer, or LoRA fusion, needs dense weights.
                try:
                    comfy_quant = _safetensorscompat.load_checkpoint(
                        model_path, torch_dtype, dequantize=dequantize or quant_config is not None)
                except _safetensorscompat.ComfyQuantError as e:
                    raise _exceptions.TransformerUriLoadError(str(e)) from e
                single_file_source = comfy_quant.checkpoint
                if quant_config is None:
                    quant_config = comfy_quant.quantization_config
            explicit_config = config
            if gguf_file:
                checkpoint, config, config_subfolder, already_converted = _ggufcompat.plan_gguf_load(
                    model_path, config, config_subfolder,
                    token=auth_token, local_files_only=local_files_only)
                if checkpoint is not None:
                    single_file_source = checkpoint

            single_file_kwargs = dict(
                token=auth_token,
                revision=self.revision,
                torch_dtype=torch_dtype,
                original_config=original_config,
                local_files_only=local_files_only,
                quantization_config=quant_config,
                device_map=device_map)
            # An explicit config is the pipeline the user named (repository
            # plus --transformer). ``model_type`` is only a hint for the
            # single-file case where that pipeline was not supplied.
            if explicit_config is None:
                detected = _singlefilecompat.single_file_pretrained_repo_for_model_path(
                    model_path,
                    auth_token=auth_token,
                    local_files_only=local_files_only,
                    model_type=model_type)
                if detected:
                    config = detected
                    config_subfolder = config_subfolder or component_subfolder or 'transformer'
            if config:
                single_file_kwargs['config'] = config
                if config_subfolder:
                    single_file_kwargs['subfolder'] = config_subfolder
            from_single_file = _singlefilecompat.bind_from_single_file(transformer_class)
            if getattr(transformer_class, '__name__', '') in (
                    'MiniMaxH3Transformer3DModel', 'MiniMaxH3ImageTransformer2DModel'):
                import dgenerate.pipelinewrapper.minimaxh3 as _minimax
                curve_dim = _minimax.curve_time_embed_dim(single_file_source)
                if curve_dim is None and isinstance(model_path, str):
                    curve_dim = _minimax.curve_time_embed_dim(model_path)
                if curve_dim is not None:
                    single_file_kwargs['time_embed_dim'] = curve_dim
            minimax_file = getattr(transformer_class, '__name__', '') in (
                'MiniMaxH3Transformer3DModel', 'MiniMaxH3ImageTransformer2DModel')
            if minimax_file:
                import dgenerate.pipelinewrapper.minimaxh3 as _minimax_load
                load_context = _minimax_load.keep_missing_weights_addressable()
            else:
                load_context = contextlib.nullcontext()
            with load_context:
                if already_converted:
                    with _ggufcompat.skip_diffusers_reconvert():
                        transformer = from_single_file(single_file_source, **single_file_kwargs)
                elif comfy_quant is not None:
                    with comfy_quant.conversion_guard(transformer_class):
                        transformer = from_single_file(single_file_source, **single_file_kwargs)
                else:
                    transformer = from_single_file(single_file_source, **single_file_kwargs)
            if getattr(transformer_class, '__name__', '') in (
                    'MiniMaxH3Transformer3DModel', 'MiniMaxH3ImageTransformer2DModel'):
                _minimax.install_cached_curve(transformer)

        else:
            if original_config:
                raise _exceptions.TransformerUriLoadError(
                    'specifying original_config file for Transformer '
                    'is only supported for single file loads.'
                )

            estimated_memory_use = _pipelinewrapper_util.estimate_model_memory_use(
                repo_id=model_path,
                revision=self.revision,
                variant=variant,
                subfolder=component_subfolder,
                local_files_only=local_files_only,
                auth_token=auth_token
            )

            self._enforce_cache_size(estimated_memory_use)

            load_kwargs = dict(
                revision=self.revision,
                variant=variant,
                torch_dtype=torch_dtype,
                subfolder=component_subfolder if component_subfolder else "",
                token=auth_token,
                local_files_only=local_files_only,
                device_map=device_map)
            if quant_config is not None:
                load_kwargs['quantization_config'] = quant_config
            transformer = transformer_class.from_pretrained(model_path, **load_kwargs)

        if gguf_file:
            _ggufcompat.materialize_unquantized_parameters(transformer)

        _messages.debug_log('Estimated Torch Transformer Memory Use:',
                            _memory.bytes_best_human_unit(estimated_memory_use))

        _util._patch_module_to_for_sized_cache(_transformer_cache, transformer)

        # noinspection PyTypeChecker
        return transformer, _d_memoize.CachedObjectMetadata(
            size=estimated_memory_use,
            skip=self.quantizer or no_cache
        )

    @staticmethod
    def parse(uri: _types.Uri) -> 'TransformerUri':
        """
        Parse a ``--transformer`` uri and return an object representing its constituents

        :param uri: string with ``--transformer`` uri syntax

        :raise InvalidTransformerUriError:

        :return: :py:class:`.TransformerUri`
        """
        try:
            r = _transformer_uri_parser.parse(uri)

            dtype = r.args.get('dtype')

            supported_dtypes = _enums.supported_data_type_strings()
            if dtype is not None and dtype not in supported_dtypes:
                raise _exceptions.InvalidTransformerUriError(
                    f'Torch Transformer "dtype" must be {", ".join(supported_dtypes)}, '
                    f'or left undefined, received: {dtype}')

            return TransformerUri(model=r.concept,
                                  revision=r.args.get('revision', None),
                                  variant=r.args.get('variant', None),
                                  dtype=dtype,
                                  subfolder=r.args.get('subfolder', None),
                                  weight_name=r.args.get('weight-name', None),
                                  quantizer=r.args.get('quantizer', False),
                                  compile=_util.parse_compile_argument(
                                      r.args.get('compile'),
                                      _exceptions.InvalidTransformerUriError))
        except _textprocessing.ConceptUriParseError as e:
            raise _exceptions.InvalidTransformerUriError(e) from e
