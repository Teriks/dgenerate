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

import diffusers
import diffusers.loaders

import dgenerate.exceptions as _d_exceptions
import dgenerate.hfhub as _hfhub
import dgenerate.memoize as _d_memoize
import dgenerate.memory as _memory
import dgenerate.messages as _messages
import dgenerate.pipelinewrapper.enums as _enums
import dgenerate.pipelinewrapper.util as _pipelinewrapper_util
import dgenerate.textprocessing as _textprocessing
import dgenerate.torchutil as _torchutil
import dgenerate.types as _types
from dgenerate.memoize import memoize as _memoize
import dgenerate.pipelinewrapper.constants as _constants
import dgenerate.pipelinewrapper.uris.exceptions as _exceptions
import dgenerate.pipelinewrapper.uris.util as _util

_unet_uri_parser = _textprocessing.ConceptUriParser(
    'UNet', [
        'revision',
        'variant',
        'subfolder',
        'weight-name',
        'dtype',
        'quantizer',
        'compile'
    ]
)

_unet_cache = _d_memoize.create_object_cache(
    'unet', cache_type=_memory.SizedConstrainedObjectCache
)


class UNetUri:
    """
    Representation of ``--unet`` URI.
    """

    # pipelinewrapper.uris.util.get_uri_accepted_args_schema metadata

    NAMES = ['UNet']

    @staticmethod
    def help():
        import dgenerate.arguments as _a
        return _a.get_raw_help_text('--unet')

    OPTION_ARGS = {
        'dtype': ['float16', 'bfloat16', 'float32']
    }

    FILE_ARGS = {
        'model': {'mode': ['in', 'dir'], 'filetypes': [('Models', ['*.safetensors', '*.pt', '*.pth', '*.ckpt', '*.bin'])]}
    }

    # ===

    @property
    def model(self) -> str:
        """
        Model path, huggingface slug, file path, or blob link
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

    @property
    def compile(self) -> bool:
        """Compile this UNet's repeated blocks."""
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
        :param compile: compile this UNet's repeated blocks

        :raises InvalidUNetUriError: If ``quantizer`` is specified and ``model`` or ``weight_name``
            points to a single file (not supported). Or if ``dtype`` is passed an
            invalid data type string.
        """

        names_file = _hfhub.is_single_file_model_load(model) or (
            bool(weight_name) and _hfhub.is_single_file_model_load(weight_name))
        if names_file and quantizer:
            raise _exceptions.InvalidUNetUriError(
                'specifying a UNet quantizer URI is only supported for Hugging Face '
                'repository loads from a repo slug or disk path, single file loads are not supported.')

        self._model = model
        self._revision = revision
        self._variant = variant
        self._weight_name = weight_name
        self._quantizer = quantizer
        self._compile = bool(compile)

        try:
            self._dtype = _enums.get_data_type_enum(dtype) if dtype else None
        except ValueError:
            raise _exceptions.InvalidUNetUriError(
                f'invalid dtype string, must be one of: {_textprocessing.oxford_comma(_enums.supported_data_type_strings(), "or")}')

        self._subfolder = subfolder

    def load(self,
             variant_fallback: _types.OptionalString = None,
             dtype_fallback: _enums.DataType = _enums.DataType.AUTO,
             original_config: _types.OptionalPath = None,
             auth_token: _types.OptionalString = None,
             local_files_only: bool = False,
             no_cache: bool = False,
             device_map: str | None = None,
             unet_class=diffusers.UNet2DConditionModel):
        """
        Load a UNet of type :py:class:`diffusers.UNet2DConditionModel`

        :param variant_fallback: If the URI does not specify a variant, use this variant.
        :param dtype_fallback: If the URI does not specify a dtype, use this dtype.
        :param original_config: Path to original model configuration for single file checkpoints, URL or `.yaml` file on disk.
        :param auth_token: optional huggingface auth token.
        :param local_files_only: avoid downloading files and only look for cached files
            when the model path is a huggingface slug or blob link
        :param no_cache: If True, force the returned object not to be cached by the memoize decorator.
        :param device_map: device placement strategy for quantized models, defaults to ``None``

        :param unet_class: UNet class

        :raises ModelNotFoundError: If the model could not be found.

        :return: :py:class:`diffusers.UNet2DConditionModel`
        """
        def cache_all(e):
            raise _exceptions.UNetUriLoadError(
                f'error loading unet "{self.model}": {e}') from e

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
    def _enforce_cache_size(new_unet_size):
        _unet_cache.enforce_cpu_mem_constraints(
            _constants.UNET_CACHE_MEMORY_CONSTRAINTS,
            size_var='unet_size',
            new_object_size=new_unet_size)

    @_memoize(_unet_cache,
              exceptions={'local_files_only'},
              hasher=lambda args: _d_memoize.args_cache_key(args, {'self': _d_memoize.property_hasher}),
              on_hit=lambda key, hit: _d_memoize.simple_cache_hit_debug("Torch UNet", key, hit),
              on_create=lambda key, new: _d_memoize.simple_cache_miss_debug("Torch UNet", key, new))
    def _load(self,
              variant_fallback: _types.OptionalString = None,
              dtype_fallback: _enums.DataType = _enums.DataType.AUTO,
              original_config: _types.OptionalPath = None,
              auth_token: _types.OptionalString = None,
              local_files_only: bool = False,
              no_cache: bool = False,
              device_map: str | None = None,
              unet_class=diffusers.UNet2DConditionModel) -> diffusers.UNet2DConditionModel:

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

        if self.quantizer:
            quant_config = _util.get_quantizer_uri_class(
                self.quantizer,
                _exceptions.InvalidUNetUriError
            ).parse(self.quantizer).to_config(torch_dtype)
        else:
            quant_config = None

        if _hfhub.is_single_file_model_load(model_path):
            try:
                original_config = _hfhub.download_non_hf_slug_config(
                    original_config, local_files_only=local_files_only, auth_token=auth_token) if original_config else None
            except _hfhub.NonHFConfigDownloadError as e:
                raise _exceptions.UNetUriLoadError(
                    f'original config file "{original_config}" for UNet could not be downloaded: {e}'
                ) from e

            estimated_memory_use = _pipelinewrapper_util.estimate_model_memory_use(
                repo_id=model_path,
                revision=self.revision,
                local_files_only=local_files_only,
                auth_token=auth_token
            )

            self._enforce_cache_size(estimated_memory_use)

            try:
                unet = _pipelinewrapper_util.single_file_load_sub_module(
                    path=model_path,
                    class_name=unet_class.__name__,
                    library_name='diffusers',
                    name=component_subfolder if component_subfolder else 'unet',
                    auth_token=auth_token,
                    original_config=original_config,
                    local_files_only=local_files_only,
                    revision=self.revision,
                    dtype=torch_dtype
                )
            except FileNotFoundError as e:
                # cannot find configs
                raise _d_exceptions.ModelNotFoundError(e) from e
            except diffusers.loaders.single_file.SingleFileComponentError as e:
                raise _exceptions.UNetUriLoadError(
                    f'Failed to load UNet from single file checkpoint {model_path}, '
                    f'make sure the file contains a UNet.') from e

            estimated_memory_use = _torchutil.estimate_module_memory_usage(unet)
        else:
            if original_config:
                raise _exceptions.UNetUriLoadError(
                    'specifying original_config file for UNet '
                    'is only supported for single file loads.')

            estimated_memory_use = _pipelinewrapper_util.estimate_model_memory_use(
                repo_id=model_path,
                revision=self.revision,
                variant=variant,
                subfolder=component_subfolder,
                local_files_only=local_files_only,
                auth_token=auth_token
            )

            self._enforce_cache_size(estimated_memory_use)

            unet = unet_class.from_pretrained(
                model_path,
                revision=self.revision,
                variant=variant,
                torch_dtype=torch_dtype,
                subfolder=component_subfolder,
                token=auth_token,
                original_config=original_config,
                local_files_only=local_files_only,
                quantization_config=quant_config,
                device_map=device_map
            )

        _messages.debug_log('Estimated Torch UNet Memory Use:',
                            _memory.bytes_best_human_unit(estimated_memory_use))

        _util._patch_module_to_for_sized_cache(_unet_cache, unet)

        # noinspection PyTypeChecker
        return unet, _d_memoize.CachedObjectMetadata(
            size=estimated_memory_use,
            skip=self.quantizer or no_cache
        )

    @staticmethod
    def parse(uri: _types.Uri) -> 'UNetUri':
        """
        Parse a ``--unet`` uri and return an object representing its constituents

        :param uri: string with ``--unet`` uri syntax

        :raise InvalidUNetUriError:

        :return: :py:class:`.UNetUri`
        """
        try:
            r = _unet_uri_parser.parse(uri)

            dtype = r.args.get('dtype')

            supported_dtypes = _enums.supported_data_type_strings()
            if dtype is not None and dtype not in supported_dtypes:
                raise _exceptions.InvalidUNetUriError(
                    f'Torch UNet "dtype" must be {", ".join(supported_dtypes)}, '
                    f'or left undefined, received: {dtype}')

            return UNetUri(
                model=r.concept,
                revision=r.args.get('revision', None),
                variant=r.args.get('variant', None),
                dtype=dtype,
                subfolder=r.args.get('subfolder', None),
                weight_name=r.args.get('weight-name', None),
                quantizer=r.args.get('quantizer', None),
                compile=_util.parse_compile_argument(
                    r.args.get('compile'), _exceptions.InvalidUNetUriError))
        except _textprocessing.ConceptUriParseError as e:
            raise _exceptions.InvalidUNetUriError(e) from e
