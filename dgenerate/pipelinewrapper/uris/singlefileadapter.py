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
Single file loading for guidance models that diffusers gives no ``from_single_file``.

The model configuration is read from the tensor shapes, so only layouts whose
shapes settle the whole configuration are accepted.
"""

import re

import diffusers
import torch

import dgenerate.hfhub as _hfhub


class UnsupportedSingleFileError(Exception):
    """The file is not a layout that can be loaded without a ``config.json``."""


def load_single_file(model_class: type,
                     path: str,
                     revision: str | None = None,
                     torch_dtype: torch.dtype | None = None,
                     token: str | None = None,
                     local_files_only: bool = False):
    """
    Load a :py:class:`diffusers.T2IAdapter`, :py:class:`diffusers.FluxControlNetModel`,
    or :py:class:`diffusers.HunyuanDiT2DControlNetModel` from one weight file.

    :param model_class: the class to load
    :param path: file path or Hugging Face blob link
    :param revision: repository revision for a blob link
    :param torch_dtype: dtype of the loaded weights, ``None`` keeps the dtype in the file
    :param token: Hugging Face token
    :param local_files_only: do not download
    :raises UnsupportedSingleFileError: If the file has another layout.
    :return: an instance of ``model_class``
    """
    import accelerate
    from diffusers.loaders.single_file_utils import load_single_file_checkpoint

    infer_config, layouts = _LAYOUTS[model_class]

    def unsupported(reason):
        return UnsupportedSingleFileError(
            f'{reason} A single {model_class.__name__} file must be {layouts}. '
            f'Otherwise use a Hugging Face repository, or a folder that holds '
            f'config.json beside the weights.')

    if _hfhub.is_gguf_model(path):
        raise unsupported('GGUF files are not supported here.')

    state_dict = load_single_file_checkpoint(
        path, token=token, revision=revision, local_files_only=local_files_only)

    if model_class is diffusers.T2IAdapter:
        state_dict = _diffusers_t2i_adapter_keys(state_dict)

    try:
        config = infer_config(state_dict)
    except (KeyError, IndexError, ZeroDivisionError) as e:
        raise unsupported('The tensor names or shapes in this file are not recognized.') from e

    with accelerate.init_empty_weights():
        model = model_class(**config)

    try:
        model.load_state_dict(state_dict, strict=True, assign=True)
    except RuntimeError as e:
        raise unsupported('The tensors in this file do not fit the model.') from e

    if torch_dtype is not None:
        model.to(dtype=torch_dtype)
    return model.eval()


def _count(state_dict, prefix: str) -> int:
    """How many numbered modules are directly under ``prefix``."""
    return len({key[len(prefix):].split('.', 1)[0] for key in state_dict if key.startswith(prefix)})


def _diffusers_t2i_adapter_keys(state_dict: dict) -> dict:
    """
    Rename the original TencentARC T2I Adapter layout to the diffusers layout.

    The original full adapter keeps every residual block in one flat list. A
    stage that changes the channel count starts with ``in_conv``, so the first
    one after block 0 gives the number of blocks in each stage. The original
    light adapter nests its residual blocks as ``body.N.body.M``.
    """
    if any(key.startswith('adapter.') for key in state_dict):
        return state_dict

    if 'conv_in.weight' not in state_dict:
        return {
            'adapter.' + re.sub(r'^(body\.\d+)\.body\.', r'\1.resnets.', key): value
            for key, value in state_dict.items()}

    stage_starts = [
        int(match.group(1)) for match in
        (re.fullmatch(r'body\.(\d+)\.in_conv\.weight', key) for key in state_dict) if match]
    blocks = min((start for start in stage_starts if start), default=0)
    if not blocks:
        return state_dict

    def rename(match):
        index = int(match.group(1))
        name = match.group(2)
        if name.startswith('in_conv.'):
            return f'body.{index // blocks}.{name}'
        return f'body.{index // blocks}.resnets.{index % blocks}.{name}'

    return {
        'adapter.' + re.sub(r'^body\.(\d+)\.(.+)$', rename, key): value
        for key, value in state_dict.items()}


def _t2i_adapter_config(state_dict: dict) -> dict:
    stages = _count(state_dict, 'adapter.body.')
    full = 'adapter.conv_in.weight' in state_dict
    if full:
        input_channels = state_dict['adapter.conv_in.weight'].shape[1]
        channels = [state_dict[f'adapter.body.{i}.resnets.0.block1.weight'].shape[0]
                    for i in range(stages)]
    else:
        input_channels = state_dict['adapter.body.0.in_conv.weight'].shape[1]
        # The last light stage repeats the last channel count.
        channels = [state_dict[f'adapter.body.{i}.out_conv.weight'].shape[0]
                    for i in range(stages - 1)]

    # The input is a 1 or 3 channel image, unshuffled by 8, or by 16 for SDXL.
    # The two full adapters otherwise have the same tensors.
    adapter_type, image_channels, downscale = {
        (True, 64): ('full_adapter', 1, 8),
        (True, 192): ('full_adapter', 3, 8),
        (True, 256): ('full_adapter_xl', 1, 16),
        (True, 768): ('full_adapter_xl', 3, 16),
        (False, 64): ('light_adapter', 1, 8),
        (False, 192): ('light_adapter', 3, 8),
    }[(full, input_channels)]
    return {
        'in_channels': image_channels,
        'channels': channels,
        'num_res_blocks': _count(state_dict, 'adapter.body.0.resnets.'),
        'downscale_factor': downscale,
        'adapter_type': adapter_type,
    }


def _flux_controlnet_config(state_dict: dict) -> dict:
    inner_dim, in_channels = state_dict['x_embedder.weight'].shape
    head_dim = state_dict['transformer_blocks.0.attn.norm_q.weight'].shape[0]
    if head_dim != 128:
        # The rotary axis sizes are not stored. The usual ones add up to 128.
        raise KeyError('axes_dims_rope')
    mode = state_dict.get('controlnet_mode_embedder.weight')
    hint = state_dict.get('input_hint_block.conv_out.weight')
    return {
        'in_channels': in_channels,
        'num_layers': _count(state_dict, 'transformer_blocks.'),
        'num_single_layers': _count(state_dict, 'single_transformer_blocks.'),
        'attention_head_dim': head_dim,
        'num_attention_heads': inner_dim // head_dim,
        'joint_attention_dim': state_dict['context_embedder.weight'].shape[1],
        'pooled_projection_dim':
            state_dict['time_text_embed.text_embedder.linear_1.weight'].shape[1],
        'guidance_embeds':
            'time_text_embed.guidance_embedder.linear_1.weight' in state_dict,
        'num_mode': None if mode is None else mode.shape[0],
        'conditioning_embedding_channels': None if hint is None else hint.shape[0],
    }


def _hunyuan_dit_controlnet_config(state_dict: dict) -> dict:
    hidden_size, in_channels, patch_size, _ = state_dict['pos_embed.proj.weight'].shape
    head_dim = state_dict['blocks.0.attn1.norm_q.weight'].shape[0]
    feed_forward = state_dict['blocks.0.ff.net.0.proj.weight'].shape[0]
    text_len_t5 = state_dict['time_extra_emb.pooler.positional_embedding'].shape[0] - 1
    text_len, cross_attention_dim = state_dict['text_embedding_padding'].shape
    return {
        'num_attention_heads': hidden_size // head_dim,
        'attention_head_dim': head_dim,
        'in_channels': in_channels,
        'patch_size': patch_size,
        # Not used by the forward pass. This is the value of the published models.
        'sample_size': 128,
        'hidden_size': hidden_size,
        # The model has half of the transformer's blocks, less one.
        'transformer_num_layers': 2 * (_count(state_dict, 'blocks.') + 1),
        # The model truncates hidden_size * mlp_ratio. The half keeps rounding
        # from landing one below the stored width.
        'mlp_ratio': (feed_forward + 0.5) / hidden_size,
        'cross_attention_dim': cross_attention_dim,
        'cross_attention_dim_t5': state_dict['text_embedder.linear_1.weight'].shape[1],
        'pooled_projection_dim':
            state_dict['time_extra_emb.pooler.c_proj.weight'].shape[0],
        'text_len': text_len - text_len_t5,
        'text_len_t5': text_len_t5,
        'use_style_cond_and_image_meta_size':
            'time_extra_emb.style_embedder.weight' in state_dict,
    }


_LAYOUTS = {
    diffusers.T2IAdapter: (
        _t2i_adapter_config,
        'a T2I Adapter in the diffusers layout or the original TencentARC layout'),
    diffusers.FluxControlNetModel: (
        _flux_controlnet_config, 'a Flux ControlNet in the diffusers layout'),
    diffusers.HunyuanDiT2DControlNetModel: (
        _hunyuan_dit_controlnet_config, 'a Hunyuan-DiT ControlNet in the diffusers layout'),
}
