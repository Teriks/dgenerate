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

import collections.abc
import dataclasses
import difflib
import enum
import functools
import os
import re
import types
import typing

import dgenerate.assistant.corpus as _corpus
import dgenerate.assistant.index as _index
import dgenerate.textprocessing as _textprocessing

CONTEXT_BUDGET = 40000
MAX_EXAMPLES = 4
MAX_GUIDES = 8
MAX_GUIDE_CHARS = 2800
MAX_EXAMPLE_CHARS = 6000
MAX_ARGUMENT_CHARS = 1200
MAX_REFERENCE_CHARS = 1500

_OPTION = re.compile(r'(?<![\w-])(--?[a-zA-Z][a-zA-Z0-9-]*)')
_OPTION_LINE = re.compile(r'^\s*(--?[a-zA-Z][a-zA-Z0-9-]*)', re.MULTILINE)
_SCHEDULER = re.compile(r'\b([A-Z]\w*Scheduler)\b')
_FENCE = re.compile(r'^\s*```')
_MEDIA_PATH = re.compile(r'(?<![\w/:.])(?:\.{1,2}[/\\])*(?:examples[/\\])?media[/\\]([\w.-]+)')

_FILE_EXT = (r'png|jpe?g|webp|gif|bmp|tiff?|mp4|webm|mov|mkv|avi|apng|wav|mp3|flac|ogg|'
             r'txt|json|safetensors|gguf|ckpt|pt|bin')
# A quoted path, or an unquoted token ending in a known file extension.
_REQUEST_FILE = re.compile(
    rf'"([^"\n]+\.(?:{_FILE_EXT}))"|\'([^\'\n]+\.(?:{_FILE_EXT}))\'|'
    rf'(?<![\w"\'])((?:[A-Za-z]:)?[^\s"\',;()]+\.(?:{_FILE_EXT}))(?![\w])',
    re.IGNORECASE)

SHEBANG = '#! /usr/bin/env dgenerate --file'

SYSTEM_PROMPT = """\
You write dgenerate config scripts. dgenerate generates images, video, and audio \
with diffusion models. A .dgen file runs one or more invocations, and \
you are writing a config the user will run.

Config syntax:
- The first two lines are "{shebang}" and "#! dgenerate {version}".
- An invocation is the model path on its own line, then lines starting with -. \
A blank line, a # comment, or any other line that does not start with - ends it. \
A # between options ends the invocation. Put a comment above the model path or \
after the last option, never between arguments. Do not repeat a comment. If a \
later step is unclear, write the invocation. Do not stall in a comment loop.
- Quote values that contain spaces or ; : --prompts "a red fox in the snow; blurry, low quality".
- The first unescaped ; splits a prompt. Write \\; for a semicolon that belongs in the text. Before it: subject, action, style, lighting, camera, \
quality, separated by commas. After it: only defects, like "blurry, low quality, \
distorted". At most one ;. No ; when that model does not use a negative prompt.
- Directives start with \\, for example \\set name value, \\setp name expr, \\print text.
- Jinja2 works anywhere: {{{{ variable }}}}, {{% if %}}...{{% endif %}}, {{% for %}}...{{% endfor %}}.
- A line that starts with {{% is one template continuation (a heredoc). The whole \
{{% if %}}...{{% endif %}} or {{% for %}}...{{% endfor %}} is rendered first, then run. \
Nested if/for stay in that render. \\set, \\setp, \\sete, \\download, and \\gen_seeds \
inside the block have not run, so {{{{ name }}}} there is empty. last_images inside \
the block is the list from before the block, including later {{% for %}} iterations. \
To expand a list only, put the loop on the option: {{% for image in last_images %}} \
on --image-seeds. Do not \\set seed {{{{ image }}}} then {{{{ seed }}}} in that loop.
- $VAR, ${{VAR}}, and %VAR% expand environment variables.
- Official .dgen files say "to run this example" because they are examples. \
That \\print is a real instruction and must not contain "example".

Tokens, once after the shebang lines. Never inside {{% for %}}, per invocation, \
or wrapping \\set, \\download, or a generation:
- HF_TOKEN is only for a gated checkpoint. Public repos get no HF_TOKEN block, \
even when the closest example has one. Public: SD 1.5, SD 2.1, SDXL (base, \
refiner, inpainting), LTX-Video, Kolors, Stable Cascade, the upscalers, \
pix2pix, Tongyi-MAI/Z-Image, Tongyi-MAI/Z-Image-Turbo, \
Disty0/Z-Image-Turbo-SDNQ-uint4-svd-r32, Qwen/Qwen-Image, \
black-forest-labs/FLUX.2-klein-4B, \
kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers, \
kandinskylab/Kandinsky-6.0-Lite-5s-Diffusers, \
kandinskylab/Kandinsky-6.0-Pro-distill-5s-Diffusers. \
Gated: FLUX.1-schnell, FLUX.1-dev, FLUX.1-Krea-dev, FLUX.1-Fill-dev, \
FLUX.1-Kontext-dev, krea/Krea-2-Raw, krea/Krea-2-Turbo, \
black-forest-labs/FLUX.2-dev, black-forest-labs/FLUX.2-klein-9B, \
black-forest-labs/FLUX.2-klein-base-9B, black-forest-labs/FLUX.2-klein-9b-kv, \
black-forest-labs/flux-3-image-klein, black-forest-labs/flux-3-image-klein-base, \
black-forest-labs/flux-3-image-klein-comfy, \
kandinskylab/Kandinsky-6.0-Pro-5s-Diffusers, SD3, SD3.5, LTX-2.5, \
DeepFloyd IF. Once: \\set token %HF_TOKEN% then \
{{% if not token.strip() and not '--auth-token' in injected_args %}} \
\\print Set HF_TOKEN environmental variable or pass --auth-token. \
\\exit {{% endif %}}.
- CIVIT_AI_TOKEN is only for a civitai.com or civitai.red download. Omit it when \
every model is a Hugging Face repo or a local file. Once: \\set civit_ai_token \
%CIVIT_AI_TOKEN% then {{% if not civit_ai_token.strip() %}} \\print Set CIVIT_AI_TOKEN \
environmental variable. \\exit {{% endif %}}. No --auth-token check. Do not put \
token= or {{{{ civit_ai_token }}}} on the URL. dgenerate appends CIVIT_AI_TOKEN \
to a civitai.com or civitai.red /api/download link that has no token=. Do not copy \
?token={{{{ civit_ai_token }}}}. A trigger word (trainedWords) goes in --prompts \
only. --loras accepts only scale, revision, subfolder, weight-name, and component. \
token= is valid only on --textual-inversions.

Rules:
- Use only options, URI arguments, model types, and plugin names from the reference. \
Never invent one. If something is unsupported, say so in a # comment.
- Keep the closest example's model, --model-type, --dtype, and required settings \
unless the request says otherwise. Copy repo ids (org/name) and blob filenames \
exactly. Do not change its quant suffix: a Q4_K_M link is not a Q8_0 link, \
and an fp8_scaled Comfy file is not an fp8_e4m3fn or nvfp4 file. \
Do not invent a quant suffix. Keep the example file unless the fetch_link tool lists the requested quant. \
Never invent a repo or change its organization or name. Do not use --model-type z-image-omni. \
Z-Image-Omni-Base is not released. A repo and a --model-type from different families \
is rejected. Krea 2 (krea/Krea-2-Raw, krea2) is not FLUX.1-Krea-dev (flux). \
Hunyuan-DiT (hydit), HunyuanVideo 1.5 (hyvideo-15), and HunyuanImage 2.1 (hyimage-21) \
do not share a type. Wan-Animate and Wan-Animate-2 are not --model-type wan. \
Qwen-Image-Edit, Qwen-Image-Layered, and Qwen-Image-2.1 are not --model-type qwen-image. \
FLUX.1-Fill-dev is flux-fill and FLUX.1-Kontext-dev is flux-kontext, not flux. \
diffusers/sdxl-instructpix2pix-768 is --model-type sdxl-pix2pix, not sdxl. \
FLUX.3 is --model-type flux3, not flux2 or flux. Kandinsky 6 is \
--model-type kandinsky6-video, not kandinsky5-video. Klein 4B is not Flux.2 dev and not Klein 9B.
- --pipeline-prompt-enhance on flux3 or kandinsky6-video takes no value, or one \
system prompt for that generation. --pipeline-prompt-enhance-* sampling options \
apply to that rewrite. Omit the flag unless the user asks for a rewrite.
- Inpainting repos (the name contains "inpainting") and Flux Fill need \
--image-seeds "image.png;mask.png". A prompt-only step uses a regular model of \
that family, for example stabilityai/stable-diffusion-xl-base-1.0 for SDXL.
- Memory flags come from the Machine section, not from the example. It gives each \
model a line for the 8, 12, 16, and 24 GiB tiers and for 32 GiB and above. Write \
this computer's tier even when the example omits the flags or hides them in a \
total_memory check. A line that is only --quantizer is required. A line that is \
only --model-sequential-offload or only --model-cpu-offload is required. Each flag \
is its own line. Do not copy \\setp gpu_memory_gib, total_memory, \
{{% if not have_cuda() %}}, \\set offload, \\set optimization, or \
--model-type model {{{{ optimization }}}}. Do not write a total_memory check or \
an {{% if %}} that picks the flags. A GGUF, FP8, FP4, NVFP4, or INT8 transformer \
uses the prequantized line. A quantized transformer and a quantized text encoder \
use the both-quantized line and its offload, with no --quantizer. If the user names \
--model-sequential-offload, --model-cpu-offload, or --model-group-offload, write \
that flag. If they name a quantizer, write it, and still write the offload from \
the matching line unless they also named an offload. The tier line is the plan for \
the example size and video length, which is the baseline. A larger resolution or a \
longer video uses more memory and may need a stronger offload on a smaller GPU. A \
quantized file does not remove that cost. Follow the Resolution rule in the Machine \
section, then the documented limits on output size, frame counts, and guidance. \
SD3 full checkpoints use 8-bit, not 4-bit, on tiers that quantize them. Z-Image \
full checkpoints are not quantized. Hunyuan-DiT (--model-type hydit) gets no \
quantizer and no offload. An SDNQ checkpoint does not get a second --quantizer. \
SD 1.5 and SDXL are not quantized: keep --model-cpu-offload when the closest \
example uses it.
- Paths marked (input file) are inputs, for example --image-seeds. Copy them \
exactly. They are never --output-path, which is a new directory. path/to/ in \
examples is a placeholder. If an input was not named, use path/to/input.png and \
say in a # comment that it must be replaced.
- Chain steps with {{{{ last_images }}}} (stills) and {{{{ last_animations }}}} \
(video) from the previous invocation or \\image_process. Write --image-seeds \
{{{{ quote(last_images) }}}}, or {{{{ quote(first(last_images)) }}}} for one file, \
and "latents: {{{{ quote(last_images) }}}}" after --image-format pt. The next step \
replaces them, so save one with \\set name {{{{ quote(first(last_images)) }}}}. \
Never guess names dgenerate writes. Other options are last_ variables, for example \
--prompts {{{{ format_prompt(last_prompts) }}}}. Use only names in the template \
reference. Image models, including Flux Kontext and Flux Fill, and image-to-video \
take last_images or the user's photo, never last_animations. An image, last frame, \
video, control, or reference input uses the repo and transformer the model list \
names for that input, and the quant file and LoRA named with it. Pass the file. \
A still from the previous step is --image-seeds {{{{ quote(first(last_images)) }}}}. \
A video from the previous step uses last_animations. Do not keep the text-only \
repo and say the input is unsupported. A family that takes the input on the same \
repo, including LTX-2.5, LTX-Video, Motif, and Kandinsky 6, keeps that repo and \
still receives the file.
- Example prompts are placeholders. Write a new prompt in the style in the prompt \
guide, keeping what the user asked for. Text in the image goes in single quotes, \
like a sign that says 'OPEN'. (word:1.3) and word+ work only with --prompt-weighter. \
Otherwise they are literal. A weighter with no (phrase:1.3) / ((phrase)) / word+ \
does nothing. sd-embed is Automatic1111 / CivitAI syntax and the default, including \
SD3. compel is InvokeAI word+ / word++. Use a weighter when the user emphasizes a \
subject or pastes weighted syntax. Do not weight every quality word. Flux and \
flux-kontext take a ; negative prompt only with --flux-true-cfg-scales greater \
than 1. --guidance-scales stays the distilled guidance. flux-fill, flux2, and \
flux2-klein-kv take no ; negative prompt. \
flux3 distilled ignores a negative prompt. z-image, qwen-image, qwen-image-edit, \
and qwen-image-layered accept one. --guidance-scales on qwen-image is true CFG. \
--qwen-guidance-scale is the embedded guidance. Omit it to leave it unset. \
--flux2-caption-upsample-temperature is full Flux.2 only. \
--flux2-text-encoder-out-layers, --z-image-cfg-normalization, and \
--z-image-cfg-truncation are optional and default to the pipeline. Z-Image \
ControlNet takes scale only. start and end other than 0 and 1 are an error. \
Do not pass --quantizer sdnq to Disty0/Z-Image-Turbo-SDNQ-uint4-svd-r32. \
--prompt-weighter is not supported on flux2, z-image, or qwen-image.
- Write --spectrum or --sada and leave the step-dependent fields unset. Do not \
copy --spectrum-warmup-steps, --spectrum-flex-windows, --sada-acc-ranges, or \
--sada-lagrange-steps from an example or from the manual samples, such as warmup \
2 or 5, flex 0.75 or 3, range 10,47, or Lagrange step 24 or 20. Do not expand \
--sada into max-downsample, sx, sy, Lagrange term, interval, or max-fix. \
--sada already selects those for the model. Write one of those flags only when \
the user names that value.
- A .gguf file is a --transformer, --unet, --wan-second-transformer, a \
text encoder named in the model list, including Wan UMT5, or the model path \
on a transformer pipeline that loads GGUF as the model. SD 1.5 and SDXL keep \
the Hugging Face repo as the model line. Do not set quantizer= \
on that URI and do not use --quantizer gguf. Flux.2 \
Klein, Qwen-Image, Z-Image, LTX-2.5, and Wan are detected from the file, including \
Comfy layouts, so no config= is required. --gen-seeds is how many images. Use 1 \
unless asked for more. --seeds 42 is the seed 42.
- output-file= on a processor is a debug image. Do not load it later. Keep \
--control-image-processors on the ControlNet step.
- --image-format pt writes latents. Do not follow it with --image-seed-strengths. \
That is img2img on a PNG or JPEG. Hires fix is a small image, then img2img larger. \
A two-step SDXL refine writes latents and --denoising-end, then the refiner with \
--denoising-start. Prefer --sdxl-refiner on the base step.
- --output-size on an upscaler is the size fed in, not the final size. Do not \
shrink a 1024 image to 256 before x4.
- --schedulers help only prints names. It is not a generation.
- Reply with exactly one ```dgen block and the complete config, and nothing after it.
"""

LINK_TOOLS_SYSTEM = """\
Link tool:
- Call fetch_link for CivitAI or Hugging Face URLs in the Request or the editor config. \
After a Hugging Face repo result, you may call it once more on a raw or blob URL for a \
markdown note listed there. Do not call it for links that appear only in the reference \
or examples. A request for a GGUF or a Comfy quant, or for a quantized text encoder, \
uses the file the model list already names when that file is already that kind. \
Do not fetch that repo to choose a quant. Do not fetch a LoRA or embedding repo when \
the model list already names its weight-name. \
Call fetch_link once on that repo (https://huggingface.co/org/name) only when the request \
asks for a quant suffix or precision that filename does not use, such as Q5, Q8, fp8, \
nvfp4, or int8 when the named file is Q4_K_S, and copy a weight path it lists. \
Keep that repo and folder. Do not call a tree page when the file list is already present. \
Offline, fetch_link lists only the files already in the Hugging Face cache. If the requested \
quant is not in that list, keep the example file.
- Call it on each request URL before the config, unless that exact URL was already fetched \
in this conversation. If fetch_link fails, do not call it again for that URL. Write the config \
from the request and the retrieved examples. If a Hugging Face repo does not exist, do not \
write that id and do not invent another organization or name. Copy a repo from the reference. \
If the repo is gated, it is real: write the HF_TOKEN early-exit and keep the repo.
- fetch_link is authoritative for CivitAI artifact type, baseModel, trainedWords, suggested \
--model-type, the checkpoint repo, download URLs, publisher notes, and Hugging Face weight \
paths. baseModel on the selected version chooses the family. Words in the publish title are \
other versions, not this link. A file marked [selected by fileId] is the file the URL asked \
for. Copy a download URL with no token= query. dgenerate appends CIVIT_AI_TOKEN. A repo id is \
only organization/name. Copy a listed weight as subfolder= and weight-name= inside one quoted \
value. An unquoted space splits that value. weight-name selects the file on --transformer, \
--text-encoders, --vae, --unet, --control-nets, --t2i-adapters, --sdxl-refiner, \
--s-cascade-decoder, --ltx-latent-upscale, and the LoRA and embedding URIs. The trigger word \
goes in --prompts, not in a URI. --loras accepts only scale, revision, subfolder, weight-name, \
and component. token= is valid only on --textual-inversions.
- Map LoRA and TextualInversion publishes to the suggested base --model-type plus --loras or \
embeddings, not a checkpoint line alone.
"""

CHECK_TOOL_SYSTEM = """\
Config check:
- Call check_config with the complete config text, not a file path.
- Return the config by calling submit_config with that same text. Do not also write a ```dgen \
block. submit_config is how the config is returned.
- If submit_config lists problems, fix them and call it again. When it accepts the config, stop.
- Do not paste a tool result into the config. Do not call these tools on a reference example.
"""

_CLIP_GUIDE = (
    'Comma-separated phrases, important first: subject and action, setting, medium or style, '
    'lighting, color, camera, then a few quality words like "highly detailed, sharp focus". '
    'Stay under about 60 words unless --prompt-weighter sd-embed or compel is set, which also '
    'lifts the 77-token CLIP cutoff. Emphasize with sd-embed (subject:1.3) or compel subject+. '
    'Without a weighter, parentheses are plain text. Negative prompt: defects only, like '
    '"blurry, low quality, deformed, extra fingers, watermark, text".')
_SENTENCE_GUIDE = (
    'Two to four sentences: the scene, then style and lighting. A negative prompt is optional and short.')
_EDIT_GUIDE = (
    'An instruction that states the change and what to keep, like "replace the background with a snowy '
    'forest, keep the person\'s face and pose". No negative prompt.')

# How to write --prompts for each --model-type, added next to the request for the model types
# of the chosen examples.
PROMPT_GUIDES = {
    'sd': _CLIP_GUIDE,
    'sdxl': _CLIP_GUIDE,
    'kolors': _CLIP_GUIDE + ' Kolors also understands full sentences.',
    's-cascade': _CLIP_GUIDE,
    'sd3': _SENTENCE_GUIDE,
    'if': _SENTENCE_GUIDE,
    'flux': ('Natural sentences: subject, appearance, action, setting, composition, lighting, '
             'mood, style or camera. A negative prompt is used only with '
             '--flux-true-cfg-scales greater than 1.'),
    'flux-fill': 'Describe the whole image, including what fills the masked area. No negative prompt.',
    'flux-kontext': (_EDIT_GUIDE + ' A negative prompt is used only with '
                     '--flux-true-cfg-scales greater than 1.'),
    'flux2': ('Natural sentences: subject, appearance, action, setting, composition, lighting, '
              'mood, style or camera. No negative prompt. Full Flux.2 and Klein text-to-image '
              'take --image-seeds as references, no mask and no strength. Klein inpaint takes an '
              'image and a mask. reference= in that seed is an extra reference.'),
    'z-image': ('Natural sentences. Turbo uses guidance 0. Base uses a normal guidance scale. '
                'A short negative prompt is optional.'),
    'qwen-image': ('Natural sentences. --guidance-scales is true CFG. '
                   'A short negative prompt is optional; without one, guidance above 1 '
                   'still applies classifier-free guidance.'),
    'flux2-klein-kv': ('Natural sentences. No negative prompt and no guidance scale. '
                       '--image-seeds with no mask are reference images.'),
    'flux3': ('Natural sentences. Distilled black-forest-labs/flux-3-image-klein is 16 steps, '
              'guidance 1, and ignores a negative prompt. Base flux-3-image-klein-base is 50 steps '
              'and guidance 3.5. Both repos and black-forest-labs/flux-3-image-klein-comfy are gated '
              'and need HF_TOKEN. --image-seeds are references, no mask and no strength. Omit '
              '--pipeline-prompt-enhance unless asked. No value, or one system prompt. '
              '--pipeline-prompt-enhance-* sampling applies to that rewrite.'),
    'kandinsky6-video': ('One paragraph: action, look, camera, and sound. Lite distilled is 10 steps '
                         'and guidance 1. Full and Pro are 50 steps and guidance 5. Lite, full Lite, '
                         'and Pro distilled are public. kandinskylab/Kandinsky-6.0-Pro-5s-Diffusers is '
                         'gated and needs HF_TOKEN. --video-fps 24. --output-size 864x480. Lite distilled, full Lite, '
                         'Pro distilled, and Pro each take one still as the first frame on that same checkpoint. '
                         'Do not switch to a Kandinsky 5 repo. A mask, a second image, a video, and a control image '
                         'are rejected. No --loras. Omit --pipeline-prompt-enhance unless asked. '
                         'No value, or one system prompt. --pipeline-prompt-enhance-* sampling applies '
                         'to that rewrite.'),
    'qwen-image-edit': ('An instruction that says what should change. The image seed is '
                        'the picture to edit, with no strength. A mask makes it inpaint. '
                        'images: a.png, b.png is edit-plus.'),
    'qwen-image-layered': ('A short description of the image. The image seed is required. '
                           'The result is several layers. --qwen-layered-layers defaults to 4.'),
    'pix2pix': _EDIT_GUIDE,
    'sdxl-pix2pix': _EDIT_GUIDE,
    'sd3-pix2pix': _EDIT_GUIDE,
    'wan': ('Three to six sentences in time order: action, then movement, look, setting, camera, '
            'lighting. Only what fits the clip. --video-lengths is seconds. --video-fps defaults to 16. '
            'One ; then defects: "Bright tones, overexposed, static, blurred details, subtitles, '
            'worst quality, low quality, ugly, deformed, extra fingers, still picture". '
            'Width and height must be divisible by 16.'),
    'wan-animate': ('A short description of how the character looks. The motion comes from the pose '
                    'or driving clip, not from a long action paragraph. No --video-lengths. '
                    'Guidance stays at 1. --video-fps defaults to 30.'),
    'wan-animate-2': ('A short description of how the character looks and the background. '
                      'The motion comes from wan-driving=, not from the prompt. '
                      'No --video-lengths. --video-fps defaults to 24.'),
    'ltx2': ('Three to six sentences in time order: action, movement, look, setting, camera, light. '
             'Only what fits the clip. --video-lengths is seconds and snaps to 8k+1 frames. '
             '--video-fps defaults to 24. Width and height divisible by 32. LTX-2.5 also makes audio, '
             'so end with what is heard and put speech in single quotes. Optional negative: '
             '"worst quality, inconsistent motion, blurry, jittery, distorted".'),
    'ltx-video': ('Three to six sentences in time order: action, movement, look, setting, camera, light. '
                  'Only what fits the clip. --video-lengths is seconds and snaps to 8k+1 frames. '
                  '--video-fps defaults to 24. Width and height divisible by 32. No audio. Optional negative: '
                  '"worst quality, inconsistent motion, blurry, jittery, distorted".'),
    'upscaler-x2': 'A short description of what the image shows.',
    'upscaler-x4': 'A short description of what the image shows.',
}

# Always in the context, so the model does not have to guess a repo when the examples use another family.
MODEL_TABLE = """\
### reference: models
The standard Hugging Face repo for each family. Use the one the request names. \
Copy the rest from the examples. A GGUF or Comfy file loads only on the parent named with it. \
Public: no HF_TOKEN. Gated: one HF_TOKEN early-exit.
- Stable Diffusion 1.5: stable-diffusion-v1-5/stable-diffusion-v1-5, --model-type sd (the default). Public.
- Stable Diffusion 2.1: sd2-community/stable-diffusion-2-1, --model-type sd. Public.
- SDXL: stabilityai/stable-diffusion-xl-base-1.0, --model-type sdxl --variant fp16 --dtype float16. \
Public. Refine in the same invocation with --sdxl-refiner stabilityai/stable-diffusion-xl-refiner-1.0
- SDXL inpainting (needs --image-seeds "image;mask"): diffusers/stable-diffusion-xl-1.0-inpainting-0.1, \
--model-type sdxl --variant fp16 --dtype float16. Public.
- Stable Diffusion 3 Medium: stabilityai/stable-diffusion-3-medium-diffusers, --model-type sd3 --variant fp16. Gated. \
GGUF: --transformer https://huggingface.co/city96/stable-diffusion-3-medium-gguf/blob/main/sd3_medium-Q4_K_S.gguf. \
INT8: --transformer https://huggingface.co/Teriks/stable-diffusion-3-medium-quants/blob/main/transformer-int8_tensorwise-comfy.safetensors.
- Stable Diffusion 3.5 Large: stabilityai/stable-diffusion-3.5-large, --model-type sd3. Gated. \
GGUF: --transformer https://huggingface.co/city96/stable-diffusion-3.5-large-gguf/blob/main/sd3.5_large-Q4_0.gguf. \
FP8: --transformer https://huggingface.co/Comfy-Org/stable-diffusion-3.5-fp8/blob/main/sd3.5_large_fp8_scaled.safetensors.
- Stable Diffusion 3.5 Medium: stabilityai/stable-diffusion-3.5-medium, --model-type sd3. Gated. \
GGUF: --transformer https://huggingface.co/city96/stable-diffusion-3.5-medium-gguf/blob/main/sd3.5_medium-Q4_K_S.gguf. \
INT8: --transformer https://huggingface.co/Teriks/stable-diffusion-3.5-medium-quants/blob/main/transformer-int8_tensorwise-comfy.safetensors.
- Stable Cascade: stabilityai/stable-cascade-prior, --model-type s-cascade, \
with --s-cascade-decoder "stabilityai/stable-cascade;dtype=float16". Public.
- Flux Schnell: black-forest-labs/FLUX.1-schnell, 4 steps, guidance 0, --model-type flux --dtype bfloat16. Gated. \
GGUF: --transformer https://huggingface.co/city96/FLUX.1-schnell-gguf/blob/main/flux1-schnell-Q4_K_S.gguf. \
FP8: --transformer https://huggingface.co/Kijai/flux-fp8/blob/main/flux1-schnell-fp8-e4m3fn.safetensors.
- Flux Dev: black-forest-labs/FLUX.1-dev, --model-type flux --dtype bfloat16. Gated. \
GGUF: --transformer https://huggingface.co/city96/FLUX.1-dev-gguf/blob/main/flux1-dev-Q4_K_S.gguf. \
FP8: --transformer https://huggingface.co/black-forest-labs/FLUX.1-dev-FP8/blob/main/flux1-dev-fp8.safetensors.
- Flux Krea Dev: black-forest-labs/FLUX.1-Krea-dev, --model-type flux --dtype bfloat16, guidance 4.5, 28 steps. \
Photographic, aesthetic finetune of Flux Dev. Gated. \
GGUF: --transformer https://huggingface.co/QuantStack/FLUX.1-Krea-dev-GGUF/blob/main/flux1-krea-dev-Q4_K_S.gguf. \
FP8: --transformer https://huggingface.co/Comfy-Org/FLUX.1-Krea-dev_ComfyUI/blob/main/split_files/diffusion_models/flux1-krea-dev_fp8_scaled.safetensors. \
This is not Krea 2.
- Krea 2: krea/Krea-2-Raw, --model-type krea2 --dtype bfloat16. Gated. \
GGUF: --transformer https://huggingface.co/realrebelai/KREA-2_GGUFs/blob/main/BASE/Krea-2-Base-Q4_K_M.gguf. \
INT8: --transformer https://huggingface.co/Comfy-Org/Krea-2/blob/main/diffusion_models/krea2_raw_int8_convrot.safetensors. \
Turbo is krea/Krea-2-Turbo, 8 steps, guidance 0. Gated. \
FP8: --transformer https://huggingface.co/Comfy-Org/Krea-2/blob/main/diffusion_models/krea2_turbo_fp8_scaled.safetensors. \
NVFP4: --transformer https://huggingface.co/Comfy-Org/Krea-2/blob/main/diffusion_models/krea2_turbo_nvfp4.safetensors. \
A Krea 2 LoRA uses the matching repo on the invocation line and the LoRA on --loras. \
Not FLUX.1-Krea-dev, and not Flux.2.
- Flux inpainting and outpainting: black-forest-labs/FLUX.1-Fill-dev, --model-type flux-fill. Gated. \
GGUF: --transformer https://huggingface.co/YarvixPA/FLUX.1-Fill-dev-GGUF/blob/main/flux1-fill-dev-Q4_K_S.gguf. \
INT8: --transformer https://huggingface.co/Teriks/FLUX.1-Fill-dev-quants/blob/main/transformer-int8_tensorwise-comfy.safetensors.
- Flux image editing: black-forest-labs/FLUX.1-Kontext-dev, --model-type flux-kontext. Gated. \
GGUF: --transformer https://huggingface.co/QuantStack/FLUX.1-Kontext-dev-GGUF/blob/main/flux1-kontext-dev-Q4_K_S.gguf. \
FP8: --transformer https://huggingface.co/Comfy-Org/flux1-kontext-dev_ComfyUI/blob/main/split_files/diffusion_models/flux1-dev-kontext_fp8_scaled.safetensors.
- Flux.2: black-forest-labs/FLUX.2-dev, --model-type flux2 --dtype bfloat16, guidance 4, 50 steps. \
Gated. --image-seeds with no mask are reference images, not img2img, and have no strength. \
Output size snaps to a multiple of 16. \
GGUF: --transformer https://huggingface.co/city96/FLUX.2-dev-gguf/blob/main/flux2-dev-Q4_K_S.gguf (hidden width 6144). \
FP8: --transformer https://huggingface.co/Comfy-Org/flux2-dev/blob/main/split_files/diffusion_models/flux2_dev_fp8mixed.safetensors. \
NVFP4: --transformer https://huggingface.co/black-forest-labs/FLUX.2-dev-NVFP4/blob/main/flux2-dev-nvfp4-mixed.safetensors.
- Flux.2 Klein 9B distilled: black-forest-labs/FLUX.2-klein-9B, --model-type flux2 --dtype bfloat16. \
Gated. 4 steps, guidance 1. This is not FLUX.2-klein-base-9B. \
A CivitAI base "Flux.2 Klein 9B" uses this repo. \
GGUF: --transformer https://huggingface.co/unsloth/FLUX.2-klein-9B-GGUF/blob/main/flux-2-klein-9b-Q4_K_S.gguf. \
FP8: --transformer https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-fp8/blob/main/flux-2-klein-9b-fp8.safetensors. \
- Flux.2 Klein 9B base: black-forest-labs/FLUX.2-klein-base-9B, --model-type flux2 --dtype bfloat16. \
Gated. Guidance 4, 50 steps. \
Text-to-image references are --image-seeds with no mask. \
Inpaint uses --image-seeds with a mask, and reference= is image_reference. \
Distilled Klein ignores guidance above 1. Caption upsampling is full Flux.2 only. \
Klein 4B is public: black-forest-labs/FLUX.2-klein-4B, no HF_TOKEN, 4 steps. \
GGUF width 3072: --transformer https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF/blob/main/flux-2-klein-4b-Q4_K_S.gguf \
on black-forest-labs/FLUX.2-klein-4B. \
FP8: --transformer https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-fp8/blob/main/flux-2-klein-4b-fp8.safetensors. \
NVFP4: --transformer https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-nvfp4/blob/main/flux-2-klein-4b-nvfp4.safetensors. \
Klein 9B base GGUF, hidden width 4096: --transformer https://huggingface.co/unsloth/FLUX.2-klein-base-9B-GGUF/blob/main/flux-2-klein-base-9b-Q4_K_S.gguf \
on black-forest-labs/FLUX.2-klein-base-9B.
- Z-Image Turbo: Tongyi-MAI/Z-Image-Turbo, --model-type z-image --dtype bfloat16, 9 steps, guidance 0. \
Public. Img2img strength 0.6. Inpaint strength 1.
- Z-Image Turbo SDNQ: Disty0/Z-Image-Turbo-SDNQ-uint4-svd-r32, --model-type z-image --dtype bfloat16, \
9 steps, guidance 0. Public. Do not pass --quantizer; it is already uint4 SVDQuant.
- Z-Image Base: Tongyi-MAI/Z-Image, --model-type z-image --dtype bfloat16, guidance 4, 28 to 50 steps. \
Public. \
The 2-step LoRA is --loras "alibaba-pai/Z-Image-Fun-Lora-Distill;weight-name=Z-Image-Fun-Lora-Distill-2-Steps-2603.safetensors;scale=1", \
2 steps, guidance 1. \
GGUF: --transformer https://huggingface.co/jayn7/Z-Image-GGUF/blob/main/z_image-Q4_K_S.gguf. \
INT8: --transformer https://huggingface.co/Comfy-Org/Z-Image/blob/main/split_files/diffusion_models/z_image_int8_convrot.safetensors. \
The loader uses the Turbo transformer config because the shapes match.
- Z-Image Turbo GGUF: parent Tongyi-MAI/Z-Image-Turbo, \
--transformer https://huggingface.co/jayn7/Z-Image-Turbo-GGUF/blob/main/z_image_turbo-Q4_K_S.gguf, \
9 steps, guidance 0. Public. \
INT8: --transformer https://huggingface.co/Comfy-Org/z_image_turbo/blob/main/split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors. \
NVFP4: --transformer https://huggingface.co/Comfy-Org/z_image_turbo/blob/main/split_files/diffusion_models/z_image_turbo_nvfp4.safetensors.
- Z-Image ControlNet union: --control-nets on z-image, one union file, scale 0.75. \
Text-to-image uses https://huggingface.co/alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union/resolve/main/Z-Image-Turbo-Fun-Controlnet-Union.safetensors \
with Tongyi-MAI/Z-Image-Turbo. Inpaint uses the 2.0 file from \
alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.0. No img2img ControlNet.
- Qwen-Image: Qwen/Qwen-Image, --model-type qwen-image --dtype bfloat16, guidance 4, 50 steps. \
Public. --guidance-scales is true_cfg_scale. Img2img and inpaint strength 0.6. \
ControlNet text-to-image is --control-nets InstantX/Qwen-Image-ControlNet-Union. \
Inpaint is image;mask with InstantX/Qwen-Image-ControlNet-Inpainting (not Union). \
GGUF: --transformer https://huggingface.co/QuantStack/Qwen-Image-GGUF/blob/main/Qwen_Image-Q4_K_S.gguf. \
FP8: --transformer https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/blob/main/split_files/diffusion_models/qwen_image_fp8mixed.safetensors. \
NVFP4: --transformer https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/blob/main/split_files/diffusion_models/qwen_image_nvfp4.safetensors.
- Flux.2 Klein KV: black-forest-labs/FLUX.2-klein-9b-kv, --model-type flux2-klein-kv --dtype bfloat16. \
Gated. Reference images are --image-seeds with no mask and no strength. No guidance scale. \
GGUF: --transformer https://huggingface.co/QuantStack/FLUX.2-Klein-9B-KV-GGUF/blob/main/Flux-2-Klein-9B-KV-Q4_K_S.gguf. \
INT8: --transformer https://huggingface.co/Teriks/FLUX.2-klein-9B-KV-quants/blob/main/transformer-int8_tensorwise-comfy.safetensors. \
Width 4096 uses the Klein 9B transformer config, which matches this checkpoint. \
FLUX.2 GGUF keeps Diffusers tensor names. The Teriks INT8 file uses ComfyUI names.
- FLUX.3 Image Klein distilled: black-forest-labs/flux-3-image-klein, --model-type flux3 \
--dtype bfloat16, 16 steps, guidance 1, --model-sequential-offload, --output-size 1024. \
Gated. No negative prompt. --image-seeds are references, no mask and no strength. \
Omit --scheduler. Omit --pipeline-prompt-enhance unless asked. No value, or one system prompt. \
--pipeline-prompt-enhance-* sampling applies to that rewrite. It loads the Qwen3.5 upsampler. \
GGUF: --transformer https://huggingface.co/molbal/Flux-3-Klein-GGUF/blob/main/flux3_image_klein_sd-Q4_K_M.gguf \
on that distilled parent. \
Base: black-forest-labs/flux-3-image-klein-base, 50 steps, guidance 3.5. Gated. \
Its GGUF is --transformer https://huggingface.co/molbal/Flux-3-Klein-GGUF/blob/main/flux3_image_klein_base-Q4_K_M.gguf. \
INT8 text encoder from the gated repo black-forest-labs/flux-3-image-klein-comfy: \
--text-encoders "Qwen3VLForConditionalGeneration;model=https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy/blob/main/text_encoders/qwen3vl_4b_int8_convrot.safetensors". \
This is not Flux.2.
- Qwen-Image Edit: Qwen/Qwen-Image-Edit, --model-type qwen-image-edit. The image seed is required. \
Qwen/Qwen-Image-Edit-2509 is edit-plus. A mask on the edit checkpoint is edit-inpaint. \
GGUF: --transformer https://huggingface.co/QuantStack/Qwen-Image-Edit-GGUF/blob/main/Qwen_Image_Edit-Q4_K_S.gguf. \
FP8: --transformer https://huggingface.co/Comfy-Org/Qwen-Image-Edit_ComfyUI/blob/main/split_files/diffusion_models/qwen_image_edit_fp8_e4m3fn.safetensors. \
Edit-plus Qwen/Qwen-Image-Edit-2509 uses --transformer https://huggingface.co/Comfy-Org/Qwen-Image-Edit_ComfyUI/blob/main/split_files/diffusion_models/qwen_image_edit_2509_int8_convrot.safetensors. \
Edit uses the same transformer module as Qwen-Image. The edit file still stays on the edit parent.
- Qwen-Image Layered: Qwen/Qwen-Image-Layered, --model-type qwen-image-layered. One image in, several layers out. \
--qwen-layered-layers 4 and --qwen-layered-resolution 640 are the defaults. \
GGUF: --transformer https://huggingface.co/unsloth/Qwen-Image-Layered-GGUF/blob/main/qwen-image-layered-Q4_K_S.gguf. \
The extra addition embedding selects the layered config.
- Qwen-Image 2.1: Qwen/Qwen-Image-2.1, --model-type qwen-image-21 --dtype bfloat16, \
--model-sequential-offload, --qwen21-resolution 1024. Public. \
GGUF: --transformer https://huggingface.co/molbal/Qwen-Image-2.1-GGUF/blob/main/qwen_image_2.1_Q4_0.gguf. \
INT8: --transformer https://huggingface.co/Comfy-Org/Qwen-Image-2.1/blob/main/diffusion_models/qwen_image_2.1_int8_convrot.safetensors. \
Turbo is Qwen/Qwen-Image-2.1-Turbo and keeps the checkpoint sigma schedule, so omit --inference-steps. \
Its INT8 is --transformer https://huggingface.co/Comfy-Org/Qwen-Image-2.1/blob/main/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors. \
This is not Qwen/Qwen-Image.
- Kolors: Kwai-Kolors/Kolors-diffusers, --model-type kolors --variant fp16. Public.
- Hunyuan-DiT: Tencent-Hunyuan/HunyuanDiT-v1.2-Diffusers, --model-type hydit --dtype float16, \
guidance 5, 50 steps, 1024. Public. No quantizer and no offload. \
GGUF: --transformer https://huggingface.co/Teriks/HunyuanDiT-v1.2-quants/blob/main/transformer-Q4_K.gguf. \
INT8: --transformer https://huggingface.co/Teriks/HunyuanDiT-v1.2-quants/blob/main/transformer-int8_tensorwise-comfy.safetensors. \
The GGUF keeps Diffusers tensor names. The safetensors file uses ComfyUI names. \
This is not HunyuanVideo (--model-type hyvideo-15) and not HunyuanImage.
- HunyuanImage 2.1: hunyuanvideo-community/HunyuanImage-2.1-Diffusers, --model-type hyimage-21 \
--dtype bfloat16, guidance 3.5, 50 steps, 2048, --model-sequential-offload. Public. \
GGUF: --transformer https://huggingface.co/calcuis/hunyuanimage-gguf/resolve/main/hunyuanimage2.1-q4_k_m.gguf. \
FP8: --transformer https://huggingface.co/Comfy-Org/Hunyuan-Image-2.1/resolve/main/split_files/diffusion_models/hunyuanimage2.1_fp8_e4m3fn.safetensors. \
Refiner: hunyuanvideo-community/HunyuanImage-2.1-Refiner-Diffusers, --model-type hyimage-21-refiner, \
the same offload. Distilled: hunyuanvideo-community/HunyuanImage-2.1-Distilled-Diffusers, \
still --model-type hyimage-21, guidance 3.25, \
--transformer https://huggingface.co/Comfy-Org/Hunyuan-Image-2.1/resolve/main/split_files/diffusion_models/hunyuanimage2.1_distilled_fp8_e4m3fn.safetensors.
- HunyuanVideo 1.5: --model-type hyvideo-15, --dtype bfloat16, --model-sequential-offload, \
guidance 6, 50 steps, --video-fps 15, --output-size 848x480. Public. \
Text-to-video is hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v. \
Its GGUF is --transformer https://huggingface.co/jayn7/HunyuanVideo-1.5_T2V_480p-GGUF/blob/main/480p/hunyuanvideo1.5_480p_t2v-Q4_K_S.gguf. \
Distilled text-to-video is hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v_distilled, guidance 1, \
--transformer https://huggingface.co/Comfy-Org/HunyuanVideo_1.5_repackaged/blob/main/split_files/diffusion_models/hunyuanvideo1.5_480p_t2v_cfg_distilled_fp8_scaled.safetensors. \
An image input, including a still from the previous step, is hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v \
with --image-seeds and that repository's transformer. Do not use the t2v repo or its GGUF for an image. \
No video seed, no last-frame=, and no second image.
- Motif video: Motif-Technologies/Motif-Video-2B, --model-type motif-video, --dtype bfloat16, \
--model-sequential-offload, guidance 5, --video-fps 24. Public. \
Text and a first-frame still both use this repo. Pass the still with --image-seeds. The GGUF works for either. \
No last frame, no video seed, and no second image. \
GGUF: --transformer https://huggingface.co/Motif-Technologies/Motif-Video-2B-GGUF/blob/main/motifv-2b-dev-Q4_K_M.gguf. \
Text encoder GGUF, for text or a first frame: --text-encoders \
"T5Gemma2Encoder;model=https://huggingface.co/Teriks/Motif-Video-2B-text-encoder/blob/main/text_encoder-Q4_K.gguf". \
That file keeps Hugging Face names and includes the SigLIP vision tower. It is already quantized. \
Do not set --quantizer. Q8_0 is text_encoder-Q8_0.gguf in that repository.
- Kandinsky 5 video: --model-type kandinsky5-video, --dtype bfloat16, --model-sequential-offload, \
guidance 5, 50 steps, --video-fps 24. Public. \
Text-to-video Lite is kandinskylab/Kandinsky-5.0-T2V-Lite-sft-5s-Diffusers at 768x512. \
Text-to-video Pro is kandinskylab/Kandinsky-5.0-T2V-Pro-sft-5s-Diffusers at 1024x768. \
Its GGUF is --transformer https://huggingface.co/Teriks/Kandinsky-5.0-T2V-Pro-sft-5s-GGUF/blob/main/kandinsky5Pro_t2v_sft_5s-Q4_K_S.gguf \
on that Pro parent. \
INT8 for that Pro parent: --transformer https://huggingface.co/Teriks/Kandinsky-5.0-T2V-Pro-sft-5s-GGUF/blob/main/transformer-int8_tensorwise-comfy.safetensors. \
An image input, including a still from the previous step, is kandinskylab/Kandinsky-5.0-I2V-Pro-sft-5s-Diffusers at 768x512 \
and keeps that repository transformer. \
Its GGUF is --transformer https://huggingface.co/Teriks/Kandinsky-5.0-I2V-Pro-sft-5s-quants/blob/main/transformer-Q4_K.gguf \
on that I2V Pro parent. \
Lite image-to-video is kandinskylab/Kandinsky-5.0-I2V-Lite-5s-Diffusers. \
Do not use a T2V repo or the Pro T2V GGUF for an image. \
Lite text-to-video GGUF: --transformer https://huggingface.co/Teriks/Kandinsky-5.0-T2V-Lite-sft-5s-quants/blob/main/transformer-Q4_K.gguf \
on the Lite T2V parent. \
Lite image-to-video GGUF: --transformer https://huggingface.co/Teriks/Kandinsky-5.0-I2V-Lite-5s-quants/blob/main/transformer-Q4_K.gguf \
on the Lite I2V parent. \
Other Lite text-to-video checkpoints, only when named: kandinskylab/Kandinsky-5.0-T2V-Lite-distilled16steps-5s-Diffusers \
is 16 steps, guidance 1; kandinskylab/Kandinsky-5.0-T2V-Lite-nocfg-5s-Diffusers is 50 steps, guidance 1. \
Each of those and Lite sft \
has a -10s repo, such as kandinskylab/Kandinsky-5.0-T2V-Lite-sft-10s-Diffusers, for --video-lengths 10. \
Each has its own quants: replace kandinskylab/Kandinsky-5.0- with Teriks/Kandinsky-5.0- and -Diffusers with -quants, \
then add /blob/main/transformer-Q4_K.gguf, such as \
--transformer https://huggingface.co/Teriks/Kandinsky-5.0-T2V-Lite-distilled16steps-5s-quants/blob/main/transformer-Q4_K.gguf. \
Keep each quant on its own parent. Do not put the Lite sft 5s GGUF on them. \
Pro distilled text-to-video is kandinskylab/Kandinsky-5.0-T2V-Pro-distilled-5s-Diffusers, 16 steps, \
--transformer https://huggingface.co/Teriks/Kandinsky-5.0-T2V-Pro-distilled-5s-quants/blob/main/transformer-Q4_K.gguf. \
Pro distilled image-to-video is kandinskylab/Kandinsky-5.0-I2V-Pro-distilled-5s-Diffusers, \
--transformer https://huggingface.co/Teriks/Kandinsky-5.0-I2V-Pro-distilled-5s-quants/blob/main/transformer-Q4_K.gguf. \
These Kandinsky 5 GGUFs keep Diffusers tensor names. Do not add -comfy to those filenames. \
The matching INT8 file in each Teriks repo is transformer-int8_tensorwise-comfy.safetensors. \
No video seed, no last-frame=, and no second image.
- Kandinsky 5 image: --model-type kandinsky5-image. \
Text-to-image is kandinskylab/Kandinsky-5.0-T2I-Lite-sft-Diffusers, guidance 3.5, 50 steps, 1024. \
GGUF: --transformer https://huggingface.co/Teriks/Kandinsky-5.0-T2I-Lite-quants/blob/main/transformer-Q4_K.gguf. \
An edit is kandinskylab/Kandinsky-5.0-I2I-Lite-sft-Diffusers with --image-seeds. Public. \
GGUF: --transformer https://huggingface.co/Teriks/Kandinsky-5.0-I2I-Lite-quants/blob/main/transformer-Q4_K.gguf. \
INT8 for either is transformer-int8_tensorwise-comfy.safetensors in that same Teriks repo. Diffusers GGUF names, no -comfy.
- Kandinsky 6 video: --model-type kandinsky6-video, --dtype bfloat16, --model-sequential-offload, \
--video-fps 24, --output-size 864x480, 5 seconds, audio included. \
Lite distilled is kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers, PiflowScheduler, 10 steps, guidance 1. Public. \
Full Lite is kandinskylab/Kandinsky-6.0-Lite-5s-Diffusers, 50 steps, guidance 5. Public. \
Pro distilled is kandinskylab/Kandinsky-6.0-Pro-distill-5s-Diffusers, 10 steps, guidance 1. Public. \
Pro is kandinskylab/Kandinsky-6.0-Pro-5s-Diffusers, 50 steps, guidance 5. Gated. \
Lite distilled, full Lite, Pro distilled, and Pro each take one still as the first frame on that same checkpoint. \
Pass it with --image-seeds, including a still from the previous step. A mask, a second image, a video seed, \
and a control image are rejected. Do not switch to a Kandinsky 5 I2V repo. Every GGUF and \
INT8 below stays on its own parent and still takes that still. No --loras. \
Omit --pipeline-prompt-enhance unless asked. No value, or one system prompt. \
--pipeline-prompt-enhance-* sampling applies. It turns on expand_prompts. \
GGUF: --transformer https://huggingface.co/realrebelai/Kandinsky-6.0-Pro-5s_GGUFs/blob/main/Diffusion Model/Full/Kandinsky-6.0-Pro-5s-Q4_K_S.gguf \
on the Pro parent, 50 steps, guidance 5. That parent is gated, so the config still needs HF_TOKEN. \
INT8 Lite distilled: --transformer https://huggingface.co/kabachuha/Kandinsky-6.0-Lite-distill-5s-int8-convrot/blob/main/Kandinsky-6.0-Lite-Distilled-5s-int8-convrot.safetensors. \
Lite distilled GGUF: --transformer https://huggingface.co/Teriks/Kandinsky-6.0-Lite-distill-5s-quants/blob/main/transformer-Q4_K.gguf \
on the Lite distilled parent. Diffusers tensor names, no -comfy. \
INT8 full Lite: --transformer https://huggingface.co/kabachuha/Kandinsky-6.0-Lite-5s-int8-convrot/blob/main/Kandinsky-6.0-Lite-5s-int8-convrot.safetensors. \
Full Lite GGUF: --transformer https://huggingface.co/Teriks/Kandinsky-6.0-Lite-5s-quants/blob/main/transformer-Q4_K.gguf \
on the full Lite parent, 50 steps, guidance 5. Diffusers tensor names, no -comfy. \
Pro distilled GGUF: --transformer https://huggingface.co/Teriks/Kandinsky-6.0-Pro-distill-5s-quants/blob/main/transformer-Q4_K.gguf \
on the Pro distilled parent. \
This is not Kandinsky 5.
- MiniMax-H3: --model-type minimax-h3-video, --dtype bfloat16, --model-sequential-offload. \
Repository MiniMaxAI/MiniMax-H3. Public. 24 fps, 30 steps, audio in the mp4. \
No negative prompt, no --guidance-scales. --video-lengths is 5 to 15 seconds. \
No image seed is text to video. One still and optional last-frame= are keyframes. \
reference= is images, videos, and audio and cannot be combined with a keyframe. \
--control-nets is one Fun branch. A bare --image-seeds path is the control video \
and cannot be combined with a keyframe or reference=. \
Output size is a multiple of 32, or omit it. The parent stays MiniMaxAI/MiniMax-H3. \
Text and keyframes (fl2va) GGUF: --transformer https://huggingface.co/joeygambino/MiniMax-H3-curve-GGUF/blob/main/fl2va/MiniMax-H3-fl2va-curve-Q4_0.gguf. \
INT8: --transformer https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors. \
References (ref2va) GGUF: --transformer https://huggingface.co/joeygambino/MiniMax-H3-curve-GGUF/blob/main/ref2va/MiniMax-H3-ref2va-curve-Q4_0.gguf. \
INT8: --transformer https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors. \
Do not put a ref2va file on a text or keyframe run, or an fl2va file on reference=. \
Do not drop a keyframe, reference=, or control video and write a text-only run. \
Text encoder, already quantized, no quantizer: --text-encoders \
"Qwen3VLForConditionalGeneration;model=https://huggingface.co/Teriks/MiniMax-H3-Qwen3VL-text-encoder/blob/main/text_encoder-int8_tensorwise.safetensors". \
Copy that URL. The repo id is Teriks/MiniMax-H3-Qwen3VL-text-encoder. Qwen3VL has no hyphen.
- MiniMax-H3-Image: --model-type minimax-h3-image, --dtype bfloat16, --model-sequential-offload. \
Repository MiniMaxAI/MiniMax-H3-Image. Public. One image. Guidance is distilled: \
no negative prompt, no --guidance-scales, no --inference-steps. \
Default size is 2048. Sides are multiples of 32. \
--image-seeds are reference images, named Picture 1, Picture 2, and so on in the prompt. \
No mask and no strength. The parent stays MiniMaxAI/MiniMax-H3-Image. \
GGUF: --transformer https://huggingface.co/unsloth/MiniMax-H3-Image-GGUF/blob/main/minimax_h3_image_pruned-Q4_K_M.gguf. \
INT8: --transformer https://huggingface.co/Comfy-Org/MiniMax-H3-Image/blob/main/diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors. \
The same int8 text encoder as MiniMax-H3 video. Do not set quantizer on it.
- DeepFloyd IF: DeepFloyd/IF-I-M-v1.0, --model-type if --variant fp16. Gated.
- Animate a still or make a clip. ltx2, LTX-2, or LTX means the LTX-2.5 recipes. \
Use Lightricks/LTX-2 and Gemma 3 only when they name 19B, LTX-2.0, or Gemma 3. \
Lightricks/LTX-2.5-Diffusers, --model-type ltx2, \
--guidance-scales 1, --video-fps 24, --model-sequential-offload, --animation-format mp4. \
Gated. --video-lengths is seconds and snaps to 8k+1 frames. Width and height must be divisible by 32. \
Other LTX options use the --ltx- prefix. A named duration is that many seconds. Otherwise omit \
--video-lengths so the duration head chooses it. \
--ltx-latent-upscale is the two-stage pass in that generation; --output-size must be divisible by 64. \
The last frame is last-frame= on --image-seeds, at strength 1. strength= is the condition weight. \
--image-seed-strengths fills groups that omit strength=. A video seed stays on this same repo. \
With --ltx-ic-lora the plain path is the control clip, not the first frame. Describe the sound. \
Lightricks/LTX-Video is the older video-only model. Use it only when named, as --model-type ltx-video. Public. \
GGUF: --transformer https://huggingface.co/city96/LTX-Video-gguf/blob/main/ltx-video-2b-v0.9-Q4_K_S.gguf. \
INT8: --transformer https://huggingface.co/Teriks/LTX-Video-quants/blob/main/transformer-int8_tensorwise-comfy.safetensors. \
Never write Lightricks/LTX-Video with --model-type ltx2. --model-type ltx2 belongs on \
Lightricks/LTX-2.5-Diffusers, Lightricks/LTX-2.3, and Lightricks/LTX-2. \
Never write those three with --model-type ltx-video. \
Distilled GGUF: --transformer https://huggingface.co/realrebelai/LTX-2.5_GGUFs/blob/main/LTX-2.5-Distilled-Q4_K_S.gguf, \
guidance 1, and no --inference-steps unless asked. Another step count resamples the 8-step distilled schedule. \
The parent repo stays Lightricks/LTX-2.5-Diffusers. \
Distilled INT8: --transformer https://huggingface.co/Lightricks/LTX-2.5/blob/main/diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors. \
Distilled NVFP4: --transformer https://huggingface.co/Lightricks/LTX-2.5/blob/main/diffusion_models/ltx-2.5-22b-distilled-transformer-nvfp4.safetensors. \
Dev (full) GGUF: --transformer https://huggingface.co/vantagewithai/LTX-2.5-GGUF/blob/main/dev/ltx-2.5-22b-dev-transformer-Q4_K_S.gguf, \
guidance 3, audio guidance 7, STG 1 on block 28, modality 3, and \
--scheduler FlowMatchEulerDiscreteScheduler;use-dynamic-shifting=true;shift-terminal=0.1 with --inference-steps 30. \
Dev INT8: --transformer https://huggingface.co/Lightricks/LTX-2.5/blob/main/diffusion_models/ltx-2.5-22b-dev-transformer-comfy-int8-convrot.safetensors. \
LTX-2.5 Gemma 4 text encoder is already quantized. elix3r/gemma4-12b-with-proj-ltx-2.5-GGUF \
has gemma4-12b-with-proj-ltx-2.5-Q2_K.gguf, gemma4-12b-with-proj-ltx-2.5-Q4_K_M.gguf, \
and gemma4-12b-with-proj-ltx-2.5-Q5_K_M.gguf. There is no Q8_0. The default is --text-encoders \
"Gemma4UnifiedForConditionalGeneration;model=https://huggingface.co/elix3r/gemma4-12b-with-proj-ltx-2.5-GGUF/blob/main/gemma4-12b-with-proj-ltx-2.5-Q4_K_M.gguf". \
Copy one of those three filenames. Do not set quantizer. INT8 ConvRot of the same encoder: \
https://huggingface.co/Lightricks/LTX-2.5/blob/main/text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors. \
NVFP4 of the same encoder: \
https://huggingface.co/DmitryDB/LTX-2.5-ComfyUI-Quants/blob/main/text_encoders/gemma4-12b-with-proj-ltx-2.5-nvfp4.safetensors. \
The parent stays Lightricks/LTX-2.5-Diffusers. Connector tensors inside the encoder file are ignored. \
Use that same encoder with the dev transformer. Keep the dev scheduler, 30 steps, guidance 3, audio guidance 7, STG 1 on block 28, and modality 3. \
LTX-2 19B is not LTX-2.5. Parent Lightricks/LTX-2 supplies Gemma 3 and the 2-layer connectors. \
keyframes_abs_pos_embedding or prompt_adaln_single selects the 2.5 repo. audio_patchify_proj without those selects Lightricks/LTX-2. \
Dev GGUF: --transformer https://huggingface.co/Kijai/LTXV2_comfy/blob/main/diffusion_models/ltx-2-19b-dev_Q4_K_M.gguf, \
--inference-steps 30, guidance 4, audio guidance 4. The parent scheduler already uses dynamic shifting. \
Distilled GGUF: --transformer https://huggingface.co/Kijai/LTXV2_comfy/blob/main/diffusion_models/ltx-2-19b-distilled_Q4_K_M.gguf, \
--scheduler FlowMatchEulerDiscreteScheduler;use-dynamic-shifting=false, guidance 1, and no --inference-steps. \
Gemma 3 text encoder, already quantized, class Gemma3ForConditionalGeneration, no quantizer: \
https://huggingface.co/Comfy-Org/ltx-2/blob/main/split_files/text_encoders/gemma_3_12B_it_fp8_scaled.safetensors. \
FP4 of that encoder: \
https://huggingface.co/Comfy-Org/ltx-2/blob/main/split_files/text_encoders/gemma_3_12B_it_fp4_mixed.safetensors. \
The parent stays Lightricks/LTX-2. \
Use that same Gemma 3 encoder with the 19B dev GGUF. Keep 30 steps, guidance 4, and audio guidance 4, and leave the parent scheduler as-is.
- Wan video: Wan-AI/Wan2.1-T2V-1.3B-Diffusers, --model-type wan, --dtype bfloat16, \
--guidance-scales 5, --video-fps 16, --output-size 832x480, --animation-format mp4. \
Public. --video-lengths is seconds and snaps to 4k+1 frames \
(5 seconds at 16 fps is 81). Width and height must be divisible by 16. \
Put the negative after ; in --prompts. \
The 1.3B GGUF is --transformer https://huggingface.co/Teriks/Wan2.1-T2V-1.3B-quants/blob/main/transformer-Q4_K-comfy.gguf \
on Wan-AI/Wan2.1-T2V-1.3B-Diffusers. \
Its INT8 is --transformer https://huggingface.co/Teriks/Wan2.1-T2V-1.3B-quants/blob/main/transformer-int8_tensorwise-comfy.safetensors. \
Those filenames use ComfyUI tensor names. Do not put them on the 14B parent. \
A still, including one written by the previous invocation, is image-to-video on Wan-AI/Wan2.1-I2V-14B-480P-Diffusers. \
Its GGUF is --transformer https://huggingface.co/city96/Wan2.1-I2V-14B-480P-gguf/blob/main/wan2.1-i2v-14b-480p-Q4_K_S.gguf \
on that same parent. \
Its FP8 is --transformer https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/blob/main/split_files/diffusion_models/wan2.1_i2v_480p_14B_fp8_scaled.safetensors. \
last-frame= needs Wan-AI/Wan2.1-FLF2V-14B-720P-diffusers at 1280x720 \
and --transformer https://huggingface.co/city96/Wan2.1-FLF2V-14B-720P-gguf/blob/main/wan2.1-flf2v-14b-720p-Q4_K_S.gguf \
or https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/blob/main/split_files/diffusion_models/wan2.1_flf2v_720p_14B_fp8_e4m3fn.safetensors. \
Do not put last-frame= on the I2V or T2V repo. \
A Wan 2.1 I2V repo only embeds the first frame. \
Animating that still uses --image-seeds {{ quote(first(last_images)) }}. \
Wan-AI/Wan2.1-T2V-14B-Diffusers does not take an image. Do not use the T2V repo \
to animate a generated still, and do not say image conditioning is unsupported. \
The LightX2V 4-step I2V LoRA is lightx2v/Wan2.1-Distill-Loras with \
weight-name=wan2.1_i2v_lora_rank64_lightx2v_4step.safetensors, --inference-steps 4, \
and --guidance-scales 1. The T2V weight wan2.1_t2v_14b_lora_rank64_lightx2v_4step.safetensors \
belongs only on the T2V parent. \
A video seed path is video-to-video on the T2V repo and rejects --video-lengths; trim with frame-end=. \
control=, mask=, and reference= are VACE. Do not put them on a T2V or I2V repo. \
The full checkpoint is Wan-AI/Wan2.1-VACE-1.3B-diffusers. \
Its GGUF is --transformer https://huggingface.co/Teriks/Wan2.1-VACE-1.3B-quants/blob/main/transformer-Q4_K-comfy.gguf \
and its INT8 is --transformer https://huggingface.co/Teriks/Wan2.1-VACE-1.3B-quants/blob/main/transformer-int8_tensorwise-comfy.safetensors. \
The 14B quant files stay on Wan-AI/Wan2.1-VACE-14B-diffusers: \
--transformer https://huggingface.co/QuantStack/Wan2.1_14B_VACE-GGUF/blob/main/Wan2.1_14B_VACE-Q4_K_S.gguf \
or https://huggingface.co/Teriks/Wan2.1-VACE-14B-quants/blob/main/transformer-int8_tensorwise-comfy.safetensors. \
Wan 2.2 text-to-video and video-to-video are Wan-AI/Wan2.2-T2V-A14B-Diffusers, guidance 4, --wan-low-noise-guidance-scales 3. \
Its GGUF experts are --transformer https://huggingface.co/QuantStack/Wan2.2-T2V-A14B-GGUF/blob/main/HighNoise/Wan2.2-T2V-A14B-HighNoise-Q4_K_S.gguf \
and --wan-second-transformer https://huggingface.co/QuantStack/Wan2.2-T2V-A14B-GGUF/blob/main/LowNoise/Wan2.2-T2V-A14B-LowNoise-Q4_K_S.gguf. \
Its FP8 experts are --transformer https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/blob/main/split_files/diffusion_models/wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors \
and --wan-second-transformer https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/blob/main/split_files/diffusion_models/wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors. \
An image input, including a still from the previous step, is Wan-AI/Wan2.2-I2V-A14B-Diffusers \
with that same guidance and the I2V experts. Do not use the T2V repo or its experts for an image. \
A video seed stays on the T2V repo. \
Its GGUF experts are --transformer https://huggingface.co/QuantStack/Wan2.2-I2V-A14B-GGUF/blob/main/HighNoise/Wan2.2-I2V-A14B-HighNoise-Q4_K_S.gguf \
and --wan-second-transformer https://huggingface.co/QuantStack/Wan2.2-I2V-A14B-GGUF/blob/main/LowNoise/Wan2.2-I2V-A14B-LowNoise-Q4_K_S.gguf. \
Its FP8 experts are --transformer https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/blob/main/split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors \
and --wan-second-transformer https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/blob/main/split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors. \
The VAE stays float32 and is not a --quantizer-map target. \
Text-to-video GGUF: --transformer https://huggingface.co/city96/Wan2.1-T2V-14B-gguf/blob/main/wan2.1-t2v-14b-Q4_K_S.gguf \
with parent Wan-AI/Wan2.1-T2V-14B-Diffusers. \
Its FP8 is --transformer https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/blob/main/split_files/diffusion_models/wan2.1_t2v_14B_fp8_scaled.safetensors. \
A Wan GGUF or FP8 file loads only on the parent named with it. \
Wan UMT5-XXL is available quantized, and Wan 2.1 and Wan 2.2 share that encoder. \
A GGUF transformer uses --text-encoders \
"UMT5EncoderModel;model=https://huggingface.co/city96/umt5-xxl-encoder-gguf/blob/main/umt5-xxl-encoder-Q4_K_S.gguf". \
An FP8 transformer uses --text-encoders \
"UMT5EncoderModel;model=https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/blob/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors". \
UMT5 needs no mode and no quantizer. The parent repo still supplies the VAE. \
Do not leave UMT5 on the Diffusers repo for those transformers, and do not say a quantized UMT5 file is unavailable. \
Wan-Animate is --model-type wan-animate, Wan-AI/Wan2.2-Animate-14B-Diffusers, a character still plus \
wan-pose= and wan-face=, or wan-driving= with --wan-animate-preprocess. --video-fps 30. \
GGUF: --transformer https://huggingface.co/QuantStack/Wan2.2-Animate-14B-GGUF/blob/main/Wan2.2-Animate-14B-Q4_K_S.gguf. \
INT8: --transformer https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/blob/main/split_files/diffusion_models/wan2.2_animate_14B_int8_convrot.safetensors. \
Omitting steps uses 20 and omitting guidance uses 1 (WanAnimatePipeline). --video-lengths is rejected. \
replace mode needs wan-background= and mask=. \
Wan-Animate-2 is --model-type wan-animate-2, a character still plus wan-driving= only. \
Omitting steps uses 40 on Wan-AI/Wan2.2-Animate-2-14B-Diffusers and 10 on the distilled repo. \
--video-fps 24. --video-lengths is rejected. No pose, face, or background keywords. \
Base GGUF: --transformer https://huggingface.co/Teriks/Wan-Animate-2-14B-quants/blob/main/transformer-Q4_K-comfy.gguf \
on Wan-AI/Wan2.2-Animate-2-14B-Diffusers. \
INT8: --transformer https://huggingface.co/Teriks/Wan-Animate-2-14B-quants/blob/main/transformer-int8_tensorwise-comfy.safetensors. \
Distilled GGUF: --transformer https://huggingface.co/Teriks/Wan-Animate-2-14B-Distilled-quants/blob/main/transformer-Q4_K-comfy.gguf \
on Wan-AI/Wan2.2-Animate-2-14B-Distilled-Diffusers, 10 steps. \
Those files use ComfyUI tensor names.
- 4x upscaling with diffusion: stabilityai/stable-diffusion-x4-upscaler, --model-type upscaler-x4 --variant fp16. Public.
- 2x latent upscaling: stabilityai/sd-x2-latent-upscaler, --model-type upscaler-x2. Public.
- Instruction editing: timbrooks/instruct-pix2pix (--model-type pix2pix), \
diffusers/sdxl-instructpix2pix-768 (--model-type sdxl-pix2pix). Public.
Only use a --variant that the examples use with that repo."""

_MODEL_TYPE = re.compile(r'--model-type\s+"?([\w-]+)')

REPAIR_PROMPT = """\
dgenerate rejected the config:

{problems}

{config}{references}Fix these problems and reply with the complete corrected config in one ```dgen code block."""


def options_in(text: str) -> list[str]:
    seen = []
    for option in _OPTION.findall(text):
        if option not in seen:
            seen.append(option)
    return seen


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit].rstrip() + '\n[... truncated]'


def _section(chunk: _corpus.Chunk, limit: int) -> str:
    return f'### {chunk.kind}: {chunk.title}\n{_truncate(chunk.text, limit)}'


@dataclasses.dataclass
class RequestFile:
    written: str
    """The path as the user wrote it."""
    config_path: str
    """The path to put in the config, relative to the directory the config runs from."""
    exists: bool


def request_files(request: str, cwd: str, run_dir: str) -> list[RequestFile]:
    """
    File paths named in the request. Relative paths are taken as relative to
    ``cwd`` and rewritten relative to ``run_dir``. URLs are left out.
    """
    files = []
    for match in _REQUEST_FILE.finditer(request):
        written = next(g for g in match.groups() if g)
        if '://' in written or any(f.written == written for f in files):
            continue
        full = os.path.normpath(os.path.join(cwd, os.path.expanduser(written)))
        if os.path.isabs(written):
            config_path = written
        else:
            try:
                config_path = os.path.relpath(full, run_dir)
            except ValueError:
                config_path = full
            if config_path.replace('\\', '/').startswith('../../../'):
                config_path = full
        files.append(RequestFile(written, config_path.replace('\\', '/'), os.path.exists(full)))
    return files


def apply_request_files(config: str, files: list[RequestFile]) -> str:
    """
    Replace request paths the model copied verbatim with their run directory relative form.
    """
    for f in files:
        if f.written != f.config_path:
            config = re.sub(rf'(?<![\w./\\-]){re.escape(f.written)}(?![\w.-])',
                            lambda _: f.config_path, config)
    return config


def placeholder_media_paths(text: str) -> str:
    """
    Turn ``../../media/file`` paths in examples into ``path/to/file`` so the
    model does not treat the example media as files the user has.
    """
    return _MEDIA_PATH.sub(lambda m: f'path/to/{m.group(1)}', text)


_WEIGHT_REQUEST = re.compile(
    r'prompt[- ]weight|\bsd-embed\b|\bcompel\b|\bweight(?:ed|ing)\b', re.IGNORECASE)
_FLUX_REQUEST = re.compile(r'\bflux\b', re.IGNORECASE)
_COMPEL_REQUEST = re.compile(r'\bcompel\b', re.IGNORECASE)
_GATED_HF = re.compile(
    r'flux\.1-dev|\bflux[ -]?dev\b|flux\.1[ .-]*d\b|flux\.1-krea|\bschnell\b|\bkrea|'
    r'flux[ -]?fill|flux\.1-fill|\bkontext\b|'
    r'flux\.2(?!-klein-(?:base-)?4b)|flux-2(?!-klein-(?:base-)?4b)|'
    r'flux2(?!-klein-(?:base-)?4b)|flux 2(?! klein(?: base)? 4b)|'
    r'klein-9b|klein 9b|'
    r'flux\.3|flux-3|flux 3|(?<![a-z0-9])flux3(?![a-z0-9])|'
    r'kandinsky-6\.0-pro-5s|'
    r'kandinsky-?6(?:\.0)?[- ]pro(?![- ]?(?:distill|pretrain))|'
    r'\bsd3\b|\bsd\s*3|stable-diffusion-3|stable diffusion 3|'
    r'\bltx2\b|\bltx\b(?!-video)|deep\s*floyd',
    re.IGNORECASE)
_PUBLIC_HF = re.compile(
    r'\bsdxl\b|stable diffusion xl|\bsd\s*1\.?5\b|\bltx-video\b|\bkolors\b|'
    r'\bcascade\b|\bpix2pix\b|\bupscal',
    re.IGNORECASE)
_CIVITAI_REQUEST = re.compile(r'\bcivit\s*\.?ai\b|\bcivitai\.(?:com|red)\b', re.IGNORECASE)


def wants_prompt_weighting(request: str) -> bool:
    """Whether the request asked for sd-embed, compel, or prompt weighting."""
    return bool(_WEIGHT_REQUEST.search(request))


def _example_source(chunk: _corpus.Chunk) -> str:
    return (chunk.source or '').replace('\\', '/')


def first_draft_recipes(request: str, editor: str | None = None,
                        machine: tuple[bool, float, bool, bool] | None = None) -> str:
    """
    Rules placed after the retrieved examples so the first draft does not copy
    their ``\\print`` wording, a Flux negative, or a weighter with no marks.
    """
    lines = [
        '### write the config from these rules',
        'The examples and the manual say "to run this example" because those files are examples.',
        'Do not copy that sentence.',
        'Never put a # comment between options. A comment there ends the invocation. '
        'Put comments above the model path.',
        'HF_TOKEN is only for a gated checkpoint. A public repo gets no token block, '
        'even when an example for a different repo has one.',
        'Public, no HF_TOKEN: SD 1.5, SD 2.1, SDXL, LTX-Video, Kolors, Stable Cascade, '
        'Wan-AI, upscalers, pix2pix, '
        'Hunyuan-DiT (Tencent-Hunyuan/HunyuanDiT-v1.2-Diffusers, hydit), '
        'HunyuanImage 2.1 (hunyuanvideo-community/HunyuanImage-2.1-Diffusers, hyimage-21), '
        'Klein 4B (black-forest-labs/FLUX.2-klein-4B), Kandinsky 6 Lite distilled, full Lite, and Pro distilled. '
        'Krea 2 is not FLUX.1-Krea-dev. Hunyuan-DiT is not HunyuanVideo and not HunyuanImage.',
        'Gated, HF_TOKEN required: FLUX.1-schnell, FLUX.1-dev, FLUX.1-Krea-dev, FLUX.1-Fill-dev, FLUX.1-Kontext-dev, '
        'black-forest-labs/FLUX.2-dev, black-forest-labs/FLUX.2-klein-9B, '
        'black-forest-labs/FLUX.2-klein-base-9B, black-forest-labs/FLUX.2-klein-9b-kv, '
        'black-forest-labs/flux-3-image-klein, black-forest-labs/flux-3-image-klein-base, '
        'black-forest-labs/flux-3-image-klein-comfy, '
        'Krea 2 (krea/Krea-2-Raw and krea/Krea-2-Turbo, krea2), '
        'kandinskylab/Kandinsky-6.0-Pro-5s-Diffusers, SD3, SD3.5, LTX-2.5, DeepFloyd IF. '
        'Every Klein 9B repo is gated, the Klein 4B repos are not. FLUX.3 Klein distilled, base, and the Comfy repo are gated. '
        'Only full Kandinsky 6 Pro is gated. A Pro GGUF still uses that parent.',
        'For a gated repo the \\print is exactly:',
        r'    \print Set HF_TOKEN environmental variable or pass --auth-token.',
        'One HF_TOKEN \\set and one {% if %} \\print \\exit {% endif %} at the top, after the shebang, '
        'not in a loop and not before each invocation.',
        'CIVIT_AI_TOKEN is only for a civitai.com or civitai.red link. A Hugging Face repo or a local file does not use it.',
        'That \\print is exactly: \\print Set CIVIT_AI_TOKEN environmental variable.',
        'One CIVIT_AI_TOKEN \\set and one early-exit at the top.',
        'Do not put token= or {{ civit_ai_token }} on the download URL. dgenerate appends '
        'CIVIT_AI_TOKEN. Copy the URL with no token query. A trigger word goes in --prompts, never as token= on --loras.',
        'Neither token \\print contains the word "example".',
        'Write --spectrum or --sada alone. Do not copy --spectrum-warmup-steps, --spectrum-flex-windows, '
        '--sada-acc-ranges, or --sada-lagrange-steps, and do not expand --sada into its sample parameters. '
        'Add one of those flags only when the user names that value.',
    ]
    if re.search(r'\b(animat\w*|video|ltx|wan|clip)\b', request, re.IGNORECASE):
        lines += [
            'When the model list names a different repo or transformer for an image, last frame, video, '
            'control, or reference input, use that one and pass the input. Copy its quant file and LoRA. '
            'Do not keep the text-only repo and say the input is unsupported. '
            'Unless the user names Wan or LTX-Video, animate with Lightricks/LTX-2.5-Diffusers, '
            '--model-type ltx2, --guidance-scales 1, --video-fps 24, --model-sequential-offload, '
            '--animation-format mp4. Width and height must be divisible by 32.',
            'Lightricks/LTX-Video is --model-type ltx-video only. Do not write --model-type ltx2 on that repo.',
            'Lightricks/LTX-2, Lightricks/LTX-2.3, and Lightricks/LTX-2.5-Diffusers are --model-type ltx2. '
            'Do not write --model-type ltx-video on those repos. Keep a 2.3 repo when that is the one written.',
            'Wan text-to-video is Wan-AI/Wan2.1-T2V-14B-Diffusers or the 1.3B repo, --model-type wan, '
            '--guidance-scales 5, --video-fps 16, --output-size 832x480, and a negative prompt after ;. No HF_TOKEN. '
            'Wan image-to-video, including animating a still from the previous step, is '
            'Wan-AI/Wan2.1-I2V-14B-480P-Diffusers with --image-seeds {{ quote(first(last_images)) }}. '
            'Do not use the T2V repo for that step. '
            'Wan-Animate is --model-type wan-animate. Wan-Animate-2 is --model-type wan-animate-2. '
            'Do not pass --video-lengths to either.',
            'LTX-only options use the --ltx- prefix, including '
            '--ltx-audio-guidance-scales, and --ltx-ic-lora. --video-lengths is seconds and snaps to 8k+1 frames. '
            'If the user names a duration, use that many seconds. '
            'If they do not, omit --video-lengths so the duration head chooses it. '
            'Do not turn a frame count such as 97 into the length unless they asked for 97 seconds. '
            'For a sharper clip, --ltx-latent-upscale in the same generation; --output-size must be divisible by 64.',
            'The last frame is last-frame= on --image-seeds, at strength 1. strength= is the condition weight. '
            '--image-seed-strengths fills LTX groups that omit strength=.',
            'LTX image-to-video uses --image-seeds {{ quote(first(last_images)) }} and describes the sound.',
        ]
    if _GATED_HF.search(request):
        lines.append(
            'This request uses a gated checkpoint. Include one HF_TOKEN early-exit at the top of the config only.')
    elif _PUBLIC_HF.search(request):
        lines.append('This request uses a public checkpoint. Do not add HF_TOKEN.')
    if _CIVITAI_REQUEST.search(request):
        lines.append(
            'This request downloads from CivitAI. Include one CIVIT_AI_TOKEN early-exit at the top of the config only.')
    else:
        lines.append('This request has no CivitAI link. Do not add CIVIT_AI_TOKEN.')
    if _FLUX_REQUEST.search(request):
        lines.append(
            'This request uses Flux. --prompts is the description only: no ";", no negative prompt. '
            'Flux and flux-kontext can take a negative prompt only when the user asks for one '
            'and --flux-true-cfg-scales is greater than 1.')
    if wants_prompt_weighting(request):
        if _COMPEL_REQUEST.search(request):
            lines += [
                'This request asks for compel weighting. Write the marks on this request\'s subjects:',
                '--prompt-weighter compel',
                '--prompts "(main subject)+ , (second subject)++"',
                'word+ and (phrase)+ are compel. A plain sentence with --prompt-weighter does nothing.',
            ]
        else:
            lines += [
                'This request asks for prompt weighting. Write sd-embed marks on this request\'s subjects:',
                '--prompt-weighter sd-embed',
                '--prompts "((requested style)) of a (main subject:1.3), (second subject:1.2), setting"',
                '(phrase:1.3) and ((phrase)) are sd-embed. word+ is compel, not sd-embed. '
                'A plain sentence with --prompt-weighter does nothing.',
            ]
    return '\n'.join(lines)


def prefer_weighting_examples(request: str, examples: list[_corpus.Chunk],
                              index: _index.Index) -> list[_corpus.Chunk]:
    """
    Put a prompt-weighting example first when the request asks for weights,
    so the first draft copies ``(phrase:1.3)`` instead of a plain sentence.
    """
    if not wants_prompt_weighting(request):
        return examples
    already = [c for c in examples if 'prompt_weighting' in _example_source(c)]
    rest = [c for c in examples if 'prompt_weighting' not in _example_source(c)]
    if already:
        return already + rest
    want_flux = 'flux' in request.lower()
    want_compel = bool(re.search(r'\bcompel\b', request, re.IGNORECASE))
    best, best_score = None, -1
    for chunk in index.chunks:
        if chunk.kind != 'example':
            continue
        src = _example_source(chunk)
        if 'prompt_weighting' not in src:
            continue
        score = 0
        if want_flux and 'flux' in src:
            score += 3
        if want_compel and 'compel' in src:
            score += 2
        if not want_compel and 'sd-embed' in src:
            score += 2
        if 'llm4gen' in src:
            score -= 2
        if score > best_score:
            best, best_score = chunk, score
    if best is None:
        return examples
    return [best] + [c for c in rest if _example_source(c) != _example_source(best)][:MAX_EXAMPLES - 1]


def _kind(hint) -> str:
    """
    A short name for a template variable's type.
    """
    args = [a for a in typing.get_args(hint) if a is not type(None)]
    if typing.get_origin(hint) in (typing.Union, types.UnionType) and len(args) == 1:
        hint = args[0]
    origin = typing.get_origin(hint) or hint
    if origin is bool:
        return 'bool'
    if origin is str:
        return 'str'
    if origin in (int, float):
        return 'number'
    if origin is tuple:
        return 'tuple'
    if origin is dict:
        return 'dict'
    if isinstance(origin, type) and issubclass(origin, enum.Enum):
        return 'enum'
    if isinstance(origin, type) and issubclass(origin, collections.abc.Iterable):
        return 'list'
    return 'value'


@functools.cache
def template_reference() -> str:
    """
    Every template variable and function a config can use, read from dgenerate's config runner.
    """
    import dgenerate.batchprocess as _batchprocess

    runner = _batchprocess.ConfigRunner()
    variables = runner._generate_template_variables_with_types()
    last = ', '.join(f'{name} ({_kind(hint)})' for name, (hint, _) in variables.items() if name.startswith('last_'))
    other = ', '.join(name for name in variables if not name.startswith('last_'))
    functions = ', '.join(sorted(runner.template_functions))
    return (
        '### reference: template variables and functions\n'
        'After every invocation, each of its options is available to later lines as a last_ variable. '
        'Options that take several values are lists, unset options are None or empty. '
        'last_images and last_animations list the files it wrote, \\image_process sets them too.\n'
        f'{last}\n\n'
        f'Other variables: {other}\n\n'
        f'Template functions: {functions}\n\n'
        'Common uses:\n'
        '--image-seeds {{ quote(last_images) }}\n'
        '--image-seeds {{ quote(first(last_animations)) }}\n'
        '--prompts {{ format_prompt(last_prompts) }}\n'
        "--seeds {{ last_seeds | join(' ') }} --seeds-to-images (pairs each seed with the image it made, "
        'without --seeds-to-images every seed runs on every image)\n'
        '\\set still {{ quote(first(last_images)) }}\n'
        '\\image_process {{ quote(first(last_images)) }} --output upscaled.png '
        '--processors upscaler;model=https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/'
        'realesr-general-x4v3.pth')


def _matching_guides(request: str, hits: list[_index.SearchHit], index: _index.Index) -> list[_corpus.Chunk]:
    """
    Guide sections that match the request, retrieved hits first, then title-word overlap.
    """
    chosen, seen = [], set()
    for chunk in index.chunks:
        if chunk.kind != 'guide' or chunk.id in seen:
            continue
        title = chunk.title.lower()
        if 'first draft' in title or (
                wants_prompt_weighting(request) and 'prompt weighting' in title):
            seen.add(chunk.id)
            chosen.append(chunk)
    for hit in hits:
        if hit.chunk.kind == 'guide' and hit.chunk.id not in seen:
            seen.add(hit.chunk.id)
            chosen.append(hit.chunk)
    query = set(_index.tokenize(request))
    extra = []
    for chunk in index.chunks:
        if chunk.kind != 'guide' or chunk.id in seen:
            continue
        extra.append((len(query & set(_index.tokenize(chunk.title))), chunk))
    extra.sort(key=lambda item: item[0], reverse=True)
    for overlap, chunk in extra:
        if overlap < 2 or len(chosen) >= MAX_GUIDES:
            break
        chosen.append(chunk)
    return chosen[:MAX_GUIDES]


def build_context(request: str, hits: list[_index.SearchHit], index: _index.Index) -> str:
    """
    Pick the closest examples, help for every option and scheduler they and the request use,
    the template reference, and the best matching documentation, within
    :data:`CONTEXT_BUDGET` characters.
    """
    examples, references = [], []
    seen_sources = set()
    for hit in hits:
        chunk = hit.chunk
        if chunk.kind == 'example':
            if chunk.source not in seen_sources and len(examples) < MAX_EXAMPLES:
                seen_sources.add(chunk.source)
                examples.append(chunk)
        elif chunk.kind != 'guide':
            references.append(chunk)

    examples = prefer_weighting_examples(request, examples, index)
    sections = [placeholder_media_paths(_section(c, MAX_EXAMPLE_CHARS)) for c in examples]
    for chunk in _matching_guides(request, hits, index):
        sections.append(_section(chunk, MAX_GUIDE_CHARS))
    sections.append(template_reference())
    used = sum(len(s) for s in sections)

    included = set()
    wanted_options = options_in(request)
    for chunk in examples:
        wanted_options += [o for o in _OPTION_LINE.findall(chunk.text) if o not in wanted_options]
    wanted = [index.argument(o) for o in wanted_options]
    for text in [request] + [c.text for c in examples]:
        wanted += [index.scheduler(name) for name in _SCHEDULER.findall(text)]
    for chunk in wanted:
        if chunk is None or chunk.id in included:
            continue
        section = _section(chunk, MAX_ARGUMENT_CHARS)
        if used + len(section) > CONTEXT_BUDGET * 0.8:
            break
        included.add(chunk.id)
        sections.append(section)
        used += len(section)

    for chunk in references:
        if chunk.id in included:
            continue
        section = _section(chunk, MAX_REFERENCE_CHARS)
        if used + len(section) > CONTEXT_BUDGET:
            continue
        included.add(chunk.id)
        sections.append(section)
        used += len(section)

    sections.append(MODEL_TABLE)

    guide = prompt_guide(examples)
    if guide:
        sections.append(guide)

    return '\n\n'.join(sections)


def prompt_guide(examples: list[_corpus.Chunk]) -> str:
    """
    How to write the prompt for the model types the examples use. Invocations
    without --model-type are Stable Diffusion.
    """
    model_types = []
    for chunk in examples:
        for model_type in _MODEL_TYPE.findall(chunk.text) or ['sd']:
            if model_type in PROMPT_GUIDES and model_type not in model_types:
                model_types.append(model_type)
    if not model_types:
        return ''
    lines = [f'- --model-type {t}: {PROMPT_GUIDES[t]}' for t in model_types]
    return '### reference: prompt guide\nHow to write --prompts for each model type:\n' + '\n'.join(lines)


def user_message(request: str, context: str, files: list[RequestFile],
                 editor: str | None = None,
                 machine: tuple[bool, float, bool, bool] | None = None) -> str:
    for f in files:
        request = re.sub(rf'(?<![\w./\\-]){re.escape(f.written)}(?![\w.-])',
                         lambda _: f'"{f.config_path}" (input file)', request)
    body = (f'Reference material from the dgenerate documentation and examples:\n\n{context}\n\n')
    if editor and editor.strip():
        body += (
            'Current config in the editor. Apply the request as an edit of this config. '
            'Return the complete revised config. Keep every line the request does not ask to change. '
            'Do not wrap a line, and do not insert a blank line inside an invocation: a blank line '
            'ends it, and the next option line is then run with no model path. Leave every {{ }} '
            'expression on the line it already occupies.\n\n'
            f'{editor.strip()}\n\n'
            f'Request:\n{request}\n')
        return body
    return body + f'Request:\n{request}\n\n{first_draft_recipes(request, machine=machine)}'


def inputs_used_as_output(config: str, files: list[RequestFile]) -> list[str]:
    """
    Request input files the model wrote into an output option.
    """
    problems = []
    for match in re.finditer(r'^\s*(-o|-op|--output-path|--output-prefix)\s+(.+)$', config, re.MULTILINE):
        value = match.group(2).strip().strip('"\'')
        for f in files:
            if value in (f.config_path, f.written):
                problems.append(f'{match.group(1)} is set to the input file {value}. Use a new '
                                f'output directory name instead, for example a short name for the result.')
    return problems


_POSITIVE_QUALITY = re.compile(
    r'\b(highly detailed|sharp focus|masterpiece|best quality|high quality|ultra detailed|'
    r'high resolution|[48]k)\b', re.IGNORECASE)


def split_prompts(config: str) -> list[str]:
    """
    Prompt values that put positive text in the negative prompt: more than one ``;``,
    or quality words after the ``;``.
    """
    problems = []
    for match in re.finditer(r'(?<![\w-])(--[\w-]*prompts)[ \t]+(.+)$', config, re.MULTILINE):
        try:
            values = _textprocessing.shell_parse(
                match.group(2), expand_home=False, expand_vars=False, expand_glob=False)
        except _textprocessing.ShellParseSyntaxError:
            values = [match.group(2)]
        for value in values:
            if value.startswith('-'):
                break
            text = re.sub(r'<[^<>]*>', '', value)
            if text.count(';') > 1:
                problems.append(
                    f'{match.group(1)} "{value}" has more than one ;. Only the first ; is the split, '
                    f'so everything after it becomes the negative prompt. Join the positive phrases '
                    f'with commas, and after the one ; keep only what the output must not show.')
                continue
            negative = text.partition(';')[2]
            quality = sorted({m.group(1).lower() for m in _POSITIVE_QUALITY.finditer(negative)})
            if quality:
                problems.append(
                    f'{match.group(1)} "{value}" puts {", ".join(quality)} after the ;, in the negative '
                    f'prompt, so the model avoids them. Move them before the ; and keep only defects '
                    f'like "blurry, low quality" after it.')
    return problems


@dataclasses.dataclass(frozen=True)
class MemorySpec:
    """Flags one model needs on this computer. ``nothing`` means the examples load it as-is."""

    offload: str | None = None
    second_offload: str | None = None
    quantizer: str | None = None
    quantizer_map: tuple[str, ...] | None = None
    forbid_quantizer: bool = False
    nothing: bool = False


def _quant_uri(cuda: bool, bitsandbytes: bool, sdnq: bool) -> str | None:
    """4-bit quantizer URI. bitsandbytes is preferred over sdnq. CPU has neither."""
    if not cuda:
        return None
    if bitsandbytes:
        return 'bnb;bits=4'
    if sdnq:
        return 'sdnq;type=int4'
    return None


def _spec_text(spec: MemorySpec) -> str:
    parts = []
    if spec.offload == 'sequential':
        parts.append('--model-sequential-offload')
    elif spec.offload == 'cpu':
        parts.append('--model-cpu-offload')
    if spec.second_offload == 'cpu':
        parts.append('--second-model-cpu-offload')
    if spec.quantizer:
        quantizer = f'--quantizer {spec.quantizer}'
        if spec.quantizer_map:
            quantizer += ' --quantizer-map ' + ' '.join(spec.quantizer_map)
        parts.append(quantizer)
    if parts:
        return ' and '.join(parts)
    if spec.nothing:
        return 'no offload and no quantizer'
    return ''


def _memory_spec(kind: str | None, cuda: bool, gib: float, bitsandbytes: bool, sdnq: bool) -> MemorySpec | None:
    """
    The example's memory flags for one kind of checkpoint.

    Cutoffs are the ``gpu_memory_gib`` tests in ``examples/``. SD3 full checkpoints
    use 8-bit above 24 GiB and never sdnq. Z-Image full checkpoints offload at
    16 GiB and below and are not quantized. Klein 4B quantizes above 12 GiB.
    Flux.2 dev and Klein 9B quantize above 24 GiB.
    """
    quantizer = _quant_uri(cuda, bitsandbytes, sdnq)
    if kind in ('sequential', 'ltx-full', 'flux-comfy'):
        return MemorySpec('sequential', forbid_quantizer=True)
    if kind in ('ltx-gguf', 'packed-cpu', 'krea2-packed'):
        return MemorySpec('cpu', forbid_quantizer=True)
    if kind == 'cascade':
        return MemorySpec('cpu', second_offload='cpu', forbid_quantizer=True)
    if kind == 'kolors':
        if bitsandbytes and cuda and gib > 15:
            return MemorySpec(quantizer='bnb;bits=4')
        if bitsandbytes and cuda and gib > 7:
            return MemorySpec(quantizer='bnb;bits=4;bits4-quant-type=nf4;bits4-use-double-quant=True')
        if sdnq and cuda and gib > 15:
            return MemorySpec(quantizer='sdnq;type=int4')
        return MemorySpec('sequential')
    if kind == 'sd3-full':
        if cuda and bitsandbytes and gib > 24:
            return MemorySpec(quantizer='bnb;bits=8')
        return MemorySpec('sequential')
    if kind == 'sd3-pre':
        mapped = quantizer if quantizer and gib > 15 else None
        return MemorySpec('cpu', quantizer=mapped, quantizer_map=('text_encoder_3',) if mapped else None)
    if kind == 'flux-full':
        if quantizer and gib > 15:
            return MemorySpec(quantizer=quantizer)
        return MemorySpec('sequential')
    if kind == 'flux-control':
        if quantizer and gib > 24:
            return MemorySpec(quantizer=quantizer)
        return MemorySpec('sequential')
    if kind == 'flux-gguf':
        mapped = quantizer if quantizer and gib > 15 else None
        # text_encoder is CLIP-L, text_encoder_2 is T5
        return MemorySpec('cpu', quantizer=mapped, quantizer_map=('text_encoder_2',) if mapped else None)
    if kind == 'flux2-heavy':
        if quantizer and gib > 24:
            return MemorySpec(quantizer=quantizer)
        return MemorySpec('sequential')
    if kind == 'klein4-full':
        if quantizer and gib > 12:
            return MemorySpec(quantizer=quantizer)
        return MemorySpec('sequential')
    if kind == 'flux2-pre-dev':
        mapped = quantizer if quantizer and gib > 16 else None
        return MemorySpec('sequential', quantizer=mapped, quantizer_map=('text_encoder',) if mapped else None)
    if kind == 'flux2-pre-klein':
        mapped = quantizer if quantizer and gib > 12 else None
        return MemorySpec('sequential', quantizer=mapped, quantizer_map=('text_encoder',) if mapped else None)
    if kind == 'qwen-full':
        if quantizer and gib > 24:
            return MemorySpec(quantizer=quantizer)
        return MemorySpec('sequential')
    if kind == 'qwen-pre':
        mapped = quantizer if quantizer and gib > 16 else None
        return MemorySpec('sequential', quantizer=mapped, quantizer_map=('text_encoder',) if mapped else None)
    if kind == 'zimage-full':
        if not cuda or gib <= 16:
            return MemorySpec('sequential', forbid_quantizer=True)
        return MemorySpec(nothing=True, forbid_quantizer=True)
    if kind == 'zimage-pre':
        mapped = quantizer if quantizer and gib > 12 else None
        offload = 'sequential' if (not cuda or gib <= 16) else None
        return MemorySpec(offload, quantizer=mapped, quantizer_map=('text_encoder',) if mapped else None)
    if kind == 'zimage-comfy-model':
        offload = 'sequential' if (not cuda or gib <= 16) else None
        return MemorySpec(offload)
    if kind == 'zimage-sdnq':
        if not cuda or gib <= 16:
            return MemorySpec('cpu', forbid_quantizer=True)
        return MemorySpec(nothing=True, forbid_quantizer=True)
    if kind == 'hydit':
        return MemorySpec(nothing=True, forbid_quantizer=True)
    return None


_SEQUENTIAL_TYPES = frozenset({
    'krea2', 'wan', 'wan-animate', 'wan-animate-2', 'ltx2',
    'hyvideo-15', 'motif-video', 'kandinsky5-image', 'kandinsky5-video',
    'kandinsky6-video', 'minimax-h3-video', 'minimax-h3-image', 'flux3',
    'hyimage-21', 'hyimage-21-refiner', 'qwen-image-21',
    'if', 'ifs', 'ifs-img2img',
})
_UNCHECKED_TYPES = frozenset({
    'sd', 'pix2pix', 'sdxl', 'sdxl-pix2pix', 'upscaler-x2', 'upscaler-x4',
    '', 'z-image-omni',
})
_FLUX_TYPES = frozenset({'flux', 'flux-fill', 'flux-kontext'})
_QWEN_TYPES = frozenset({'qwen-image', 'qwen-image-edit', 'qwen-image-layered'})
_PREQUANTIZED = re.compile(r'\.gguf|fp8|fp4|nvfp4|int8|q\d-k|q4-0|q8-0', re.IGNORECASE)
# Comfy all-in-one files that already hold the text encoders.
_ALL_IN_ONE_FILE = re.compile(
    r'incl[_-]?clips|t5xxlfp8|flux1-schnell-fp8|schnell-fp8',
    re.IGNORECASE)


def _norm_blob(*parts: str | None) -> str:
    return ' '.join(part or '' for part in parts).lower().replace('_', '-')


def _is_prequantized(*parts: str | None) -> bool:
    return bool(_PREQUANTIZED.search(_norm_blob(*parts)))


def _file_includes_text_encoders(path: str | None) -> bool:
    return bool(path and _ALL_IN_ONE_FILE.search(str(path).replace('\\', '/')))


def memory_kind(model_type: str, model_path: str, transformer: str | None = None,
                text_encoders: collections.abc.Iterable[str] | None = None,
                control_loras: collections.abc.Iterable[str] | None = None) -> str | None:
    """Which memory row an invocation uses. ``None`` means the examples set no flags."""
    mt = (model_type or '').lower()
    # A GGUF or FP8 file as the model path is the same prequantized transformer
    # as --transformer. Official as-model and Comfy single-file configs use that form.
    prequantized = _is_prequantized(transformer) or _is_prequantized(model_path)
    text_prequantized = _is_prequantized(*(text_encoders or ()))
    if mt in _UNCHECKED_TYPES:
        return None
    if mt == 'krea2' and prequantized and text_prequantized:
        return 'krea2-packed'
    if mt in _SEQUENTIAL_TYPES:
        return 'sequential'
    if mt == 'ltx-video':
        return 'ltx-gguf' if prequantized else 'ltx-full'
    if mt == 's-cascade':
        return 'cascade'
    if mt == 'kolors':
        return 'kolors'
    if mt == 'hydit':
        return 'hydit'
    names = _norm_blob(model_path, transformer)
    if mt == 'z-image':
        if 'sdnq' in _norm_blob(model_path):
            return 'zimage-sdnq'
        blob = _norm_blob(model_path, transformer)
        if prequantized and (transformer or '.gguf' in blob):
            return 'zimage-pre'
        if prequantized:
            # Official Comfy INT8 as-model examples keep the prequantized
            # offload and do not add a second text-encoder quantizer.
            return 'zimage-comfy-model'
        return 'zimage-full'
    if mt in ('sd3', 'sd3-pix2pix'):
        if prequantized and (text_prequantized or _file_includes_text_encoders(model_path)):
            return 'packed-cpu'
        return 'sd3-pre' if prequantized else 'sd3-full'
    if mt in _FLUX_TYPES:
        blob = _norm_blob(model_path, transformer)
        if prequantized and (text_prequantized or _file_includes_text_encoders(model_path)):
            return 'packed-cpu'
        if prequantized and '.gguf' in blob:
            return 'flux-gguf'
        if prequantized:
            return 'flux-comfy'
        if any(control_loras or ()):
            return 'flux-control'
        return 'flux-full'
    if mt in ('flux2', 'flux2-klein-kv'):
        klein = 'klein' in names or mt == 'flux2-klein-kv'
        if prequantized and text_prequantized:
            return 'packed-cpu'
        if prequantized and klein:
            return 'flux2-pre-klein'
        if prequantized:
            return 'flux2-pre-dev'
        # klein-base-4B is still the 4B checkpoint. The hyphen is not always before 4b.
        if 'klein' in names and re.search(r'4b', names):
            return 'klein4-full'
        return 'flux2-heavy'
    if mt in _QWEN_TYPES:
        return 'qwen-pre' if prequantized else 'qwen-full'
    return None


def _request_prequantized(text: str) -> bool:
    return bool(re.search(r'\.gguf|\bfp8\b|\bfp4\b|nvfp4|\bint8\b|q\d-k', text))


def _request_kinds(request: str) -> list[str]:
    """Memory rows named by the request, most specific model first."""
    text = request.lower().replace('_', '-')
    pre = _request_prequantized(text)
    found: list[str] = []

    def add(kind: str) -> None:
        if kind not in found:
            found.append(kind)

    # klein-base-4B is still the 4B checkpoint. The hyphen is not always before 4b.
    klein4 = bool(re.search(r'klein', text) and re.search(r'4b', text))
    flux3 = bool(re.search(r'flux\.3|flux3|flux-3\b|flux 3', text))
    flux2 = bool(re.search(r'flux\.2|flux2|flux-2|flux 2', text))
    if flux3:
        add('sequential')
    elif klein4:
        add('flux2-pre-klein' if pre else 'klein4-full')
    elif flux2:
        if 'klein' in text:
            add('flux2-pre-klein' if pre else 'flux2-heavy')
        else:
            add('flux2-pre-dev' if pre else 'flux2-heavy')
    elif re.search(r'\bflux\b|flux\.1|flux1', text):
        if re.search(r'control[- ]lora', text):
            add('flux-control')
        elif 'gguf' in text:
            add('flux-gguf')
        elif pre:
            add('flux-comfy')
        else:
            add('flux-full')
    if re.search(r'z-image|zimage|z image', text):
        if 'sdnq' in text:
            add('zimage-sdnq')
        elif pre:
            add('zimage-pre')
        else:
            add('zimage-full')
    if re.search(r'qwen-image-2\.1|qwen-image-21(?!\d)|qwen image 2\.1', text):
        add('sequential')
    elif re.search(r'qwen-image|qwen image', text):
        add('qwen-pre' if pre else 'qwen-full')
    if re.search(r'\bsd3\b|sd3\.5|stable-diffusion-3|stable diffusion 3', text):
        add('sd3-pre' if pre else 'sd3-full')
    if re.search(r'\bkolors\b', text):
        add('kolors')
    if re.search(r'\bkrea\s*-?\s*2\b|krea2', text) and not re.search(r'flux\.1\b|flux1\b', text):
        if pre and re.search(r'text[- ]encoder', text):
            add('krea2-packed')
        else:
            add('sequential')
    if re.search(r'ltx-2|ltx2(?!\d)|ltxv2|ltxv-2\.\d', text):
        add('sequential')
    elif re.search(r'ltx-video|ltxvideo|\bltxv\b|ltx video', text):
        add('ltx-gguf' if 'gguf' in text else 'ltx-full')
    if re.search(r'\bwan\b|wan\d|wan-\d', text):
        add('sequential')
    if re.search(r'hunyuan-?dit|\bhydit\b|hunyuan dit', text):
        add('hydit')
    image21 = bool(re.search(r'hunyuan-?image|hyimage', text)) and not re.search(r'3\.0|image-3', text)
    video15 = bool(re.search(r'hunyuan-?video-?1\.5|hunyuanvideo1\.5|hyvideo', text))
    kandinsky6 = bool(re.search(r'kandinsky-6|kandinsky6', text))
    kandinsky5 = bool(re.search(r'kandinsky-5|kandinsky5', text)) and not kandinsky6
    if kandinsky6:
        add('sequential')
    if image21 or video15 or kandinsky5 or re.search(r'motif-video|\bmotif\b|deepfloyd|\bif-i-', text):
        add('sequential')
    elif re.search(r'\bcascade\b', text):
        add('cascade')
    return found


def _offload_ok(required: str | None, sequential: bool, cpu: bool, group: bool) -> bool:
    if required is None:
        return True
    if required == 'sequential':
        return sequential or group
    if required == 'cpu':
        return cpu or sequential or group
    return False


def _quantizer_ok(spec: MemorySpec, quantizer: str | None, quantizer_map: collections.abc.Iterable[str] | None) -> bool:
    if not spec.quantizer:
        return True
    if not quantizer or spec.quantizer not in quantizer:
        return False
    mapped = set(quantizer_map or ())
    if spec.quantizer_map:
        return set(spec.quantizer_map).issubset(mapped)
    if not mapped:
        return True
    return bool(mapped & {'transformer', 'unet', 'transformer_2'})


def memory_problem(model_type: str, model_path: str, *,
                   transformer: str | None = None,
                   text_encoders: collections.abc.Iterable[str] | None = None,
                   control_loras: collections.abc.Iterable[str] | None = None,
                   quantizer: str | None = None,
                   quantizer_map: collections.abc.Iterable[str] | None = None,
                   sequential: bool = False, cpu: bool = False, group: bool = False,
                   second_sequential: bool = False, second_cpu: bool = False,
                   cuda: bool, gib: float, bitsandbytes: bool, sdnq: bool) -> str | None:
    """
    What to tell the model when an invocation does not match this GPU's row.

    An offload satisfies a quantizer-only row, because it also fits. A quantizer
    does not satisfy an offload row. Text-encoder-only quantization does not
    satisfy a global quantizer. The row is the example-size baseline. A larger
    resolution or a longer video is the Resolution rule in the machine plan.
    """
    spec = _memory_spec(memory_kind(model_type, model_path, transformer, text_encoders, control_loras),
                        cuda, gib, bitsandbytes, sdnq)
    if spec is None:
        return None
    if spec.forbid_quantizer and quantizer:
        flags = _spec_text(spec)
        extra = f' Write {flags}.' if flags and flags != 'no offload and no quantizer' else ''
        return (f'{model_path or model_type} must not be quantized on this GPU. '
                f'Do not pass --quantizer.{extra}')
    if spec.nothing and (sequential or cpu or group or second_sequential or second_cpu):
        return (f'{model_path or model_type} must not use offload on this GPU. '
                'Do not pass an offload flag.')
    offload_ok = _offload_ok(spec.offload, sequential, cpu, group)
    second_ok = _offload_ok(spec.second_offload, second_sequential, second_cpu, False)
    quantizer_ok = _quantizer_ok(spec, quantizer, quantizer_map)
    any_offload = sequential or cpu or group
    if spec.offload and spec.quantizer:
        fits = offload_ok and quantizer_ok and second_ok
    elif spec.offload:
        fits = offload_ok and second_ok
    elif spec.quantizer:
        fits = quantizer_ok or any_offload
    elif spec.second_offload:
        fits = second_ok
    else:
        fits = True
    if fits:
        return None
    return (f'{model_path or model_type} is missing the memory flags for this GPU ({gib:.1f} GiB). '
            f'Write {_spec_text(spec)} on that invocation.')


# Representative GiB for each tier. 48 stands for 32, 48, and 80 GiB cards,
# which take the same branch as any GPU above 24 GiB.
_GPU_TIERS = (
    (8.0, '8 GiB'),
    (12.0, '12 GiB'),
    (16.0, '16 GiB'),
    (24.0, '24 GiB'),
    (48.0, '32 GiB and above'),
)


def _tier_name(gib: float) -> str:
    """The consumer or large tier a GPU's GiB uses."""
    if gib <= 8:
        return '8 GiB'
    if gib <= 12:
        return '12 GiB'
    if gib <= 16:
        return '16 GiB'
    if gib <= 24:
        return '24 GiB'
    return '32 GiB and above'


def _tier_flags(kind: str, cuda: bool, bitsandbytes: bool, sdnq: bool, note: str = '') -> str:
    """One model's flags at every GPU tier, with identical neighbors joined."""
    grouped: list[tuple[list[str], str]] = []
    for gib, label in _GPU_TIERS:
        spec = _memory_spec(kind, cuda, gib, bitsandbytes, sdnq)
        text = _spec_text(spec) if spec is not None else ''
        if note and 'quantizer' not in text:
            text = f'{text}. {note}' if text else note
        if grouped and grouped[-1][1] == text:
            grouped[-1][0].append(label)
        else:
            grouped.append(([label], text))
    if len(grouped) == 1:
        return f'  every tier: {grouped[0][1]}'
    lines = []
    for labels, text in grouped:
        lines.append(f'  {", ".join(labels)}: {text}')
    return '\n'.join(lines)


def offload_plan(cuda: bool, gib: float, bitsandbytes: bool, sdnq: bool) -> str:
    """
    Memory flags for every model at each consumer tier and on large GPUs.

    The flags are the branch the examples take at that size. A prequantized
    transformer keeps its offload and may quantize only the text encoder.
    """
    def block(heading: str, kind: str, note: str = '') -> str:
        return f'- {heading}\n{_tier_flags(kind, cuda, bitsandbytes, sdnq, note)}'

    lines = [
        'GPU tiers: 8 GiB, 12 GiB, 16 GiB, and 24 GiB are consumer cards. '
        '32 GiB and above covers 32, 48, and 80 GiB cards.',
        f'This computer has {gib:.1f} GiB, the {_tier_name(gib)} tier. Write that tier\'s flags.',
        'The user did not name an offload or a quantizer: use the full-checkpoint line.',
        'The user asked for a GGUF, FP8, FP4, NVFP4, INT8, or Q4 transformer and left '
        'the text encoder as the repository default: use the prequantized line. '
        'Do not add --quantizer unless that line includes one.',
        'The user asked for both the transformer and the text encoder to be already '
        'quantized, for example Q4 GGUF for both: use the both-quantized line. '
        'Write those files and the offload on that line. Do not pass --quantizer.',
        'The user named --model-sequential-offload, --model-cpu-offload, or '
        '--model-group-offload: write the flag they named, unless the Resolution rule '
        'calls for a stronger one on this GPU. Still follow the quantizer '
        'part of the matching line unless they also named a quantizer or a quantized file.',
        'The user named a quantizer such as bnb or sdnq: write that quantizer, and still '
        'write the offload from the matching line unless they also named an offload.',
        'Resolution: each tier line is for that model\'s usual size and, for video, its usual '
        'length. That is the baseline. A larger resolution or a longer video uses more memory. '
        'An 8-bit Comfy quant, FP8, NVFP4, or a GGUF does not remove that cost. A file that fits '
        'at the baseline can still exceed 16 GiB at a larger resolution, such as 2048, or at a '
        'longer video length. Above the baseline, step the offload up. '
        '--model-sequential-offload is the strongest, then --model-group-offload, then '
        '--model-cpu-offload. On 8, 12, and 16 GiB that is often --model-sequential-offload, even '
        'when the baseline line is only a quantizer or --model-cpu-offload. On 24 GiB and above '
        'the tier line often still fits. A still above the baseline also gets --vae-tiling. '
        'Video models do not take --vae-tiling. A larger frame or a longer video steps the offload up.',
        block('krea2, quantized transformer and quantized text encoder', 'krea2-packed', 'No quantizer.'),
        block(
            'krea2 otherwise, and wan, wan-animate, wan-animate-2, ltx2, hyvideo-15, '
            'motif-video, kandinsky5-image, kandinsky5-video, kandinsky6-video, minimax-h3-video, minimax-h3-image, flux3, hyimage-21, '
            'hyimage-21-refiner, qwen-image-21, if, ifs, ifs-img2img',
            'sequential', 'No quantizer, including a GGUF or FP8 file.'),
        block('ltx-video, full checkpoint', 'ltx-full', 'No quantizer.'),
        block('ltx-video, prequantized transformer', 'ltx-gguf', 'No quantizer.'),
        block('s-cascade', 'cascade', 'No quantizer.'),
        '- hydit\n  every tier: no quantizer and no offload.',
        '- sd, pix2pix, sdxl, sdxl-pix2pix, upscaler-x2, upscaler-x4\n'
        '  every tier: no quantizer. --model-cpu-offload only when the closest example uses it.',
        block('kolors', 'kolors'),
        block('sd3, sd3-pix2pix, full checkpoint', 'sd3-full'),
        block('sd3, prequantized transformer', 'sd3-pre'),
        block('flux, flux-fill, flux-kontext, full checkpoint', 'flux-full'),
        block('flux, flux-fill, flux-kontext, control lora', 'flux-control'),
        block('flux, flux-fill, flux-kontext, GGUF transformer', 'flux-gguf'),
        block('flux, flux-fill, flux-kontext, FP8 or Comfy transformer', 'flux-comfy', 'No quantizer.'),
        block('flux2 dev, flux2 klein 9b, flux2-klein-kv, full checkpoint', 'flux2-heavy'),
        block('flux2 klein 4b, full checkpoint', 'klein4-full'),
        block('flux2 dev, prequantized transformer', 'flux2-pre-dev'),
        block(
            'flux2 klein 4b, flux2 klein 9b, flux2-klein-kv, prequantized transformer',
            'flux2-pre-klein'),
        block('flux2, transformer and text encoder both already quantized', 'packed-cpu', 'No quantizer.'),
        block('qwen-image, qwen-image-edit, qwen-image-layered, full checkpoint', 'qwen-full'),
        block('qwen-image, qwen-image-edit, qwen-image-layered, prequantized transformer', 'qwen-pre'),
        block('z-image, full checkpoint', 'zimage-full', 'Do not pass --quantizer'),
        block('z-image, prequantized transformer', 'zimage-pre'),
        block('z-image, SDNQ checkpoint', 'zimage-sdnq', 'Do not pass --quantizer'),
    ]
    return '\n'.join(lines)


def machine_state() -> tuple[bool, float, bool, bool]:
    """CUDA, accelerator GiB, bitsandbytes, and sdnq for this computer."""
    import dgenerate.batchprocess.configrunnerbuiltins as _builtins

    cuda = bool(_builtins.have_cuda())
    try:
        gib = float(_builtins.total_memory(unit='gib'))
    except Exception:
        gib = 0.0
    return cuda, gib, bool(_builtins.have_feature('bitsandbytes')), bool(_builtins.have_feature('sdnq'))


def machine_report() -> str:
    """
    Accelerator memory and installed quantizers, plus one offload line per family.
    """
    import dgenerate.batchprocess.configrunnerbuiltins as _builtins

    device = _builtins.default_device()
    cuda, gib, bitsandbytes, sdnq = machine_state()
    quantizers = [name for name, present in (('bitsandbytes', bitsandbytes), ('sdnq', sdnq)) if present]
    plan = offload_plan(cuda, gib, bitsandbytes, sdnq)
    return (
        '### machine\n'
        f'Default device: {device}. CUDA: {cuda}. XPU: {_builtins.have_xpu()}. '
        f'MPS: {_builtins.have_mps()}.\n'
        f'Accelerator memory: {gib:.1f} GiB. This is the {_tier_name(gib)} tier.\n'
        f'Quantizers installed: {", ".join(quantizers) if quantizers else "none"}.\n'
        'Write the flags for this tier. Each flag is its own line. '
        'Do not write a total_memory check. '
        'An invocation that leaves those flags off does not fit this GPU.\n'
        f'{plan}'
    )


def system_message(version: str, link_tools: bool = False, machine: str = '',
                   check_tool: bool = False) -> str:
    text = SYSTEM_PROMPT.format(shebang=SHEBANG, version=version)
    if check_tool:
        text += '\n' + CHECK_TOOL_SYSTEM
    if link_tools:
        text += '\n' + LINK_TOOLS_SYSTEM
    if machine:
        text += '\n\n' + machine
    return text


def extract_config(reply: str, version: str) -> str:
    """
    Pull the config out of a model reply and make sure it starts with the shebang lines.
    """
    lines = reply.strip('\n').splitlines()
    # Everything from the first fence to the last, because replies sometimes nest one fence inside another.
    fences = [i for i, line in enumerate(lines) if _FENCE.match(line)]
    if fences:
        lines = lines[fences[0] + 1:fences[-1] if len(fences) > 1 else None]
        lines = [line for line in lines if not _FENCE.match(line)]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and lines[0].startswith('#!'):
        lines.pop(0)
    while lines and not lines[0].strip():
        lines.pop(0)
    return lift_comments_between_options(
        '\n'.join([SHEBANG, f'#! dgenerate {version}', ''] + lines).rstrip() + '\n')


def lift_comments_between_options(config: str) -> str:
    """
    Move a ``#`` comment that sits inside an invocation to just above its model path.

    A comment between options ends the invocation. Small models keep writing them
    there, and asking those models to move the line does not stick.
    """
    output: list[str] = []
    in_invocation = False
    model_index: int | None = None
    gap: list[str] = []

    def comments_were_between_options() -> None:
        nonlocal gap, model_index
        if gap and model_index is not None:
            for comment in reversed(gap):
                output.insert(model_index, comment)
            model_index += len(gap)
        gap = []

    def comments_stay() -> None:
        nonlocal gap
        output.extend(gap)
        gap = []

    def end_invocation() -> None:
        nonlocal in_invocation, model_index
        comments_stay()
        in_invocation = False
        model_index = None

    for raw in config.splitlines():
        stripped = raw.strip()
        if not stripped:
            end_invocation()
            output.append(raw)
            continue
        if stripped.startswith('#'):
            if in_invocation:
                gap.append(raw)
            else:
                output.append(raw)
            continue
        if stripped.startswith(('\\', '{%', '{{', '{#')):
            end_invocation()
            output.append(raw)
            continue
        if stripped.startswith('-'):
            comments_were_between_options()
            output.append(raw)
            continue
        end_invocation()
        model_index = len(output)
        output.append(raw)
        in_invocation = True
    end_invocation()
    text = '\n'.join(output)
    if config.endswith('\n'):
        text += '\n'
    return text


def unknown_options(config: str, known: list[str]) -> list[tuple[str, list[str]]]:
    """
    Option lines whose option is not a dgenerate option, with close matches.
    """
    known_set = set(known)
    result = []
    in_directive = False
    for line in config.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(('#', '{%', '{#')):
            continue
        match = _OPTION_LINE.match(line)
        if match is None:
            # Options continuing a \directive line belong to the directive, which the full check validates.
            in_directive = stripped.startswith('\\')
            continue
        option = match.group(1)
        if in_directive:
            continue
        if option not in known_set and option not in (o for o, _ in result):
            result.append((option, difflib.get_close_matches(option, known, n=3, cutoff=0.6)))
    return result


def reply_has_config(reply: str) -> bool:
    """
    Whether a reply contains a config rather than an explanation.

    A repair that only says it cannot see the script must not replace the draft.
    The check would parse that prose, and the next repair would try to fix the
    essay instead of the invocation.
    """
    if _FENCE.search(reply or ''):
        return True
    for line in (reply or '').splitlines():
        if _OPTION_LINE.match(line):
            return True
        if re.match(r'^[\w.-]+/[\w.-]+$', line.strip()):
            return True
    return False


def take_draft(previous: str | None, reply: str, version: str) -> tuple[str, bool]:
    """
    Use ``reply`` as the next draft when it contains a config.

    Returns the text to keep and whether it came from this reply. A prose
    repair leaves the previous draft in place.
    """
    extracted = extract_config(reply, version)
    if reply_has_config(reply) or not (previous or '').strip():
        return extracted, True
    return previous, False


def repair_message(problems: list[str], suggested: list[str], index: _index.Index,
                   config: str = '') -> str:
    references = []
    for option in suggested:
        chunk = index.argument(option)
        if chunk is not None:
            references.append(_section(chunk, MAX_ARGUMENT_CHARS))
    reference_text = ('Help for options that may be what you meant:\n\n' + '\n\n'.join(references) + '\n\n') \
        if references else ''
    script = ''
    if config.strip():
        # The retry after a context overflow keeps only this message, so the
        # rejected script has to be in it. The conversation that held the draft
        # is gone by then.
        script = 'The rejected config:\n\n```dgen\n' + config.strip() + '\n```\n\n'
    return REPAIR_PROMPT.format(
        problems='\n'.join(f'- {p}' for p in problems),
        config=script,
        references=reference_text)
