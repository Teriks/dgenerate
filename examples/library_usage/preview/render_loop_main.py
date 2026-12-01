import os

import dgenerate
from dgenerate import Prompt, RenderLoop, RenderLoopConfig
from dgenerate.pipelinewrapper import preview_context

# Two ways to preview a RenderLoop.
#
# config.preview is the same value as --preview. The loop opens the
# built-in window before the model loads and keeps it for the whole run.
#
# The second run leaves config.preview unset and pushes a callback with
# preview_context. The loop delivers previews to whichever callback was
# pushed most recently, so the window from config.preview would take
# them if that option stayed set. callback_main.py is this callback
# around a PipelineWrapper call. PipelineWrapper has no preview option.

device, _ = dgenerate.arguments.parse_device()

if device is None:
    device = dgenerate.default_device()

config = RenderLoopConfig()
config.model_path = 'sd2-community/stable-diffusion-2'
config.model_type = dgenerate.ModelType.SD
config.inference_steps = [20]
config.guidance_scales = [5]
config.prompts = [Prompt.parse('an astronaut walking on the moon; artwork')]
config.device = device
config.preview = 1

render_loop = RenderLoop(config=config, disable_writes=True)
render_loop.run()

config.preview = None
os.makedirs('previews', exist_ok=True)


def on_preview(preview):
    where = f'{preview.step}'
    if preview.total_steps:
        where += f'/{preview.total_steps}'
    print(
        f'{preview.pipeline} step {where}'
        + (' final' if preview.final else ''))
    preview.image.save(f'previews/renderloop_step{preview.step:02d}.png')


with preview_context(on_preview, interval=1):
    render_loop.run()
