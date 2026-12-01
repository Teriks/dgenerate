import os

import dgenerate
from dgenerate.pipelinewrapper import preview_context

# Receive a live preview of each scheduler step.
#
# PipelineWrapper does not take a callback. preview_context pushes one
# for the with block, and the pipeline reads whichever callback was
# pushed most recently when it reaches scheduler.step. The callback
# runs on the generation thread, so work done here holds up that step.
#
# window_main.py opens the built-in preview window around a PipelineWrapper call.
# render_loop_main.py opens the window with RenderLoopConfig.preview,
# then runs the loop again inside preview_context.
#
# push_preview and pop_preview are the same push and pop when a with
# block does not fit:
#
#     from dgenerate.pipelinewrapper import pop_preview, push_preview
#     token = push_preview(on_preview, interval=1)
#     try:
#         result = wrapper(args)
#     finally:
#         pop_preview(token)

device, _ = dgenerate.arguments.parse_device()

if device is None:
    device = dgenerate.default_device()

wrapper = dgenerate.PipelineWrapper(
    model_path='sd2-community/stable-diffusion-2',
    model_type=dgenerate.ModelType.SD,
    device=device
)

args = dgenerate.GenerationArguments()
args.prompt = dgenerate.Prompt.parse('an astronaut walking on the moon; artwork')
args.inference_steps = 20
args.guidance_scale = 5

os.makedirs('previews', exist_ok=True)

# Each wrapper() call is its own sequence. step starts at 1 again,
# and preview.final is true for the last step of that call. Count
# those to tell the calls apart. A refiner or a Stable Cascade
# decoder inside one wrapper() call is a second sequence, and
# preview.pipeline names that pipeline class.
call = {'n': 1}


def on_preview(preview):
    # preview.image is an RGB PIL image, the middle frame of preview.frames.
    # A video latent fills frames with up to 24 images and plays them in
    # the built-in window. An image model has one frame.
    #
    # preview.calibrated is true once a latent-to-RGB fit has been saved
    # for this latent space. The first finished image of a new latent
    # space is what gets fitted. Until then the preview is false color.
    where = f'{preview.step}'
    if preview.total_steps:
        where += f'/{preview.total_steps}'
    print(
        f'call {call["n"]} {preview.pipeline} step {where}'
        f' frames={len(preview.frames)}'
        + (' calibrated' if preview.calibrated else ' false color')
        + (' final' if preview.final else ''))
    preview.image.save(f'previews/call{call["n"]}_step{preview.step:02d}.png')
    if preview.final:
        call['n'] += 1


# interval is how many scheduler steps pass between previews.
# 1 delivers every step. The last step of each call is always delivered.
with preview_context(on_preview, interval=1):
    result = wrapper(args)
    # A second wrapper() call here starts call 2 on the same callback.
    # The window in window_main.py stays open and replaces the picture.

result.image.save('sd-output.png')
