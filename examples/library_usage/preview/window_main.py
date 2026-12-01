import dgenerate
from dgenerate.pipelinewrapper import preview_context, preview_window

# The built-in preview window.
#
# preview_window() returns one window for the process. open() shows it
# before the model loads, on top of other windows, and it stays on top
# for the run. Closing it stops further previews. The next run opens
# a new window.
#
# The window is a Preview callback, so it goes in preview_context like
# any other. callback_main.py is the callback itself.
#
# A video generation plays its latent frames in this window, up to 24
# of them. Colors stay false color until that model finishes an image
# and the latent-to-RGB fit is saved.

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

window = preview_window()
window.open()

# 4 refreshes every fourth scheduler step. The last step is still shown.
with preview_context(window, interval=4):
    result = wrapper(args)

result.image.save('sd-output.png')
