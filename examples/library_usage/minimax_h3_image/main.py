import os
import sys

import dgenerate.arguments
from dgenerate import \
    RenderLoop, \
    RenderLoopConfig, \
    ImageGeneratedEvent, \
    Prompt, \
    ModelType, \
    DataType

if not os.environ.get('HF_TOKEN'):
    print('Set HF_TOKEN environmental variable to run this example.')
    sys.exit(0)

device, _ = dgenerate.arguments.parse_device()

if device is None:
    device = dgenerate.default_device()

config = RenderLoopConfig()

# MiniMax-H3-Image. Distilled 6-step schedule. Omit guidance, steps, and scheduler.

config.model_path = 'MiniMaxAI/MiniMax-H3-Image'
config.model_type = ModelType.MINIMAX_H3_IMAGE

config.dtype = DataType.BFLOAT16
config.output_size = (2048, 2048)

config.prompts = [Prompt.parse('A red fox standing in a snowy pine forest at sunrise, sharp detail')]

config.device = device

config.model_sequential_offload = True


render_loop = RenderLoop(
    config=config,
    disable_writes=True  # disables all writes to disk
)

for event in render_loop.events():
    if isinstance(event, ImageGeneratedEvent):
        print('Filename:', event.suggested_filename)
        print('Seed:', event.diffusion_args.seed)
        print('Prompt:', event.diffusion_args.prompt)
        print('Reproduce With Command:', event.command_string)
        print(f'Reproduce With Config:\n{event.config_string}')
        event.image.save(event.suggested_filename)
