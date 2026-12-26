import os
import sys

import dgenerate.arguments
from dgenerate import \
    RenderLoop, \
    RenderLoopConfig, \
    VideoGeneratedEvent, \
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

# MiniMax-H3 text to video and audio. 30 steps include the terminal sigma.

config.model_path = 'MiniMaxAI/MiniMax-H3'
config.model_type = ModelType.MINIMAX_H3

config.dtype = DataType.BFLOAT16
config.inference_steps = [30]
config.video_fps = [24]
config.video_lengths = [5]
config.animation_format = 'mp4'
config.output_size = (1344, 768)

config.prompts = [Prompt.parse('A red fox trotting through a snowy pine forest, snow crunching underfoot')]

config.device = device

config.model_sequential_offload = True


render_loop = RenderLoop(
    config=config,
    disable_writes=True  # the clip stays in memory; write() muxes it
)

for event in render_loop.events():
    if isinstance(event, VideoGeneratedEvent):
        print('Filename:', event.suggested_filename)
        print('Seed:', event.diffusion_args.seed)
        print('Prompt:', event.diffusion_args.prompt)
        print('Reproduce With Command:', event.command_string)
        print(f'Reproduce With Config:\n{event.config_string}')
        event.write(event.suggested_filename)
