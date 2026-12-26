You can use run.py to run all the examples at once, or a specific folder, or a specific config file.

```bash

# Run every example
# Use python3 on linux

# See python run.py --help

python run.py

# Run every stable diffusion example

python run.py --paths stablediffusion

# Run every stable diffusion example, do not
# run examples that generate animations

python run.py --paths stablediffusion --skip animations


# Run the stablediffusion/basic example

python run.py --paths stablediffusion/basic


# Run the stablediffusion/animations/kitten-config.dgen configuration

python run.py --paths stablediffusion/animations/kitten-config.dgen


# globs are supported in a platform independent manner

python run.py --paths stablediffusion*


# Pass arguments to dgenerate, run all examples with debugging output

python run.py -v

# Passing arguments works for specific examples as well

python run.py --paths stablediffusion/basic -v
python run.py --paths stablediffusion/animations/kitten-config.dgen -v


# you can run library_usage examples but arguments
# will be ignored for them

python run.py --paths library_usage/stablediffusion


# skip anything with flux, deepfloyd, or animations
# in the file path name

python run.py --skip flux deepfloyd animations

```

## Checkpoint System

Use `--checkpoint <filename>` to save progress and resume interrupted runs.

```bash
# Start a run with checkpointing
python run.py --checkpoint my_run.json

# Resume the same run later
python run.py --checkpoint my_run.json

# Use with other options
python run.py --paths stablediffusion --checkpoint sd_examples.json
python run.py --paths stablediffusion --skip animations --checkpoint sd_no_anim.json -v
```


