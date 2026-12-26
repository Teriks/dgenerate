__version__ = "0.0.9"

import importlib

# Detectors are imported on first use so importing the package does not
# load every preprocessor or set process-wide environment flags.
_EXPORTS = {
    'AnylineDetector': '.anyline',
    'CannyDetector': '.canny',
    'DWposeDetector': '.dwpose',
    'HEDdetector': '.hed',
    'LeresDetector': '.leres',
    'LineartDetector': '.lineart',
    'LineartAnimeDetector': '.lineart_anime',
    'LineartStandardDetector': '.lineart_standard',
    'MediapipeFaceDetector': '.mediapipe_face',
    'MidasDetector': '.midas',
    'MLSDdetector': '.mlsd',
    'NormalBaeDetector': '.normalbae',
    'OpenposeDetector': '.open_pose',
    'PidiNetDetector': '.pidi',
    'SamDetector': '.segment_anything',
    'ContentShuffleDetector': '.shuffle',
    'TEEDdetector': '.teed',
    'ZoeDetector': '.zoe',
}


def __getattr__(name):
    module_name = _EXPORTS.get(name)
    if module_name is not None:
        module = importlib.import_module(module_name, __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    try:
        # Submodules such as ``leres`` are reached as attributes after
        # ``import dgenerate.extras.controlnet_aux as cna``.
        module = importlib.import_module(f'.{name}', __name__)
    except ModuleNotFoundError as error:
        missing = error.name or ''
        submodule = f'{__name__}.{name}'
        if missing not in {name, submodule}:
            raise
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}') from None
    globals()[name] = module
    return module


def __dir__():
    return sorted(list(globals()) + list(_EXPORTS))
