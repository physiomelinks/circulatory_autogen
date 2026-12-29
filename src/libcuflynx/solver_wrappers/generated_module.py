"""Load the Python module PythonGenerator writes for a python, casadi_python or aadc_python model."""
import importlib.util
import os

from libcuflynx.errors import CAInputError


def load_generated_model(model_path):
    """Import the generated model at ``model_path`` and return the module.

    Raises CAInputError naming the path when it is not an existing .py file, such as the
    CellML the model is generated from.
    """
    if not (str(model_path).endswith('.py') and os.path.isfile(model_path)):
        raise CAInputError(
            f'The Python model {model_path!r} is not a .py file that exists. A python, '
            'casadi_python or aadc_python model_type runs the module PythonGenerator writes '
            'from the CellML; generate it and give its path.')
    spec = importlib.util.spec_from_file_location("generated_model", model_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
