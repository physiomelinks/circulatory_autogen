'''A python derivation for tests/test_python_derivations_runtime.py: the terminal capacitance
from the unstressed volume and a pressure in mmHg, scaled by a fixed share k.'''


def capacitance(inputs, units):
    assert units['P'] == 'mmHg' and units['k'] == 'dimensionless'
    return {'C': inputs['k'] * inputs['q'] / (inputs['P'] * 133.32)}
