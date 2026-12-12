'''A python derivation for tests/test_python_derivations_runtime.py: the terminal capacitance
from the unstressed volume and a pressure in mmHg, scaled by a fixed share k.'''


def capacitance(inputs, units):
    assert units['P'] == 'mmHg' and units['k'] == 'dimensionless'
    return {'C': inputs['k'] * inputs['q'] / (inputs['P'] * 133.32)}


#: one entry per call of capacitance_from_trace, for the test to count
CALLS = []


def capacitance_from_trace(inputs, units):
    '''As capacitance, with P the mean of the series input P_trace (mmHg).'''
    trace = inputs['P_trace']
    assert units['P_trace'] == 'mmHg'
    assert not trace['value'].flags.writeable
    CALLS.append(trace['t'].tolist())
    return {'C': inputs['k'] * inputs['q'] / (trace['value'].mean() * 133.32)}


def capacitance_and_resistance(inputs, units):
    '''As capacitance, and R the resistance that gives the pressure P at the flow q / 1 s.'''
    return {**capacitance(inputs, units), 'R': inputs['P'] * 133.32 / inputs['q']}
