'''One toy model with the same derivation three ways a test can compare: ``x' = u - x/tau``,
``x(0) = x_init``, with ``tau = k q`` a CellML component coupled to the cell (``coupled=True``),
or a python derivation of a cell whose own ``tau`` is stored as 2. A python derivation should
give what the coupled component does.'''

import json
import os

import numpy as np

MATHML = 'xmlns="http://www.w3.org/1998/Math/MathML"'
DIMENSIONLESS = 'dimensionless'

#: name for the test id: (solver, model_type, solver_info)
BACKENDS = {
    'myokit': ('CVODE_myokit', 'cellml', {'MaximumStep': 0.01, 'MaximumNumberOfSteps': 5000,
                                          'rtol': 1e-9, 'atol': 1e-9}),
    'solve_ivp': ('solve_ivp', 'python', {'method': 'BDF', 'rtol': 1e-9, 'atol': 1e-9,
                                          'max_step_size': 0.05}),
    'casadi': ('casadi_integrator', 'casadi_python', {'method': 'cvodes', 'rtol': 1e-9,
                                                      'atol': 1e-9, 'max_step_size': 0.05}),
    'aadc': ('aadc_semi_implicit', 'aadc_python', {'method': 'bdf_newton'}),
}
#: the batched C solvers, for the tests that name them
BATCHED = {'cvodes_batched': ('CVODES_batched_c', 'cellml', {'rtol': 1e-9, 'atol': 1e-9}),
           'be_batched': ('BE_batched_c', 'cellml', {})}
#: every solver the toy runs on; libOpenCOR takes no python derivations (#1043)
SOLVERS = {**BACKENDS, **BATCHED,
           'libopencor': ('CVODE_libopencor', 'cellml', {'MaximumStep': 0.01})}


def _variable(name, initial=None, public=False):
    return (f'<variable name="{name}" units="{DIMENSIONLESS}"'
            + ('' if initial is None else f' initial_value="{initial}"')
            + (' interface="public"' if public else '') + '/>')


def _equation(left, right):
    return f'<math {MATHML}><apply><eq/>{left}{right}</apply></math>'


def _connection(one, two, *pairs):
    '''``pairs``: (the name in ``one``, the name in ``two``) of each connected variable.'''
    maps = ''.join(f'<map_variables variable_1="{a}" variable_2="{b}"/>' for a, b in pairs)
    return f'<connection component_1="{one}" component_2="{two}">{maps}</connection>'


def toy_model(folder, backend, coupled, hoisted=False, stored_tau=2.0):
    '''Write the toy model for ``backend`` in ``folder``; its path. ``stored_tau``: the cell's
    stored ``tau`` when a python derivation sets it. ``hoisted`` (not coupled):
    the parameters' values are in one component, as ``parameters/k_drv``, ``parameters/q_drv``
    and ``parameters/tau_cell``, connected to ``drv`` and ``cell``, as a generated model has
    them.'''
    def rate(state):
        return f'<apply><diff/><bvar><ci>t</ci></bvar><ci>{state}</ci></apply>'
    product = '<apply><times/><ci>k</ci><ci>q</ci></apply>'
    cell = (_variable('t', public=True) + _variable('u', 1) + _variable('x_init', 1)
            + _variable('x', 'x_init')
            + _variable('tau', None if coupled or hoisted else stored_tau, public=True)
            + _equation(rate('x'), '<apply><minus/><ci>u</ci><apply><divide/><ci>x</ci>'
                                   '<ci>tau</ci></apply></apply>'))
    # without the coupling a state of its own keeps k and q constants of the model
    drv = (_variable('k', None if hoisted else 1, public=hoisted)
           + _variable('q', None if hoisted else 2, public=hoisted)) + (
        _variable('tau', public=True) + _equation('<ci>tau</ci>', product) if coupled else
        _variable('t', public=True) + _variable('unused', 0) + _equation(rate('unused'), product))
    connections = _connection('environment', 'cell', ('t', 't')) + (
        _connection('drv', 'cell', ('tau', 'tau')) if coupled else
        _connection('environment', 'drv', ('t', 't')))
    parameters = ''
    if hoisted:
        parameters = '<component name="parameters">' + ''.join(
            _variable(name, value, public=True)
            for name, value in (('k_drv', 1), ('q_drv', 2), ('tau_cell', stored_tau))
        ) + '</component>'
        connections += _connection('parameters', 'cell', ('tau_cell', 'tau')) + _connection(
            'parameters', 'drv', ('k_drv', 'k'), ('q_drv', 'q'))
    path = os.path.join(str(folder), 'toy.cellml')
    with open(path, 'w') as f:
        f.write('<?xml version="1.0"?><model xmlns="http://www.cellml.org/cellml/2.0#" '
                f'name="toy"><component name="environment">{_variable("t", public=True)}'
                f'</component><component name="cell">{cell}</component>'
                f'<component name="drv">{drv}</component>{parameters}{connections}</model>')
    model_type = SOLVERS[backend][1]
    if model_type != 'cellml':
        from libcuflynx.generators.PythonGenerator import PythonGenerator
        path = PythonGenerator(path, output_dir=str(folder), module_name='toy',
                               casadi_compat=model_type == 'casadi_python',
                               aadc_compat=model_type == 'aadc_python').generate()
    if not coupled:
        with open(os.path.join(str(folder), 'f.py'), 'w') as f:
            f.write('def f(inputs, units):\n    return {"tau": inputs["k"] * inputs["q"]}\n')
        with open(os.path.splitext(path)[0] + '_python_derivations.json', 'w') as f:
            json.dump({'derivations': [{
                'name': 'tau_of_k', 'python': 'f.py:f', 'inputs': {'k': 'drv/k', 'q': 'drv/q'},
                'outputs': {'tau': 'cell/tau'},
                'units': dict.fromkeys(('k', 'q', 'tau'), DIMENSIONLESS)}]}, f)
    return path


def toy_param_id(*args, **kwargs):
    '''The calibration engine (``CVS0DParamID.param_id``) of :func:`toy_calibration`.'''
    return toy_calibration(*args, **kwargs).param_id


def toy_calibration(folder, backend, coupled, calibrated, sim_times=((1.0,),), do_ad=False,
                    hoisted=False, stored_tau=2.0, derived_series=None, extra_items=(),
                    operation_funcs_external_path=None, **protocol):
    '''The ``CVS0DParamID`` of the toy model: ``calibrated`` names its parameters, the mean of
    ``x`` over each sub-experiment is compared with 3 (std 0.5), and ``protocol`` adds to
    protocol_info; ``stored_tau`` as in :func:`toy_model`; ``derived_series`` and
    ``extra_items`` (data items) add to the obs_data.'''
    from libcuflynx.param_id.paramID import CVS0DParamID
    folder = os.path.join(str(folder), 'coupled' if coupled else 'python')
    os.makedirs(folder)
    solver, model_type, solver_info = SOLVERS[backend]
    items = [{'data_item_name': f'x_{e}_{s}', 'data_type': 'constant', 'operation': 'mean',
              'operands': ['cell/x'], 'unit': DIMENSIONLESS, 'weight': 1.0, 'value': 3.0,
              'std': 0.5, 'experiment_idx': e, 'subexperiment_idx': s,
              'plot_type': 'horizontal'}
             for e, times in enumerate(sim_times) for s in range(len(times))]
    documents = {
        'obs.json': {'protocol_info': {'pre_times': [0.0] * len(sim_times),
                                       'sim_times': [list(times) for times in sim_times],
                                       'params_to_change': {}, **protocol},
                     'data_items': items + list(extra_items),
                     **({'derived_series': derived_series} if derived_series else {})},
        'params.json': {'version': 1, 'params': [
            {'targets': [name], 'min': 0.01, 'max': 20.0, 'name_for_plotting': name}
            for name in calibrated]}}
    for name, document in documents.items():
        with open(os.path.join(folder, name), 'w') as f:
            json.dump(document, f)
    return CVS0DParamID(
        toy_model(folder, backend, coupled, hoisted, stored_tau), model_type, 'genetic_algorithm',
        False, 'toy',
        params_for_id_path=os.path.join(folder, 'params.json'),
        param_id_obs_path=os.path.join(folder, 'obs.json'), sim_time=2.0, pre_time=0.0,
        solver_info={'solver': solver, **solver_info}, dt=0.01, do_ad=do_ad, DEBUG=False,
        param_id_output_dir=folder, resources_dir=folder,
        operation_funcs_external_path=operation_funcs_external_path)


def costs(engine, *points):
    '''The cost at each of ``points``, one after the other on the same engine.'''
    return [float(np.ravel(engine.get_cost_from_params(np.asarray(p, dtype=float)))[0])
            for p in points]
