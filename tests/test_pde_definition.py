'''The 1D PDE definition (libcuflynx.pde): reading and checking a definition, and the reference
cases every discretiser and solver pair is verified on (their exact solutions are checked here).'''

import copy
import json
import os

import numpy as np
import pytest
import sympy as sp

from libcuflynx.errors import CAInputError
from libcuflynx.pde import load_pde_definition, parse_pde_definition
from libcuflynx.pde.definition import X, T
from libcuflynx.pde.verification import (boundary_residual, convergence_study, observed_orders,
                                         residual)

HERE = os.path.dirname(os.path.abspath(__file__))
PDE_DIR = os.path.join(HERE, 'test_inputs', 'resources', 'pde')
EXAMPLE = os.path.join(HERE, 'test_inputs', 'schema_examples', 'two_fibre_synapse_pde.json')


def _path(name):
    return os.path.join(PDE_DIR, name)


def _doc(name):
    with open(_path(name)) as f:
        return json.load(f)


def _symbols(pde, *names):
    return [pde.symbols[n] for n in names]


# --------------------------------------------------------------------------------------------
# reference cases: their exact solutions solve their definitions
# --------------------------------------------------------------------------------------------

def passive_cable_exact(pde):
    Cm, a, R_a, g_L, L, V0 = _symbols(pde, 'Cm', 'a', 'R_a', 'g_L', 'L', 'V0')
    rate = (g_L + a / (2 * R_a) * (sp.pi / L) ** 2) / Cm
    return ({'V': V0 * sp.cos(sp.pi * X / L) * sp.exp(-rate * T)},
            {'I_ion': g_L * pde.function('V')})


def nagumo_front_exact(pde):
    D, k, alpha, x0 = _symbols(pde, 'D', 'k', 'alpha', 'x0')
    V = pde.function('V')
    c, w = sp.sqrt(k * D / 2) * (1 - 2 * alpha), sp.sqrt(2 * D / k)
    return ({'V': 1 / (1 + sp.exp((X - x0 - c * T) / w))},
            {'I_ion': -k * V * (1 - V) * (V - alpha)})


REFERENCE_CASES = {'passive_cable_pde.json': passive_cable_exact,
                   'nagumo_front_pde.json': nagumo_front_exact}


@pytest.mark.parametrize('name', sorted(REFERENCE_CASES))
def test_a_reference_solution_solves_its_equations(name):
    pde = load_pde_definition(_path(name))
    exact, outputs = REFERENCE_CASES[name](pde)
    domain = pde.domains[0].name
    assert residual(pde, exact, domain, outputs) == {'V': 0}
    assert set(boundary_residual(pde, exact).values()) == {0}
    values = {pde.symbols[k]: v for k, v in pde.parameters.items()}
    assert sp.simplify((exact['V'].subs(T, 0) - pde.initial['V']).subs(values)) == 0


def test_a_wrong_solution_leaves_a_residual():
    pde = load_pde_definition(_path('passive_cable_pde.json'))
    exact, outputs = passive_cable_exact(pde)
    wrong = {'V': exact['V'] * sp.exp(-T)}
    assert residual(pde, wrong, 'cable', outputs)['V'] != 0


def test_observed_orders():
    h = np.array([0.1, 0.05, 0.025])
    np.testing.assert_allclose(observed_orders(h, 3 * h ** 2), [2, 2])
    errors, orders = convergence_study(lambda h: h, lambda h, u: u ** 4, h)
    np.testing.assert_allclose(errors, h ** 4)
    np.testing.assert_allclose(orders, [4, 4])


# --------------------------------------------------------------------------------------------
# what a definition reads as
# --------------------------------------------------------------------------------------------

def test_the_passive_cable_reads_as_sympy():
    pde = load_pde_definition(_path('passive_cable_pde.json'))
    V = pde.function('V')
    a, R_a, I_ion, Cm = _symbols(pde, 'a', 'R_a', 'I_ion', 'Cm')
    assert pde.fields == ['V'] and pde.max_x_order('V') == 2
    assert pde.time_coefficients['V'] == Cm
    assert sp.simplify(pde.rhs['V'] - (a / (2 * R_a) * sp.Derivative(V, (X, 2)) - I_ion)) == 0
    assert [(b.end, b.type) for b in pde.boundary_conditions] == [('start', 'neumann'),
                                                                   ('end', 'neumann')]
    (m,) = pde.membranes
    assert m.cellml == _path('passive_membrane.cellml') and m.outputs == {'I_ion': 'membrane/I_ion'}
    assert m.inputs['membrane/V'] == V
    assert pde.outputs[0].x == pde.symbols['L'] / 2


def test_the_example_reads_with_its_couplings_and_domain_parameters():
    pde = load_pde_definition(EXAMPLE)
    assert pde.domain_parameters('pre')['a'] == pytest.approx(0.92e-4)
    assert pde.domain_parameters('branch')['a'] == pytest.approx(1.2e-4)
    assert pde.interfaces == [[('post', 'end'), ('branch', 'start')]]
    assert pde.initial['V'] == 'steady_state'
    (coupling,) = pde.couplings
    assert (coupling.source_domain, coupling.delay) == ('pre', pde.symbols['d_rel'])
    assert coupling.targets[0].stop == pde.symbols['SYN_LEN']
    assert coupling.targets[0].start == 0
    (stim,) = pde.local_terms
    assert stim.regions[0].stop == pde.symbols['STIM_LEN']
    assert stim.regions[0].domain == 'pre'
    assert pde.membrane_on('branch').name == 'leak'


def test_names_sympy_knows_stay_the_files_own():
    doc = _doc('nagumo_front_pde.json')
    doc['parameters'] += [{'name': 'S', 'value': 2.0}, {'name': 'E', 'value': 3.0}]
    doc['equations'][0]['rhs'] = 'D*Derivative(V, x, 2) - I_ion + S*E'
    pde = parse_pde_definition(doc, _path('nagumo_front_pde.json'))
    assert {s.name for s in pde.rhs['V'].free_symbols} >= {'S', 'E'}
    assert not pde.rhs['V'].has(sp.E)


# --------------------------------------------------------------------------------------------
# what it refuses
# --------------------------------------------------------------------------------------------

def _refused(edit, message, name='passive_cable_pde.json'):
    doc = copy.deepcopy(_doc(name))
    edit(doc)
    with pytest.raises(CAInputError, match=message):
        parse_pde_definition(doc, _path(name))


def _set(path, value):
    def edit(doc):
        node = doc
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
    return edit


@pytest.mark.parametrize('edit, message', [
    (_set(('equations', 0, 'rhs'), 'a*Derivative(V, x, 2) - g_X'), 'g_X, which is not defined'),
    (_set(('equations', 0, 'rhs'), 'gamma(V)'), 'calls gamma'),
    (_set(('equations', 0, 'rhs'), 'Derivative(V, x, 2) +'), 'is not an expression'),
    (_set(('equations', 0, 'lhs'), 'Cm*V'), 'must be a coefficient'),
    (_set(('equations', 0, 'lhs'), 'V*Derivative(V, t)'), 'must be a coefficient'),
    (_set(('equations', 0, 'rhs'), 'Derivative(V, t)'), 'time derivative on its rhs'),
    (_set(('equations', 0, 'rhs'), 'Derivative(V, x, 3)'), 'order 3'),
    (_set(('equations', 0, 'rhs'), 'Derivative(I_ion, x)'), 'only fields may be differentiated'),
    (_set(('equations', 0, 'field'), 'W'), "field 'W'"),
    (_set(('fields', 0, 'initial'), 'V0*t'), 't, which cannot be used here'),
    (_set(('domains', 0, 'length'), 'x'), 'x, which cannot be used here'),
    (_set(('domains', 0, 'parameters'), {'b': 1}), "'b', which is not a parameter"),
    (lambda d: d['boundary_conditions'].pop(), 'the end of domain .cable. needs a boundary'),
    (lambda d: d['boundary_conditions'].append(d['boundary_conditions'][0]), 'more than once'),
    (_set(('boundary_conditions', 0, 'domain'), 'axon'), "domain 'axon'"),
    (_set(('boundary_conditions', 0, 'value'), 'V'), 'V, which cannot be used here'),
    (lambda d: d['parameters'].append({'name': 'V', 'value': 1}), "name 'V' is defined more"),
    (lambda d: d['membranes'].append(dict(d['membranes'][0], name='other')), 'has two membranes'),
    (_set(('membranes', 0, 'outputs'), {'I_ion': 'membrane/I_K'}), 'membrane/I_K not in'),
    (_set(('membranes', 0, 'cellml'), 'missing.cellml'), 'does not exist'),
    (_set(('membranes', 0, 'domains'), ['axon']), "domain 'axon'"),
    (lambda d: d.pop('membranes'), 'I_ion, which is not defined'),
    (_set(('outputs', 0, 'point', 'domain'), 'axon'), "domain 'axon'"),
    (_set(('pde_definition_version',), 2), 'problem'),
])
def test_a_malformed_definition_is_refused(edit, message):
    _refused(edit, message)


def test_an_equation_using_a_membrane_output_needs_a_membrane_on_every_domain():
    def edit(doc):
        doc['domains'].append({'name': 'bare', 'length': 'L'})
        doc['boundary_conditions'] += [
            {'domain': 'bare', 'end': e, 'field': 'V', 'type': 'neumann', 'value': 0}
            for e in ('start', 'end')]
    _refused(edit, "I_ion on domain 'bare', but no membrane there")


def test_an_interface_end_takes_no_boundary_condition():
    def edit(doc):
        doc['domains'].append({'name': 'b', 'length': 'L'})
        doc['membranes'][0]['domains'].append('b')
        doc['interfaces'] = [{'ends': [{'domain': 'cable', 'end': 'end'},
                                       {'domain': 'b', 'end': 'start'}]}]
    _refused(edit, 'an interface sets the conditions there')

    def joined_twice(doc):
        edit(doc)
        doc['boundary_conditions'].pop()
        doc['interfaces'].append(doc['interfaces'][0])
    _refused(joined_twice, 'more than one interface')


def test_a_missing_or_broken_file_is_refused(tmp_path):
    with pytest.raises(CAInputError, match='does not exist'):
        load_pde_definition(str(tmp_path / 'none_pde.json'))
    bad = tmp_path / 'bad_pde.json'
    bad.write_text('{')
    with pytest.raises(CAInputError, match='is not JSON'):
        load_pde_definition(str(bad))
