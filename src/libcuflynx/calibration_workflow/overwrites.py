'''
Which steps of a workflow replace a value an earlier step gives, and which steps on one serial
path run with different values of one parameter, known before anything runs.

Two steps are on one serial path when one takes from the other, directly or through other steps
(``Workflow.ancestors``); steps that do not are parallel, and may differ. Parameters are named as
the target's model names them (``p_mod__A``), with ``label`` as its parameters file writes them
(``A/p``).

- A step **gives** a parameter it calibrates, sets or combines (``spec.VALUE_KINDS``). A later
  step that gives it too replaces it when it takes from the first step, or, between set steps
  that do not take from each other, when it is later in run order (:func:`overwrites`).
- A step **uses** every value of its model it is not given (``fixed_from``, ``result_from``)
  and does not vary itself, as its model's files set it; a set step uses the values it sets; a
  calibration uses the values it fits, known once it has run. :func:`value_differences` lists
  the parameters two steps on one serial path use with different values, where neither the
  later step nor one between them gives the parameter: two known values that differ, or a
  value an earlier step calibrates that a later one runs with its model's own value of.
'''
import warnings

import numpy as np

from libcuflynx.calibration_workflow import naming, spec
from libcuflynx.utilities.parameter_names import SEPARATOR, flat_name, split_path_name

#: what a step uses for a parameter it calibrates or combines: known once it has run
FITTED = 'fitted'


def _row_parameter(model, name):
    '''``(vessel, param)`` in a step's model of a row ``name`` its parameters file writes.'''
    if SEPARATOR not in name:
        vessel = naming.STEP_VESSEL if model.kind == 'library' else naming.GLOBAL_VESSEL
        return vessel, name
    path, param = split_path_name(name)
    if not path:
        return naming.GLOBAL_VESSEL, param
    if model.kind == 'library':
        return flat_name((naming.STEP_VESSEL,) + tuple(path)), param
    return flat_name(path), param


def _named(rs, vessel, param):
    '''``(target model name, label)`` of a parameter of step ``rs``'s model, or None when the
    target has no such parameter.'''
    from libcuflynx.calibration_workflow.resolve import CalibratedParameter
    p = CalibratedParameter(vessel, param)
    try:
        return rs.target_model_name(p), rs.target_parameterisation_name(p)
    except (ValueError, KeyError):
        return None


class _Plan:
    '''What each step gives and uses, in target names.'''

    def __init__(self, resolved):
        self.resolved = resolved
        self.workflow = workflow = resolved.workflow
        self.order = [s.id for s in workflow.topological_order()]
        self.ancestors = workflow.ancestors()
        self.labels = {}
        self.gives = {}     # {step id: [target names]}
        own = {}            # {step id: {target name: step model name}}, what it varies
        for step in workflow.topological_order():
            rs = resolved.steps[step.id]
            mine = {}
            if not workflow.chosen_at_run(step):
                for p in rs.parameters:
                    named = _named(rs, p.vessel, p.param)
                    if named:
                        self.labels[named[0]] = named[1]
                        mine[named[0]] = p.model_name
            own[step.id] = mine
            if step.kind in spec.VALUE_KINDS:
                self.gives[step.id] = list(mine)
        self.own = own
        self.received = self._received()

    def _received(self):
        '''``{step id: target names it is given}`` through fixed_from and result_from (a plain
        id passes on what that step was given too).'''
        passes, out = {}, {}
        for step in self.workflow.topological_order():
            given = set()
            for source in step.fixed_from + ([step.result_from] if step.result_from else []):
                if source in step.fixed_parameters:
                    subset = step.fixed_parameters[source]
                    given |= {n for n, m in self.own[source].items() if m in subset}
                else:
                    given |= passes.get(source, set())
            out[step.id] = given
            passes[step.id] = given | set(self.gives.get(step.id, ()))
        return out

    def uses(self, library_inputs):
        '''``{step id: {target name: value or FITTED}}``.'''
        from libcuflynx.calibration_workflow.runner import _target_values
        out = {}
        for step in self.workflow.topological_order():
            rs = self.resolved.steps[step.id]
            used = {}
            if step.kind == 'set':
                for entry, p in zip(step.set_values, rs.parameters):
                    named = _named(rs, p.vessel, p.param)
                    if named and 'value' in entry:
                        used[named[0]] = float(entry['value'])
            elif step.kind in ('calibration', 'combine', 'shared_fit'):
                used = {name: FITTED for name in self.gives.get(step.id, ())}
            if step.model is not None and not step.on_target:
                varied = set() if step.kind in spec.SWEEP_KINDS else set(self.own[step.id])
                skip = varied | self.received[step.id] | set(used)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')     # the plan reports unreadable files
                    rows = _target_values(rs.model, [], library_inputs)
                for row in rows:
                    if not isinstance(row['value'], float):
                        continue
                    try:
                        named = _named(rs, *_row_parameter(rs.model, row['name']))
                    except ValueError:
                        continue
                    if named and named[0] not in skip:
                        self.labels.setdefault(*named)
                        used[named[0]] = row['value']
            out[step.id] = used
        return out

    def on_one_path(self, first, later):
        return first in self.ancestors[later]


def overwrites(resolved):
    '''``{step id: [{name, label, by: [step ids]}]}``: for each step that gives a parameter, the
    later steps whose value replaces it (see the module), in run order. Steps none replaces are
    left out.'''
    plan = _Plan(resolved)
    workflow = plan.workflow
    out = {}
    for i, sid in enumerate(plan.order):
        step = workflow.step(sid)
        for name in plan.gives.get(sid, ()):
            by = []
            for later in plan.order[i + 1:]:
                if name not in plan.gives.get(later, ()):
                    continue
                other = workflow.step(later)
                unrelated_sets = (step.kind == other.kind == 'set'
                                  and not plan.on_one_path(later, sid))
                if plan.on_one_path(sid, later) or unrelated_sets:
                    by.append(later)
            if by:
                out.setdefault(sid, []).append(
                    {'name': name, 'label': plan.labels.get(name, name), 'by': by})
    return out


def value_differences(resolved, library_inputs):
    '''``[{name, label, steps: [{step, value}, {step, value}]}]``: the parameters two steps on
    one serial path use with different values (see the module), the earlier step first; a
    ``value`` of None is one the step calibrates.'''
    plan = _Plan(resolved)
    uses = plan.uses(library_inputs)
    out = []
    for i, first in enumerate(plan.order):
        for later in plan.order[i + 1:]:
            if not plan.on_one_path(first, later):
                continue
            for name in sorted(set(uses[first]) & set(uses[later])):
                if any(name in plan.gives.get(s, ()) for s in plan.order[i + 1:]
                       if s == later or plan.on_one_path(first, s) and plan.on_one_path(s, later)):
                    continue        # replaced on purpose: an overwrite (:func:`overwrites`)
                a, b = uses[first][name], uses[later][name]
                if a == FITTED or not np.isclose(a, b, rtol=1e-12, atol=0.0):
                    out.append({'name': name, 'label': plan.labels.get(name, name),
                                'steps': [{'step': first, 'value': None if a == FITTED else a},
                                          {'step': later, 'value': b}]})
    return out


def value_differences_problem(workflow_name, differences):
    '''The warning naming ``differences`` (:func:`value_differences`), or None.'''
    if not differences:
        return None

    def said(entry):
        value = 'calibrated' if entry['value'] is None else f'{entry["value"]:g}'
        return f'{value} in "{entry["step"]}"'

    lines = '; '.join(f'"{d["label"]}" {said(d["steps"][0])}, {said(d["steps"][1])}'
                      for d in differences)
    return (f'calibration workflow "{workflow_name}": steps that take from one another use '
            f'different values of {len(differences)} parameter(s): {lines}. Pass the value on '
            f'("fixed_from"), or give both models the same value.')
