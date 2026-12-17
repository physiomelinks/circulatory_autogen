'''The parameter vector of a shared fit step (``spec.py``): its parts' params_for_id entries, with the
entries the step ties, or that set one target value, in one slot.'''
from dataclasses import dataclass, field

import numpy as np

from libcuflynx.calibration_workflow.spec import WorkflowError


@dataclass
class Entry:
    '''One params_for_id entry of a part: the target names of the values it sets (every name
    a tie may use for each), its bounds and where it starts (its value in the part's model).'''
    part: str
    label: str
    names: list                     # [{names of one value}] per value it sets
    min: float
    max: float
    start: float


@dataclass
class SharedFitVector:
    slots: list                     # [[slot of each entry] per part]
    entries: list = field(default_factory=list)    # [[Entry] per slot]
    mins: np.ndarray = None
    maxs: np.ndarray = None
    starts: np.ndarray = None

    @property
    def tied(self):
        '''The slots of more than one entry.'''
        return [i for i, entries in enumerate(self.entries) if len(entries) > 1]


def shared_fit_vector(parts, tie, where):
    '''The shared fit vector of ``parts`` (``[[Entry] per part]``, each part's entries in its
    params_for_id order): one slot per group of entries a group of ``tie`` (target names) joins,
    or that set the same target value. A slot is bounded by the intersection of its entries'
    bounds and starts at the mean of their starts, within those bounds.'''
    flat = [entry for entries in parts for entry in entries]
    parent = list(range(len(flat)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        parent[root(i)] = root(j)

    by_name = {}
    for i, entry in enumerate(flat):
        for names in entry.names:
            for name in names:
                by_name.setdefault(name, []).append(i)
    group_of = {name: g for g, group in enumerate(tie) for name in group}
    first_in_group = {}
    for name, ids in by_name.items():
        for i in ids[1:]:
            join(i, ids[0])
        if name in group_of:
            first = first_in_group.setdefault(group_of[name], ids[0])
            join(ids[0], first)
    unknown = sorted(name for name in group_of if name not in by_name)
    if unknown:
        raise WorkflowError(f'{where} ties {unknown}, which none of its parts calibrates; name '
                            f'each as the target names it ("vessel/param").')

    slot_of, entries = {}, []
    for i in range(len(flat)):
        slot = slot_of.setdefault(root(i), len(slot_of))
        if slot == len(entries):
            entries.append([])
        entries[slot].append(flat[i])
    mins, maxs, starts = [], [], []
    for slot_entries in entries:
        low = max(e.min for e in slot_entries)
        high = min(e.max for e in slot_entries)
        if low >= high:
            labels = [f'{e.part}: {e.label} [{e.min}, {e.max}]' for e in slot_entries]
            raise WorkflowError(f'{where} ties entries whose bounds do not overlap: {labels}.')
        mins.append(low)
        maxs.append(high)
        starts.append(float(np.clip(np.mean([e.start for e in slot_entries]), low, high)))
    slots, k = [], 0
    for part_entries in parts:
        slots.append([slot_of[root(k + j)] for j in range(len(part_entries))])
        k += len(part_entries)
    return SharedFitVector(slots=slots, entries=entries, mins=np.array(mins),
                       maxs=np.array(maxs), starts=np.array(starts))
