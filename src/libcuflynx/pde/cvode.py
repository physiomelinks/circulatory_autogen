'''The method of lines with CVODE: a finite-difference
:class:`~libcuflynx.pde.fd.SemiDiscreteSystem` printed as C (its rates, and each membrane's CellML
evaluated at every node) and integrated as one system by CVODE's BDF, with no splitting error.

The state vector holds each domain's nodes in order, and at each node its fields' states (a node
set by a dirichlet condition has none) then its membrane's states, so each domain's Jacobian is
banded. Code is generated per node and consecutive nodes whose code is the same up to their index
become one loop: a node's coefficients (every part of its rates that depends on the parameters
only: spacings, overlap weights, derived parameters) are hoisted into an array ``c``, computed
from the parameters when they are set, so the interior nodes of a domain share one loop and a
new parameter value needs no rebuild.

Linear solvers (``linear_solver``): ``'klu'``, a sparse direct solver on the system's sparsity
pattern, with a Jacobian by finite differences on coloured columns (one rates evaluation per
colour); ``'band'``, CVODE's banded solver with its own difference quotients (bandwidths from
the pattern); ``'dense'``, for small systems. KLU suits couplings between distant nodes, which
widen the band.
'''

import ctypes
import os
import tempfile
from dataclasses import dataclass

import numpy as np
import sympy as sp

from libcuflynx.errors import CAInputError
from libcuflynx.generators import kernel_ir
from libcuflynx.generators.cpp import batched
from libcuflynx.generators.cpp.generator import template_environment
from libcuflynx.pde.definition import T

TARGET = 'pde_model'
LINEAR_SOLVERS = ('klu', 'band', 'dense')
STAT_NAMES = ('steps', 'rate_evaluations', 'jacobians', 'linear_solver_rate_evaluations',
              'error_test_failures', 'nonlinear_iterations', 'nonlinear_failures')


@dataclass
class AnalysedMembrane:
    '''A membrane's CellML as one program over its states, its variables array ``v`` and t.'''
    inputs: list  # one-array index of each input, in the membrane's ``inputs`` order
    outputs: list  # one-array index of each output, in the membrane's ``outputs`` order
    assignments: list  # [(one-array index, kernel_ir expression)]
    rates: list
    constants: list  # the variables array's starting values (constants; NaN elsewhere)
    initial: list  # each state's initial value
    state_names: list  # each state's 'component/variable'

    @property
    def n_states(self):
        return len(self.rates)


def analyse_membrane(membrane):
    externals = [tuple(name.split('/', 1)) for name in membrane.inputs]
    flat, am = kernel_ir.analyse_cellml(membrane.cellml, externals)
    variables = kernel_ir._Variables(am)
    assignments, rates, outputs = kernel_ir.model_program(am, list(membrane.outputs.values()))
    inputs = [variables.of(flat.component(c, True).variable(v)).index for c, v in externals]
    values = {}
    for v in variables.variables:
        if v.kind == 'constant':
            values[(v.component, v.name)] = v.initial
    for _ in range(len(values) + 1):  # constants set by other constants' names
        values.update({k: values.get((k[0], x)) for k, x in values.items() if isinstance(x, str)})

    def number(component, value, what):
        if isinstance(value, str):
            value = values.get((component, value))
        if not isinstance(value, float):
            raise CAInputError(f'{membrane.cellml}: {what} has no numeric initial value.')
        return value
    constants = [number(v.component, v.initial, f'{v.component}/{v.name}') if v.kind == 'constant'
                 else float('nan') for v in variables.variables]
    initial = [number(s.component, s.initial, f'state {s.component}/{s.name}') for s in variables.states]
    return AnalysedMembrane(inputs, outputs, assignments, rates, constants, initial,
                            [f'{s.component}/{s.name}' for s in variables.states])


def _affine(array, stride, i, index):
    '''``array[stride*i + offset]``, the C name of entry ``index`` read at node ``i``.'''
    offset = index - stride * i
    return f'{array}[{stride}*i {"-" if offset < 0 else "+"} {abs(offset)}]'


class _Hoist:
    '''Replaces the parts of an expression that depend on the parameters only by coefficient
    slots ``__c0``, ``__c1``, ... in traversal order, collecting their expressions.'''

    def __init__(self, parameters):
        self.parameters = set(parameters)
        self.coefficients = []

    def slot(self, e):
        self.coefficients.append(e)
        return sp.Symbol(f'__c{len(self.coefficients) - 1}')

    def __call__(self, e):
        if not (e.free_symbols - self.parameters):
            return e if e.is_Number else self.slot(e)
        if e.is_Add or e.is_Mul:
            static = [a for a in e.args if not (a.free_symbols - self.parameters) and not a.is_Number]
            parts = [a for a in e.args if a.is_Number]
            parts += [self.slot(e.func(*static))] if static else []
            parts += [self(a) for a in e.args if a.free_symbols - self.parameters]
            return e.func(*parts, evaluate=False)
        if e.args:
            return e.func(*[self(a) for a in e.args], evaluate=False)
        return e


def _c(e):
    return sp.ccode(e, standard='c99')


def _loops(nodes):
    '''C of ``[(group, node, code)]``: consecutive nodes of a group with the same code become
    one loop over ``i``.'''
    lines, run = [], []

    def flush():
        if run:
            a, b, code = run[0][1], run[-1][1], run[0][2]
            head = f'i = {a};' if a == b else f'for (i = {a}; i <= {b}; ++i)'
            lines.append(f'{head} {{\n' + ''.join(f'    {line}\n' for line in code) + '}')
            run.clear()
    for group, i, code in nodes:
        if run and run[-1] != (group, i - 1, code):
            flush()
        run.append((group, i, code))
    flush()
    return lines


def _copies(pairs):
    '''C copying ``c[source]`` to ``c[target]`` for each ``(target, source)``: a run of targets at
    one stride with one source becomes a loop.'''
    lines, run = [], []

    def flush():
        if len(run) == 1:
            lines.append(f'c[{run[0][0]}] = c[{run[0][1]}];')
        elif run:
            step = run[1][0] - run[0][0]
            lines.append(f'for (int k = {run[0][0]}; k <= {run[-1][0]}; k += {step}) c[k] = c[{run[0][1]}];')
        run.clear()
    for target, source in sorted(pairs, key=lambda p: (p[1], p[0])):
        if run and (source != run[-1][1] or (len(run) > 1 and target - run[-1][0] != run[1][0] - run[0][0])):
            flush()
        run.append((target, source))
    flush()
    return lines


def _colour(columns_of_row, n):
    '''A greedy colouring of the Jacobian's columns: no two columns of one colour share a row.'''
    rows_of_column = [[] for _ in range(n)]
    for r, cols in enumerate(columns_of_row):
        for c in cols:
            rows_of_column[c].append(r)
    colour = [-1] * n
    for c in range(n):
        taken = {colour[k] for r in rows_of_column[c] for k in columns_of_row[r] if k != c}
        colour[c] = next(k for k in range(n + 1) if k not in taken)
    return colour


def point_value(o, grid, x, xs):
    """Point value ``o`` at ``x`` (``xs``: the node positions at the parameters' defaults),
    interpolated linearly between the two nodes around it, or between an end node and its ghost
    node past the last node where the boundary condition gives one. Returns the node the value
    is written at, the expression and the two positions it lies between (expressions)."""
    n, ghosts = grid.nodes, o.ghosts or {}
    if x < xs[0] and -1 in ghosts:
        j, xa, xb, va, vb = 0, grid.x[0] - grid.spacing, grid.x[0], ghosts[-1], o.values[0]
    elif x > xs[-1] and n in ghosts:
        j, xa, xb, va, vb = n - 1, grid.x[-1], grid.x[-1] + grid.spacing, o.values[-1], ghosts[n]
    else:
        j = min(max(sum(xk <= x for xk in xs) - 1, 0), n - 2)
        xa, xb, va, vb = grid.x[j], grid.x[j + 1], o.values[j], o.values[j + 1]
    w = (o.x - xa) / (xb - xa)
    return j, (1 - w) * va + w * vb, (xa, xb)


class NodeCode:
    '''A :class:`~libcuflynx.pde.fd.SemiDiscreteSystem` as C: :attr:`context` holds the code
    (node loops, coefficients, point values, the Jacobian's pattern) that ``pde_cvode.c.j2`` and the
    C++ generator's PDE modules print.

    ``index`` maps each state Symbol to its place in the state vector; ``membrane_states[(domain,
    node, m)]`` is the place of the first state of membrane ``m`` (its index in :attr:`membranes`)
    at that node. A node holds its fields, then each of its membranes' states: ``node_size[(domain,
    node)]`` entries. Point value k is ``out[k]``, interpolated linearly between the two nodes
    around its point (between an end node and its ghost node past the last node, where the
    boundary condition gives one) (the nodes chosen at the parameters' defaults, the weight computed from the
    parameters). :attr:`lagged_point_values` names the point values that read a membrane output, which
    they take from the last evaluation of the rates.'''

    def __init__(self, system):
        self.system = system
        self.parameters = list(system.parameters)
        self._layout()
        self.context = self._code()

    def state_names(self):
        '''Each state's name, in state-vector order: a field's ``<field>__<domain>_<node>``, a
        membrane's ``<component>/<variable>__<domain>_<node>``.'''
        names = [None] * self.size
        for s, k in self.index.items():
            names[k] = str(s)
        for (d, i, m), base in self.membrane_states.items():
            for j, name in enumerate(self.membranes[m][1].state_names):
                names[base + j] = f'{name}__{d}_{i}'
        return names

    # ---- layout -------------------------------------------------------------------------
    def _layout(self):
        system = self.system
        states = set(system.states)
        self.membranes, self.membrane_index, on_node = [], {}, {}
        for node in system.membrane_nodes:
            if id(node.membrane) not in self.membrane_index:
                self.membrane_index[id(node.membrane)] = len(self.membranes)
                self.membranes.append((node.membrane, analyse_membrane(node.membrane)))
            on_node.setdefault((node.domain, node.node), []).append(node)
        self.index, self.membrane_states, self.node_size = {}, {}, {}
        self.outputs_index, self.node_outputs, self.first_output = {}, {}, {}
        n = 0
        for grid in system.grids:
            fields = list(dict.fromkeys(f for f, _ in grid.values))
            for i in range(grid.nodes):
                start, first = n, len(self.outputs_index)
                for f in fields:
                    if grid.values[(f, i)] in states:
                        self.index[grid.values[(f, i)]] = n
                        n += 1
                for node in on_node.get((grid.name, i), ()):
                    m = self.membrane_of(node)
                    self.membrane_states[(grid.name, i, m)] = n
                    self.first_output[(grid.name, i, m)] = len(self.outputs_index)
                    n += self.membranes[m][1].n_states
                    for s in node.outputs.values():
                        self.outputs_index[s] = len(self.outputs_index)
                self.node_size[(grid.name, i)] = n - start
                self.node_outputs[(grid.name, i)] = len(self.outputs_index) - first
        self.size = n
        self.in_variables = [s for s, _ in system.in_variables]

    def membrane_of(self, node):
        '''The index in :attr:`membranes` of a :class:`~libcuflynx.pde.fd.MembraneNode`'s membrane.'''
        return self.membrane_index[id(node.membrane)]

    # ---- code ---------------------------------------------------------------------------
    def _code(self):
        system = self.system
        coefficients = []
        rate_of = dict(zip(system.states, system.rates))
        grids = {g.name: g for g in system.grids}

        def template(e, d, i):
            '''``e`` at node ``i`` of domain ``d`` in node-relative C names, coefficients hoisted.'''
            names = {}
            for s in e.free_symbols:
                if s in self.index:
                    names[s] = sp.Symbol(_affine('y', self.node_size[(d, i)], i, self.index[s]))
                elif s in self.outputs_index:
                    names[s] = sp.Symbol(_affine('mo', self.node_outputs[(d, i)], i,
                                                 self.outputs_index[s]))
                elif s in self.in_variables:
                    names[s] = sp.Symbol(f'inp[{self.in_variables.index(s)}]')
                elif s == T:
                    names[s] = sp.Symbol('t')
                elif s not in self.parameters:
                    raise CAInputError(f'The rates read {s}, which the solver does not set.')
            return e.xreplace(names)

        def hoisted(exprs, d, i):
            hoist = _Hoist(self.parameters)
            out = [hoist(template(e, d, i)) for e in exprs]
            k, base = len(hoist.coefficients), len(coefficients)
            names = {sp.Symbol(f'__c{j}'): sp.Symbol(_affine('c', k, i, base + j)) for j in range(k)}
            coefficients.extend(hoist.coefficients)
            return [e.xreplace(names) for e in out]

        membrane_code, rate_code = [], []
        # each membrane's nodes in turn, so a run of nodes has its coefficients at one stride and
        # becomes one loop
        for node in sorted(system.membrane_nodes, key=lambda n: (n.domain, self.membrane_of(n), n.node)):
            d, i = node.domain, node.node
            m = self.membrane_of(node)
            membrane, analysed = self.membranes[m]
            base, first = self.membrane_states[(d, i, m)], self.first_output[(d, i, m)]
            stride, n_mo = self.node_size[(d, i)], self.node_outputs[(d, i)]

            def local(e):
                if e[0] == 'y':
                    return ('tmp', _affine('y', stride, i, base + e[1]))
                if e[0] == 'in':
                    return ('tmp', f'v{m}[{e[1]}]')
                if e[0] in ('num', 't', 'tmp'):
                    return e
                return (e[0],) + tuple(local(x) for x in e[1:])
            inputs = hoisted([node.inputs[name] for name in membrane.inputs], d, i)
            code = [f'v{m}[{k}] = {_c(e)};' for k, e in zip(analysed.inputs, inputs)]
            code += [f'v{m}[{k}] = {batched.c_expression(local(e))};' for k, e in analysed.assignments]
            code += [f'{_affine("mo", n_mo, i, first + j)} = v{m}[{k}];'
                     for j, k in enumerate(analysed.outputs)]
            code += [f'{_affine("dy", stride, i, base + j)} = {batched.c_expression(local(e))};'
                     for j, e in enumerate(analysed.rates)]
            membrane_code.append(((d, m), i, tuple(code)))
        for grid in system.grids:
            d = grid.name
            fields = list(dict.fromkeys(f for f, _ in grid.values))
            for i in range(grid.nodes):
                states = [grid.values[(f, i)] for f in fields if grid.values[(f, i)] in rate_of]
                rates = hoisted([rate_of[s] for s in states], d, i)
                code = tuple(f'{_affine("dy", self.node_size[(d, i)], i, self.index[s])} = {_c(r)};'
                             for s, r in zip(states, rates))
                if code:
                    rate_code.append((d, i, code))

        self.placement = list(system.placement)
        out_code = self._point_values(hoisted, grids)

        # coefficients from the parameters: each distinct expression computed once
        params = {s: sp.Symbol(f'p[{k}]') for k, s in enumerate(self.parameters)}
        first, unique = {}, []
        for k, e in enumerate(coefficients):
            if e not in first:
                first[e] = k
                unique.append(k)
        common, reduced = sp.cse([coefficients[k].xreplace(params) for k in unique],
                                 symbols=sp.numbered_symbols('q'))
        coefficient_code = [f'const double {s} = {_c(e)};' for s, e in common]
        coefficient_code += [f'c[{k}] = {_c(e)};' for k, e in zip(unique, reduced)]
        coefficient_code += _copies([(k, first[e]) for k, e in enumerate(coefficients) if first[e] != k])
        self.coefficients = coefficients
        # the placement conditions that can fail (each must stay <= 0, to rounding)
        self.placement = [(e, what) for e, what in self.placement if e.free_symbols]
        placement_code = [{'code': _c(e.xreplace(params)), 'message': what} for e, what in self.placement]

        pattern = self._pattern()
        colour = _colour(pattern, self.size)
        columns = [[] for _ in range(self.size)]
        for r, cols in enumerate(pattern):
            for col in cols:
                columns[col].append(r)
        colptr = np.cumsum([0] + [len(c) for c in columns])
        self.pattern, self.colours = pattern, max(colour, default=-1) + 1
        by_colour = [[c for c in range(self.size) if colour[c] == k] for k in range(self.colours)]
        upper = max((c - r for r, cols in enumerate(pattern) for c in cols), default=0)
        lower = max((r - c for r, cols in enumerate(pattern) for c in cols), default=0)

        def array(values):
            return ', '.join(str(v) for v in list(values) + [0])
        ctx = {
            'target': TARGET, 'n': self.size,
            'n_parameters': len(self.parameters), 'n_in_variables': len(self.in_variables),
            'n_outputs': len(self.outputs_index), 'n_coefficients': len(coefficients),
            'membranes': [{'size': len(a.constants),
                           'constants': ', '.join(batched.c_literal(v) for v in a.constants)}
                          for _, a in self.membranes],
            'membrane_code': _loops(membrane_code), 'rate_code': _loops(rate_code),
            'coefficient_code': coefficient_code,
            'nnz': int(colptr[-1]), 'colptr': array(colptr), 'rows': array(r for c in columns for r in c),
            'n_colours': self.colours, 'colour_ptr': array(np.cumsum([0] + [len(c) for c in by_colour])),
            'colour_columns': array(c for cols in by_colour for c in cols),
            'upper': upper, 'lower': lower, 'in_variable_rows': array(self.in_variable_rows),
            'sundials_libraries': ['cvodes', 'nvecserial', 'sunmatrixdense', 'sunlinsoldense',
                                   'sunmatrixband', 'sunlinsolband', 'sunmatrixsparse', 'sunlinsolklu'],
        }
        ctx['out_code'], ctx['n_out'] = out_code, len(system.point_values)
        ctx['placement'] = placement_code
        return ctx

    def initial_code(self, y='y', p='p'):
        '''C setting ``y`` to the initial states from the parameters ``p``.'''
        if any(isinstance(start, str) for start in self.system.initial):
            raise CAInputError('A steady-state initial value is not handled by the CVODE solver yet.')
        params = {s: sp.Symbol(f'{p}[{k}]') for k, s in enumerate(self.parameters)}
        lines = [f'{y}[{self.index[s]}] = {_c(start.xreplace(params))};'
                 for s, start in zip(self.system.states, self.system.initial)]
        for (_, _, m), base in self.membrane_states.items():
            lines += [f'{y}[{base + j}] = {batched.c_literal(v)};'
                      for j, v in enumerate(self.membranes[m][1].initial)]
        return lines

    def _point_values(self, hoisted, grids):
        defaults = {s: v for s, v in zip(self.parameters, self.system.defaults)}
        lines, self.lagged_point_values = [], []
        for k, o in enumerate(self.system.point_values):
            grid = grids[o.domain]
            xs = [float(x.subs(defaults)) for x in grid.x]
            x = float(o.x.subs(defaults))
            h = xs[1] - xs[0]
            if not xs[0] - h <= x <= xs[-1] + h:
                raise CAInputError(f'Point value {o.name} is read at x = {x:g}, outside domain '
                                   f'{o.domain} (nodes from {xs[0]:g} to {xs[-1]:g}).')
            j, interpolated, (xa, xb) = point_value(o, grid, x, xs)
            if any(s in self.outputs_index for s in sp.sympify(interpolated).free_symbols):
                self.lagged_point_values.append(o.name)
            value, = hoisted([interpolated], o.domain, j)
            lines.append(f'i = {j};\nout[{k}] = {_c(value)};')
            where = f'point value {o.name} leaves the nodes it was placed between when generated'
            self.placement += [((xa - o.x) / grid.spacing, where), ((o.x - xb) / grid.spacing, where)]
        return lines

    def _pattern(self):
        '''The columns of each row of the Jacobian, structurally: a field rate reads the states in
        it and, through a membrane output, everything that node's membrane reads; a membrane rate
        reads its node's membrane states and the states in its inputs. Sets :attr:`in_variable_rows`, the
        rows that read an in variable, the same way.'''
        IN = -1  # the column standing for the in variables
        inputs = {s: k for k, s in enumerate(self.in_variables)}
        reads = {}  # membrane output Symbol or (domain, node, membrane) -> the states that membrane reads
        for node in self.system.membrane_nodes:
            key = (node.domain, node.node, self.membrane_of(node))
            base, n = self.membrane_states[key], self.membranes[key[2]][1].n_states
            cols = set(range(base, base + n))
            for e in node.inputs.values():
                cols |= {self.index[s] for s in e.free_symbols if s in self.index}
                cols |= {IN for s in e.free_symbols if s in inputs}
            reads[key] = cols
            for s in node.outputs.values():
                reads[s] = cols
        pattern = [set() for _ in range(self.size)]
        for s, rate in zip(self.system.states, self.system.rates):
            row = pattern[self.index[s]]
            row.add(self.index[s])
            for x in rate.free_symbols:
                if x in self.index:
                    row.add(self.index[x])
                elif x in inputs:
                    row.add(IN)
                elif x in reads:
                    row |= reads[x]
        for (d, i, m), base in self.membrane_states.items():
            for j in range(self.membranes[m][1].n_states):
                pattern[base + j] |= reads[(d, i, m)]
        self.in_variable_rows = [r for r, cols in enumerate(pattern) if IN in cols]
        return [sorted(cols - {IN}) for cols in pattern]



class MethodOfLines(NodeCode):
    '''A :class:`~libcuflynx.pde.fd.SemiDiscreteSystem` built as a C library (under ``parent``,
    the system temp folder by default, in a folder named after the code's digest) and
    integrated by CVODE.'''

    def __init__(self, system, parent=None, verbose=False):
        super().__init__(system)
        env = template_environment()
        files = {'pde_model.c': env.get_template('pde_cvode.c.j2').render(**self.context),
                 'CMakeLists.txt': env.get_template('pde_CMakeLists.txt.j2').render(**self.context)}
        parent = parent or os.path.join(tempfile.gettempdir(), 'libcuflynx_pde_c')
        path, self.build_seconds = batched.build(files, parent, verbose=verbose, target=TARGET)
        self._load(path)
        self._h = self._lib.pde_create()
        self.set_parameters()

    # ---- the library --------------------------------------------------------------------
    def _load(self, path):
        lib = ctypes.CDLL(path)
        d, i, l, p = ctypes.c_double, ctypes.c_int, ctypes.c_long, ctypes.c_void_p
        dp, lp = ctypes.POINTER(d), ctypes.POINTER(l)
        sigs = {'pde_create': ([], p), 'pde_destroy': ([p], None), 'pde_size': ([], i),
                'pde_set_parameters': ([p, dp], ctypes.c_int), 'pde_set_in_variables': ([p, dp], None),
                'pde_set_options': ([p, d, d, d, l, i], None), 'pde_rates': ([p, d, dp, dp], None),
                'pde_membrane_outputs': ([p, dp], None), 'pde_coefficients': ([p, dp], None),
                'pde_run': ([p, dp, d, i, dp, dp], i), 'pde_stats': ([p, lp], None)}
        for name, (argtypes, restype) in sigs.items():
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = argtypes, restype
        self._lib = lib
        if lib.pde_size() != self.size:
            raise RuntimeError(f'{path} holds a system of {lib.pde_size()} states, not {self.size}')

    def close(self):
        if getattr(self, '_h', None):
            self._lib.pde_destroy(self._h)
            self._h = None

    def __del__(self):
        self.close()

    # ---- use ----------------------------------------------------------------------------
    def parameter_values(self, values=None):
        '''The parameters as an array, defaults updated with ``values`` ({name or Symbol: value}).'''
        by_name = {str(s): v for s, v in zip(self.parameters, self.system.defaults)}
        for k, v in (values or {}).items():
            if str(k) not in by_name:
                raise CAInputError(f'{k} is not a parameter of the system.')
            by_name[str(k)] = float(v)
        return np.array([by_name[str(s)] for s in self.parameters], float)

    def set_parameters(self, values=None):
        '''Set the parameters (defaults updated with ``values``). Raises CAInputError when they
        move a membrane's region onto a node it was left out of, or a point value off the two
        nodes it was placed between: regenerate the system then.'''
        p = self.parameter_values(values)
        failed = self._lib.pde_set_parameters(self._h, batched.ptr(p))
        if failed:
            raise CAInputError(f'{self.placement[failed - 1][1]}: discretise again at these parameters.')
        self.p = p

    def set_in_variables(self, values):
        '''The in variables' values, by name or Symbol (the others keep their defaults).'''
        by_name = {str(s): float(default) for s, default in self.system.in_variables}
        by_name.update({str(k): float(v) for k, v in values.items()})
        inp = np.array([by_name[str(s)] for s in self.in_variables] or [0.0])
        self._lib.pde_set_in_variables(self._h, batched.ptr(inp))

    def initial_states(self):
        '''The states at t = 0 at the current parameters: the fields' initial values, then each
        membrane state's CellML initial value.'''
        if not hasattr(self, '_initial'):
            if any(isinstance(start, str) for start in self.system.initial):
                raise CAInputError('A steady-state initial value is not handled by the CVODE solver yet.')
            self._initial = sp.lambdify(self.parameters, list(self.system.initial), 'numpy')
        y = np.zeros(self.size)
        y[[self.index[s] for s in self.system.states]] = self._initial(*self.p)
        for (_, _, m), base in self.membrane_states.items():
            analysed = self.membranes[m][1]
            y[base:base + analysed.n_states] = analysed.initial
        return y

    def rates(self, t, y):
        y = np.ascontiguousarray(y, float)
        dy = np.zeros(self.size)
        self._lib.pde_rates(self._h, t, batched.ptr(y), batched.ptr(dy))
        return dy

    def membrane_outputs(self, t, y):
        '''Every membrane output at every node at (t, y), in ``outputs_index`` order.'''
        self.rates(t, y)
        out = np.zeros(max(len(self.outputs_index), 1))
        self._lib.pde_membrane_outputs(self._h, batched.ptr(out))
        return out[:len(self.outputs_index)]

    def run(self, times, y0=None, t0=0.0, rtol=1e-6, atol=1e-8, max_step=0.0, max_steps=100000,
            linear_solver='klu'):
        '''The states at each of ``times`` (rows), integrated from ``y0`` (the initial states by
        default) at ``t0``.'''
        if linear_solver not in LINEAR_SOLVERS:
            raise CAInputError(f'linear_solver is one of {", ".join(LINEAR_SOLVERS)}, not {linear_solver!r}.')
        self._lib.pde_set_options(self._h, rtol, atol, max_step, max_steps,
                                  LINEAR_SOLVERS.index(linear_solver))
        y0 = np.ascontiguousarray(self.initial_states() if y0 is None else y0, float)
        times = np.ascontiguousarray(times, float)
        out = np.zeros((len(times), self.size))
        flag = self._lib.pde_run(self._h, batched.ptr(y0), t0, len(times), batched.ptr(times),
                                 batched.ptr(out))
        if flag < 0:
            raise RuntimeError(f'CVODE failed (flag {flag}).')
        return out

    def stats(self):
        out = np.zeros(len(STAT_NAMES), dtype=np.int64)
        self._lib.pde_stats(self._h, batched.ptr(out, ctypes.c_long))
        return dict(zip(STAT_NAMES, (int(v) for v in out)))
