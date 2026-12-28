'''
The ``python`` method of a derivation: a Python function, for a derivation a CellML model cannot
state (an implicit equation, a network solve).

A derivation names ``file.py:function``, the file relative to the derivations file, or the bare
name of a function libcuflynx ships (``libcuflynx.funcs.derivation_funcs_user``). The registry is
built as the operation funcs' is (``param_id.operation_funcs.build_operation_funcs_dict``): the
shipped functions, then every top-level function of the external file, which may override them.

A function is called ``f(inputs, units)``: ``inputs`` maps each input symbol to its value in its
source's units, ``units`` maps every input and output symbol to its units. It returns
``{output symbol: value}`` in the output parameters' units.

The file may import modules beside it (a ``helper.py``, or a package folder), at its top level or
in a function: its folder comes first on ``sys.path`` while it loads and runs, and each derivation
file gets its own copy of them, imported afresh with the file (:class:`_Beside`).
:func:`python_files` finds them, so every copy of the model has them.
'''

import ast
import functools
import math
import os
import sys
import threading


class DerivationFunctionError(ValueError):
    '''A derivation function that cannot be found, or returns something other than its
    outputs.'''


def _installed_module(name):
    '''Where the standard library or an installed package has a module ``name``; None if not.'''
    import importlib.machinery
    import site
    import sysconfig
    if name in sys.builtin_module_names:
        return f'{name} (built in)'
    paths = set(sysconfig.get_paths().values()) | set(site.getsitepackages())
    paths.add(site.getusersitepackages())
    spec = importlib.machinery.PathFinder.find_spec(name, sorted(p for p in paths if p))
    return spec.origin if spec is not None and spec.origin not in (None, 'namespace') else None


class _Beside:
    '''The modules beside a derivation file, its own: while it loads, and on every call of its
    functions, its folder is first on ``sys.path`` and ``sys.modules`` holds, for each name of a
    module or package in that folder, only what this file imported from there (a call-time import
    too). Another file's helpers of one name are hidden then and come back after, and every load
    of the file imports its helpers afresh. ``sys.path`` and ``sys.modules`` are put back after,
    whatever the file did to them or raised. One process-wide lock is held throughout for a file
    with helpers, so threads calling two files' same-named helpers cannot mix them. A helper
    named as a standard library or installed module is refused.'''

    #: held from enter to exit by a file with helpers
    lock = threading.RLock()
    #: every helper module name seen in sys.modules, and len(sys.modules) after the last exit
    names, size = set(), -1

    def __init__(self, file):
        file = os.path.abspath(file)
        self.folder = os.path.dirname(file)
        self.local = {}
        for helper in python_files(file)[1:]:
            self.local.setdefault(
                os.path.splitext(os.path.relpath(helper, self.folder).split(os.sep)[0])[0], helper)
        for name, helper in self.local.items():
            installed = _installed_module(name)
            if installed:
                raise DerivationFunctionError(
                    f"{file} imports {helper}, whose name '{name}' is also the module {installed}; "
                    f"rename the helper.")
        self.modules, self.depth = {}, 0
        _Beside.names.update(self.local)

    def _take(self, changed):
        '''Pop from ``sys.modules`` the modules named as this file's helpers. Unless ``changed``
        (``sys.modules`` grew or shrank since it was last seen), only names seen before can be
        there.'''
        where = list(sys.modules) if changed else [n for n in _Beside.names if n in sys.modules]
        taken = {name: sys.modules.pop(name) for name in where
                 if name.split('.')[0] in self.local}
        _Beside.names.update(taken)
        return taken

    def __enter__(self):
        if self.local:
            _Beside.lock.acquire()
        self.depth += 1
        if self.depth > 1:
            return
        try:
            self.path = list(sys.path)
            self.hidden = self._take(len(sys.modules) != _Beside.size)
            sys.modules.update(self.modules)
            self.entered = len(sys.modules)
            sys.path.insert(0, self.folder)
            # no .pyc beside the user's files: an edited helper is read again, and regenerating
            # leaves no __pycache__ in the model's folder
            self.bytecode, sys.dont_write_bytecode = sys.dont_write_bytecode, True
        except BaseException:
            self._release()
            raise

    def __exit__(self, *exc):
        if self.depth == 1:
            sys.path[:] = self.path
            sys.dont_write_bytecode = self.bytecode
            try:
                self.modules = self._take(len(sys.modules) != self.entered)
            finally:
                sys.modules.update(self.hidden)
                _Beside.size = len(sys.modules)
        self._release()

    def _release(self):
        self.depth -= 1
        if self.local:
            _Beside.lock.release()

    def wrap(self, func):
        @functools.wraps(func)
        def scoped(*args, **kwargs):
            with self:
                return func(*args, **kwargs)
        return scoped


def build_derivation_funcs_dict(external_path=None):
    '''``{name: function}``: the functions libcuflynx ships, then (if given) every top-level
    function of the file ``external_path``.'''
    from libcuflynx.funcs import derivation_funcs_user as shipped
    from libcuflynx.param_id.external_funcs import register_funcs_from_file
    from libcuflynx.param_id.math_backend import make_math_backend
    registry = {name: obj for name, obj in vars(shipped).items()
                if not name.startswith('_') and callable(obj) and not isinstance(obj, type)
                and getattr(obj, '__module__', None) == shipped.__name__}
    if external_path:
        before, beside = dict(registry), _Beside(external_path)
        with beside:
            register_funcs_from_file(external_path, registry, make_math_backend('numpy'))
        if beside.local:
            registry.update({name: beside.wrap(func) for name, func in registry.items()
                             if before.get(name) is not func})
    return registry


def _imported_names(file):
    '''The top-level names of the modules ``file`` imports, anywhere in it; none for a file that
    does not parse (loading it reports that).'''
    try:
        with open(file, 'rb') as f:
            tree = ast.parse(f.read(), filename=file)
    except (SyntaxError, ValueError, OSError):  # ast reads the file's encoding
        return set()
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split('.')[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.update([node.module.split('.')[0]] if node.module else
                         [alias.name for alias in node.names])
    return names


def _rank(folder, name):
    '''What ``import name`` would take from ``folder``, first on ``sys.path``: 3 a package
    ``<name>/`` with an ``__init__.py``, 2 a module ``<name>.py``, 1 a folder ``<name>/`` without
    one (a namespace package, taken only when no module of that name is installed), 0 none.'''
    path = os.path.join(folder, name)
    if os.path.isfile(os.path.join(path, '__init__.py')):
        return 3
    if os.path.isfile(path + '.py'):
        return 2
    return 1 if os.path.isdir(path) and not _installed_module(name) else 0


def imported_helper(folder, name):
    '''What ``import name`` takes from ``folder``, as Python's import chooses (:func:`_rank`): a
    package folder, a module file, a namespace folder, or None.'''
    rank, path = _rank(folder, name), os.path.join(folder, name)
    return {3: path, 2: path + '.py', 1: path}.get(rank)


def python_files(file):
    '''``file`` (absolute) first, then the helpers in its folder that it imports, directly or
    through another of them, chosen as Python's import does (:func:`imported_helper`); every file
    of a package, its data too. Only ``import`` statements are
    read (not ``importlib`` by name, nor a ``sys.path`` the file changes). A copy of the function
    needs them all at the same relative paths.'''
    folder, files, i = os.path.dirname(file), [file], 0
    while i < len(files):
        for name in sorted(_imported_names(files[i]) if files[i].endswith('.py') else ()):
            chosen = imported_helper(folder, name)
            if chosen is None:
                continue
            found = [chosen] if os.path.isfile(chosen) else sorted(
                os.path.join(root, f) for root, _, names in os.walk(chosen)
                if '__pycache__' not in root.split(os.sep) for f in names if not f.endswith('.pyc'))
            files += [f for f in found if f not in files]
        i += 1
    return files


def check_copied_helpers(files, copy):
    '''Raise DerivationFunctionError when the copy of a function's ``files``
    (:func:`python_files`) into the folder ``copy``, before or after copying them, would import
    another module than the original does: a leftover in ``copy`` (an old ``hlp/`` beside a new
    ``hlp.py``) taking the place of a helper or of an installed module. Other files in ``copy``
    are left alone.'''
    folder = os.path.dirname(files[0])
    for name in sorted(set().union(*(_imported_names(f) for f in files if f.endswith('.py')))):
        if _rank(copy, name) > _rank(folder, name):
            original = imported_helper(folder, name)
            raise DerivationFunctionError(
                f"{imported_helper(copy, name)} is left over in the copy of {files[0]} in "
                f"{copy}, and 'import {name}' there would take it instead of "
                f"{original if original is not None else f'the installed module {name}'}; "
                f"remove it.")


def split_python_spec(spec, base_dir):
    '''``(file or None, function name)`` of a derivation's ``python`` value, the file made
    absolute against ``base_dir``.'''
    spec = spec.strip()
    if spec.endswith('.py') or ':' not in spec:
        if spec.endswith('.py'):
            raise DerivationFunctionError(f"python '{spec}' names a file but no function; write "
                                          f"'{spec}:<function>'.")
        return None, spec
    file, name = spec.rsplit(':', 1)
    return os.path.normpath(os.path.join(base_dir, file)), name.strip()


def derivation_function(spec, base_dir):
    '''The function a derivation's ``python`` value names.'''
    file, name = split_python_spec(spec, base_dir)
    registry = build_derivation_funcs_dict(file)
    if name not in registry:
        where = file or 'libcuflynx.funcs.derivation_funcs_user'
        raise DerivationFunctionError(f"python '{spec}': {where} has no function '{name}' "
                                      f"(it has {sorted(registry) or 'none'}).")
    return registry[name]


def evaluate_python(spec, base_dir, inputs, units, outputs):
    '''Call the function ``spec`` names with ``inputs`` (``{symbol: value}``) and ``units``
    (``{symbol: units}`` of inputs and outputs). Returns ``{symbol: value}`` for exactly the
    symbols in ``outputs``.'''
    result = derivation_function(spec, base_dir)(dict(inputs), dict(units))
    if not isinstance(result, dict):
        raise DerivationFunctionError(f"python '{spec}' returned {type(result).__name__}, not "
                                      f"a dict of its outputs.")
    missing, extra = set(outputs) - set(result), set(result) - set(outputs)
    if missing or extra:
        raise DerivationFunctionError(
            f"python '{spec}' returned {sorted(result)}; its outputs are {sorted(outputs)}"
            + (f' (missing {sorted(missing)})' if missing else '')
            + (f' (not outputs: {sorted(extra)})' if extra else '') + '.')
    values = {}
    for symbol in outputs:
        try:
            values[symbol] = float(result[symbol])
        except (TypeError, ValueError):
            raise DerivationFunctionError(f"python '{spec}': output '{symbol}' is "
                                          f"{result[symbol]!r}, not a number.") from None
        if not math.isfinite(values[symbol]):
            raise DerivationFunctionError(f"python '{spec}': output '{symbol}' is "
                                          f"{values[symbol]}.")
    return values
