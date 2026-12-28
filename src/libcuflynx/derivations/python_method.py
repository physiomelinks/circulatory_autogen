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
    of the file imports its helpers afresh. A helper named as a standard library or installed
    module is refused.'''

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
        self.modules = {}

    def _take(self):
        return {name: sys.modules.pop(name) for name in list(sys.modules)
                if name.split('.')[0] in self.local}

    def __enter__(self):
        self.depth = getattr(self, 'depth', 0) + 1
        if self.depth > 1:
            return
        self.hidden = self._take()
        sys.modules.update(self.modules)
        sys.path.insert(0, self.folder)
        # no .pyc beside the user's files: an edited helper is read again, and regenerating
        # leaves no __pycache__ in the model's folder
        self.bytecode, sys.dont_write_bytecode = sys.dont_write_bytecode, True

    def __exit__(self, *exc):
        self.depth -= 1
        if self.depth:
            return
        sys.dont_write_bytecode = self.bytecode
        sys.path.remove(self.folder)
        self.modules = self._take()
        sys.modules.update(self.hidden)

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


def python_files(file):
    '''``file`` (absolute) first, then the helpers in its folder that it imports, directly or
    through another of them, chosen as Python's import does: a package folder ``<name>/`` with an
    ``__init__.py``, else a module ``<name>.py``, else a folder ``<name>/`` without one (a
    namespace package); every file of a package, its data too. Only ``import`` statements are
    read (not ``importlib`` by name, nor a ``sys.path`` the file changes). A copy of the function
    needs them all at the same relative paths.'''
    folder, files, i = os.path.dirname(file), [file], 0
    while i < len(files):
        for name in sorted(_imported_names(files[i]) if files[i].endswith('.py') else ()):
            module, package = os.path.join(folder, name + '.py'), os.path.join(folder, name)
            if os.path.isfile(module) and not os.path.isfile(os.path.join(package, '__init__.py')):
                found = [module]
            elif os.path.isdir(package):
                found = sorted(os.path.join(root, f) for root, _, names in os.walk(package)
                               if '__pycache__' not in root.split(os.sep)
                               for f in names if not f.endswith('.pyc'))
            else:
                continue
            files += [f for f in found if f not in files]
        i += 1
    return files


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
