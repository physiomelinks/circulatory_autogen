"""A tiny arithmetic evaluator for expressions written in input files.

It reads numbers, names and ``+ - * / **`` (with unary ``+``/``-`` and brackets): no calls, no
attributes, no comprehensions, so an expression in an input file can never run anything else.
"""
import ast
import operator

from libcuflynx.errors import CAInputError


def _power(base, exponent):
    """``base ** exponent``, NaN where it is not real: Python's own floats give a complex number
    there, numpy's NaN."""
    value = base ** exponent
    return float('nan') if isinstance(value, complex) else value


_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Pow: _power}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def eval_arithmetic(expr, names):
    """The value of ``expr`` with each name read from ``names``.

    Values may be numbers or numpy arrays (arithmetic is elementwise). A number in ``expr`` is a
    float. A power that is not real, such as ``(-8) ** 0.5``, is NaN. Python's own errors of the
    arithmetic (``ZeroDivisionError``, ``OverflowError``) pass through.

    Raises:
        CAInputError: ``expr`` is not valid syntax, uses anything but the arithmetic above, or
            names something ``names`` does not hold (or holds as None).
    """
    def ev(node):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return float(node.value)
            raise CAInputError(f"expression {expr!r}: {node.value!r} is not a number.")
        if isinstance(node, ast.Name):
            if names.get(node.id) is None:
                raise CAInputError(f"expression {expr!r}: {node.id!r} has no value here.")
            return names[node.id]
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](ev(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return _BINARY[type(node.op)](ev(node.left), ev(node.right))
        raise CAInputError(f"expression {expr!r}: {type(node).__name__} is not supported; use "
                           f"numbers, names, + - * / ** and brackets.")

    try:
        tree = ast.parse(str(expr), mode='eval')
    except (SyntaxError, ValueError) as err:   # ValueError: a null byte, before Python 3.12
        raise CAInputError(f"expression {expr!r} is not valid arithmetic: "
                           f"{getattr(err, 'msg', err)}.") from None
    return ev(tree.body)
