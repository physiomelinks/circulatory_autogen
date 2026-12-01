"""Every libcuflynx source file compiles without a SyntaxWarning (e.g. an invalid escape
sequence such as '\\_' in a non-raw string, an error in a future Python)."""
import pathlib
import warnings

import pytest

SRC = pathlib.Path(__file__).resolve().parent.parent / 'src' / 'libcuflynx'


@pytest.mark.unit
def test_every_source_file_compiles_without_warnings():
    failures = []
    for path in sorted(SRC.rglob('*.py')):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            try:
                compile(path.read_text(encoding='utf-8'), str(path), 'exec')
            except (SyntaxWarning, DeprecationWarning, SyntaxError) as exc:
                failures.append(f'{path.relative_to(SRC)}: {exc}')
    assert not failures, '\n'.join(failures)
