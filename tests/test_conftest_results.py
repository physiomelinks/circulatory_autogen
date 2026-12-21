"""The one-rank results files round-trip a failure message with ``|`` and newlines (#904).

A failing test's message is its traceback; a tqdm bar puts ``|`` in it and every traceback has
newlines. The rank-0 summary must read back exactly the records written, neither breaking on
such a message nor counting its lines as extra results (which would also end the result-count
wait early). These call conftest's writer and reader on a temporary file rather than run a
nested pytest, whose ``pytest_configure`` would delete the outer run's results files.
"""
from conftest import _append_result, _read_results, _write_results_summary

MESSAGE = (
    "tests/test_x.py:12: in test_x\n"
    "    run()\n"
    " 40%|████      | 4/10 [00:01<00:02]\n"
    "E   AssertionError: a|b|c"
)


def test_results_round_trip_multi_line_message(tmp_path):
    path = tmp_path / "results"
    _append_result(path, "tests/test_x.py::test_x", "failed", 1, MESSAGE)
    _append_result(path, "tests/test_y.py::test_y", "passed", 0)
    assert _read_results(path) == [
        {"nodeid": "tests/test_x.py::test_x", "status": "failed", "rank": 1,
         "phase": "call", "message": MESSAGE},
        {"nodeid": "tests/test_y.py::test_y", "status": "passed", "rank": 0},
    ]


def test_read_results_of_a_missing_file(tmp_path):
    assert _read_results(tmp_path / "absent") == []


class _Reporter:
    def __init__(self):
        self.lines = []

    def write_line(self, line):
        self.lines.append(line)

    def write_sep(self, sep, line):
        self.lines.append(line)


def test_summary_counts_and_compact_message(tmp_path):
    path = tmp_path / "results"
    _append_result(path, "tests/test_x.py::test_x", "failed", 1, MESSAGE)
    _append_result(path, "tests/test_y.py::test_y", "passed", 0)
    reporter = _Reporter()
    _write_results_summary(reporter, "PARAM_ID", _read_results(path), 2.0, "(param_id)", compact=True)
    assert "[PARAM_ID OUTPUT] tests/test_x.py:12: in test_x" in reporter.lines
    assert "[PARAM_ID] Summary: 1/2 passed, 0 skipped, 1 failed in 2.00s" in reporter.lines
