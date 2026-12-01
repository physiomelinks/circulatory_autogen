"""The executable tier's CI job reads the libcuflynx floor of the CUFLynx release it tests.

The step's own shell is run with a stub ``gh`` serving a pyproject.toml, so the parsing that
the executable test depends on is checked without the network.
"""
import base64
import os
import pathlib
import subprocess

import pytest
import yaml

WORKFLOW = pathlib.Path(__file__).resolve().parents[1] / '.github' / 'workflows' / 'tests.yml'
STEP = "Read the release's libcuflynx floor"


def _job_with_floor_step():
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding='utf-8'))['jobs']
    found = [job for job in jobs.values()
             if any(step.get('name') == STEP for step in job.get('steps', []))]
    assert len(found) == 1, f'expected one job with the step "{STEP}"'
    return found[0]


def _run_floor_step(tmp_path, pyproject_text):
    step = next(s for s in _job_with_floor_step()['steps'] if s.get('name') == STEP)
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    content = base64.b64encode(pyproject_text.encode()).decode()
    (bin_dir / 'gh').write_text('#!/bin/bash\necho "%s"\n' % content)
    (bin_dir / 'gh').chmod(0o755)
    output = tmp_path / 'github_output'
    output.write_text('')
    result = subprocess.run(
        ['bash', '-c', step['run']], cwd=str(tmp_path),
        env={'PATH': f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
             'CUFLYNX_TAG': 'v9.9.9', 'GITHUB_OUTPUT': str(output)},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=60)
    return result, output.read_text()


@pytest.mark.unit
def test_the_floor_is_the_highest_libcuflynx_requirement_of_the_release(tmp_path):
    pyproject = ('dependencies = [\n    "libcuflynx>=0.7.3",\n]\n'
                 'full = [\n    "libcuflynx[emulation,uq]>=0.7.10",\n    "numpy>=1.26",\n]\n')
    result, output = _run_floor_step(tmp_path, pyproject)
    assert result.returncode == 0, result.stdout
    assert output.strip() == 'floor=0.7.10'


@pytest.mark.unit
def test_a_release_with_no_libcuflynx_floor_fails_the_step(tmp_path):
    result, output = _run_floor_step(tmp_path, 'dependencies = ["numpy>=1.26"]\n')
    assert result.returncode != 0
    assert 'no libcuflynx>= floor' in result.stdout and output == ''


@pytest.mark.unit
def test_the_executable_tests_get_the_floor_and_are_required():
    run = next(s for s in _job_with_floor_step()['steps']
               if 'test_cuflynx_executable.py' in s.get('run', ''))
    assert run['env']['CUFLYNX_LIBCUFLYNX_FLOOR'] == '${{ steps.floor.outputs.floor }}'
    assert run['env']['CUFLYNX_EXECUTABLE_REQUIRED'] == '1'
