"""The generator's CellML resources must be reachable as *package data*, not as a repo path.

A wheel that carries only ``.py`` files imports fine and then fails at the first
``generate_with_new_architecture()`` call, because the generator has no skeleton to start from
(issue #432). Locating it through ``importlib.resources`` is what makes it resolve identically
from a checkout, an editable install and an installed (or zipped) wheel -- so these tests go
through the same accessors the generator does, and read the bytes. libcuflynx ships no modules:
they come from the pinned physiome-modules release.
"""
import json
import os
import pathlib
import subprocess
import sys
import tarfile
import zipfile

import pytest

from libcuflynx.utilities.mpi_utils import launcher_environment
from libcuflynx.utilities.package_resources import (
    generator_resource,
    generator_resource_path,
    generator_template,
    package_data_file,
)

# All that generators/resources holds: the skeleton of every generated model, and its units.
_SHIPPED = ('base_script.cellml', 'units.cellml')

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.mark.unit
@pytest.mark.parametrize('filename', _SHIPPED)
def test_generator_resource_is_readable(filename):
    """Resolve a generator resource through importlib.resources and read it."""
    resource = generator_resource(filename)
    assert resource.is_file(), f'{filename} is missing from the package'
    assert '<model' in resource.read_text(encoding='utf-8'), f'{filename} does not look like CellML'


@pytest.mark.unit
def test_generators_resources_hold_no_modules():
    """The module library is physiome-modules, not package data."""
    names = {entry.name for entry in generator_resource('.').iterdir()
             if not entry.name.startswith(('.', '__'))}
    assert names == set(_SHIPPED)


@pytest.mark.unit
def test_generator_resource_path_is_a_real_file():
    """The consumers that pass a path on need a real file, not a Traversable."""
    for filename in _SHIPPED:
        path = generator_resource_path(filename)
        assert os.path.isfile(path), path
        with open(path) as rf:
            assert rf.read(1)


@pytest.mark.unit
def test_generator_uses_the_packaged_base_script():
    """The generator's own lookup must land in the package, not in a sibling checkout."""
    from libcuflynx.utilities.module_library import ModuleSources

    sources = ModuleSources({})
    assert os.path.samefile(sources.base_script, generator_resource_path('base_script.cellml'))


@pytest.mark.unit
def test_other_shipped_data_is_readable():
    """The rest of the non-Python payload the wheel now carries."""
    for template in ('model0d.h.j2', 'model0d.cpp.j2', 'main0d.cpp.j2', 'CMakeLists.txt.j2',
                     'solver_init.j2', 'pipes.j2', 'io.j2',
                     'api_provider.h.j2', 'api_provider.cpp.j2', 'api_test_driver.cpp.j2'):
        assert generator_template(template).read_text(encoding='utf-8'), template
    example = package_data_file('libcuflynx.scripts', 'example_data',
                                'example_data_for_conversion.csv')
    assert example.is_file()
    assert example.read_text(encoding='utf-8').splitlines()[0]


# ---------------------------------------------------------------------------
# The wheel itself
# ---------------------------------------------------------------------------
# Everything above resolves package data against *this checkout*, where the files exist
# whether or not `pyproject.toml` says to ship them. Delete the whole
# [tool.setuptools.package-data] block and every assertion above still passes, while
# `pip install libcuflynx` gets a wheel with zero .cellml in it -- which is issue #432
# exactly, unfixed and green. So one test has to look inside a built artefact.


def _hook(destination, hook, cwd):
    """Run one setuptools PEP 517 hook in a subprocess and return the artefact it wrote.

    Calls the hook directly rather than running ``python -m build``: build creates an
    isolated venv and downloads the build requirements over the network, and none of that
    changes what ends up inside the archive. This is the same hook build would invoke,
    using the interpreter already running the suite.
    """
    program = (
        "import sys\n"
        "from setuptools import build_meta\n"
        "sys.stdout.write(getattr(build_meta, sys.argv[1])(sys.argv[2]))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", program, hook, str(destination)],
        cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        universal_newlines=True, timeout=900, env=launcher_environment(os.environ),
    )
    assert result.returncode == 0, f'{hook} failed:\n{result.stderr}'
    artefact = pathlib.Path(destination) / result.stdout.strip().splitlines()[-1]
    assert artefact.is_file(), artefact
    return artefact


def _build_wheel(destination):
    """Build an sdist, unpack it, and build the wheel from *that*.

    The indirection is the point, and it is what ``python -m build`` does by default. A
    wheel built in the checkout reuses whatever ``build/lib`` a previous build left behind,
    so a package-data entry deleted from pyproject.toml would still appear in the archive
    and this test would pass on a stale directory. Building from a freshly unpacked sdist
    has no history to inherit -- and it checks the sdist carries the data files too, which
    is the other half of "what gets published".
    """
    sdist = _hook(destination, 'build_sdist', _REPO_ROOT)
    unpacked = pathlib.Path(destination) / 'unpacked'
    with tarfile.open(sdist) as archive:
        archive.extractall(str(unpacked))
    roots = [p for p in unpacked.iterdir() if p.is_dir()]
    assert len(roots) == 1, roots
    return _hook(destination, 'build_wheel', roots[0])


@pytest.mark.slow
def test_the_built_wheel_carries_the_data_files_and_not_the_dead_code(tmp_path):
    """The payload `pip install libcuflynx` actually receives."""
    with zipfile.ZipFile(_build_wheel(tmp_path)) as archive:
        names = set(archive.namelist())

    # The skeleton and units the generator starts from, and no modules (physiome-modules has them).
    assert sorted(n for n in names if n.startswith('libcuflynx/generators/resources/')) == [
        'libcuflynx/generators/resources/base_script.cellml',
        'libcuflynx/generators/resources/units.cellml']
    # The C++ templates the generator renders for model_type: cpp.
    assert 'libcuflynx/generators/cpp/templates/model0d.cpp.j2' in names
    assert 'libcuflynx/generators/cpp/templates/main0d.cpp.j2' in names
    # Example input for example_format_obs_data_json_file(), which is itself shipped.
    assert any(n.startswith('libcuflynx/scripts/example_data/') and n.endswith('.csv')
               for n in names), sorted(n for n in names if 'example_data' in n)

    # The JSON Schemas of the module array, module config, obs_data and params_for_id files.
    assert 'libcuflynx/schemas/physiome_schemas/module_array.schema.json' in names
    assert 'libcuflynx/schemas/physiome_schemas/module_config.schema.json' in names
    assert 'libcuflynx/schemas/physiome_schemas/parameters.schema.json' in names
    assert 'libcuflynx/schemas/physiome_schemas/pin.json' in names
    assert 'libcuflynx/schemas/obs_data.schema.json' in names
    assert 'libcuflynx/schemas/params_for_id.schema.json' in names
