"""
The template-based C++ generator (model_type: cpp, libcuflynx/generators/cpp).

Unit tests check the api blocks that describe couplings; the slow integration tests generate
models, build them with CMake and run them. Builds are skipped when CMake (or, for CVODE models,
SUNDIALS) is not available -- set SUNDIALS_DIR to a SUNDIALS install prefix if it is not found
automatically.
"""
import copy
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile

import numpy as np
import pytest
import yaml

from libcuflynx.generators.cpp.api import APIConfigError, resolve_process_apis, validate_api_block, unit_factor

import _module_library as module_library


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------

def _coupling_entries(resolved=True):
    """The module library's coupling module configs; with resolved=True each consumer that names
    a process carries that process's channels, as after the configs load."""
    entries = module_library.library_config_entries('coupling')
    if resolved:
        resolve_process_apis([((e['module_type'], e['module_subtype']), e['api']) for e in entries if 'api' in e])
    return entries


def _fv1d_api(resolved=True):
    return next(e['api'] for e in _coupling_entries(resolved) if e['module_type'] == 'FV1D_vessel')


def _fv1d_solver_api():
    return next(e['api'] for e in _coupling_entries(False) if e['module_type'] == 'FV1D_solver')


def _generation_inputs(user_inputs_dir, resources_src, tmp_path, file_prefix, solver, **extra):
    """user inputs for one generation, with the resources copied so nothing is written into the
    repository's resources/ (the 1D split writes derived module arrays next to its input)."""
    with open(os.path.join(user_inputs_dir, 'user_inputs.yaml')) as f:
        d = yaml.safe_load(f)
    for k in ['user_inputs_path_override', 'resources_dir', 'generated_models_dir',
              'param_id_output_dir', 'param_id_obs_path']:
        d.pop(k, None)
    resources = tmp_path / 'resources'
    resources.mkdir(parents=True, exist_ok=True)
    for name in os.listdir(resources_src):
        if name.startswith(file_prefix + '_'):
            shutil.copy(os.path.join(resources_src, name), resources)
    d.update({
        'file_prefix': file_prefix,
        'input_param_file': f'{file_prefix}_parameters.json',
        'model_type': 'cpp',
        'couple_to_1d': False,
        'solver_info': {'solver': solver, 'dt_solver': 1e-4, 'MaximumNumberOfSteps': 5000},
        'resources_dir': str(resources),
        'generated_models_dir': str(tmp_path / 'generated_models'),
    })
    d.update(extra)
    return d


def _cmake_build(src_dir, build_dir, *extra_args):
    """Configure and build; skip the test if CMake or SUNDIALS is missing."""
    if shutil.which('cmake') is None:
        pytest.skip('cmake not available')
    args = ['cmake', '-S', str(src_dir), '-B', str(build_dir), *extra_args]
    if os.environ.get('SUNDIALS_DIR'):
        args.append(f"-DSUNDIALS_DIR={os.environ['SUNDIALS_DIR']}")
    cfg = subprocess.run(args, capture_output=True, text=True)
    if cfg.returncode != 0:
        if 'SUNDIALS (CVODE) was not found' in cfg.stdout + cfg.stderr:  # CMakeLists.txt.j2's message
            pytest.skip('SUNDIALS not found by CMake (set SUNDIALS_DIR)')
        pytest.fail(f'cmake configure failed:\n{cfg.stdout}\n{cfg.stderr}')
    build = subprocess.run(['cmake', '--build', str(build_dir), '-j', '4'], capture_output=True, text=True)
    assert build.returncode == 0, f'build failed:\n{build.stdout}\n{build.stderr}'
    assert 'warning' not in build.stdout.lower(), build.stdout


def _nlohmann_json_source(coupler_src):
    """The nlohmann/json sources the coupler's CMakeLists.txt downloads (its URL and SHA256),
    downloaded once into ``$XDG_CACHE_HOME/libcuflynx-tests`` (default ``~/.cache``) and
    extracted there; the test is skipped only when that download fails."""
    import hashlib
    import tarfile
    import urllib.request
    cmake = open(os.path.join(coupler_src, 'CMakeLists.txt')).read()
    url = re.search(r'URL (\S+)', cmake).group(1)
    sha256 = re.search(r'URL_HASH SHA256=(\w+)', cmake).group(1)
    cache = os.path.join(os.environ.get('XDG_CACHE_HOME') or os.path.expanduser('~/.cache'),
                         'libcuflynx-tests', f'nlohmann_json-{sha256[:12]}')
    source = os.path.join(cache, 'json')
    if os.path.isfile(os.path.join(source, 'CMakeLists.txt')):
        return source
    os.makedirs(cache, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
    except OSError as e:  # URLError, timeouts, no network
        pytest.skip(f'nlohmann_json could not be downloaded from {url}: {e}')
    assert hashlib.sha256(data).hexdigest() == sha256, f'{url} does not match its SHA256'
    staging = tempfile.mkdtemp(dir=cache)
    archive = os.path.join(staging, 'json.tar.xz')
    with open(archive, 'wb') as f:
        f.write(data)
    with tarfile.open(archive) as tar:
        tar.extractall(staging)
    try:
        os.replace(os.path.join(staging, 'json'), source)
    except OSError:  # another process extracted it first
        pass
    shutil.rmtree(staging, ignore_errors=True)
    return source


def _run_coupled(cpp_dir, tmp_path, timeout=900):
    """Build the generated 0D model and the coupler, then run the coupler with the generated
    coupler_config.json (it launches main0d and the FV 1D solver). Returns the coupler's log."""
    _cmake_build(cpp_dir, cpp_dir / 'build')
    coupler_src = _COUPLER_SRC
    if not os.path.isfile(os.path.join(coupler_src, 'coupler.cpp')):
        pytest.skip('coupler sources need a source checkout')
    _cmake_build(coupler_src, tmp_path / 'coupler_build',
                 f'-DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON={_nlohmann_json_source(coupler_src)}')
    # The 0D model on its own first, so a solver/build problem is reported as such rather than
    # as a hung coupler (which waits on its pipes for ever if a child process dies).
    alone = subprocess.run([str(cpp_dir / 'build' / 'main0d'), '-tEnd', '0.1', '-tSave', '0',
                            '-outDir', str(tmp_path / 'standalone_out')],
                           capture_output=True, text=True, timeout=120)
    assert alone.returncode == 0, (alone.stdout + alone.stderr)[-3000:]

    log_path = tmp_path / 'coupler.log'
    with open(log_path, 'w') as log_file:
        proc = subprocess.Popen([str(tmp_path / 'coupler_build' / 'coupler'), str(cpp_dir / 'coupler_config.json')],
                                stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            returncode = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)  # the coupler and the 0D/1D processes it launched
            proc.wait()
            returncode = None
    log = log_path.read_text(errors='replace')
    tail = '\n'.join(log.splitlines()[-80:])
    assert returncode is not None, f'coupled run timed out; last output:\n{tail}'
    assert returncode == 0, tail
    assert 'Both processes terminated successfully with status codes : 0 0' in log, tail
    return log


def _load_output(path):
    header = open(path).readline().lstrip('#').split(';')
    cols = {}
    for i, item in enumerate(header):
        if ':' in item:
            cols[item.split(':', 1)[1].split('[')[0].strip()] = i
    return cols, np.loadtxt(path, ndmin=2)


_COUPLER_SRC = os.path.join(os.path.dirname(__file__), '..', 'src', 'libcuflynx', 'coupler')


@pytest.mark.parametrize('error', ['FetchContent of nlohmann_json: bad option',
                                   'SUNDIALS::cvode has no such property'])
def test_a_configure_error_naming_a_dependency_fails_the_test(tmp_path, error):
    """Only a missing SUNDIALS or a failed nlohmann/json download skips a build; any other
    configure error fails, whatever it names."""
    if shutil.which('cmake') is None:
        pytest.skip('cmake not available')
    (tmp_path / 'CMakeLists.txt').write_text(
        'cmake_minimum_required(VERSION 3.16)\nproject(p LANGUAGES NONE)\n'
        f'message(FATAL_ERROR "{error}")\n')
    with pytest.raises(BaseException) as outcome:  # a skip is a BaseException too
        _cmake_build(tmp_path, tmp_path / 'build')
    assert outcome.type is pytest.fail.Exception, outcome.value


def test_nlohmann_json_download_failure_skips_and_a_cached_copy_is_reused(tmp_path, monkeypatch):
    import urllib.error
    import urllib.request

    def offline(*args, **kwargs):
        raise urllib.error.URLError('offline')
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path))
    monkeypatch.setattr(urllib.request, 'urlopen', offline)
    with pytest.raises(pytest.skip.Exception, match='could not be downloaded'):
        _nlohmann_json_source(_COUPLER_SRC)
    sha = re.search(r'SHA256=(\w+)', open(os.path.join(_COUPLER_SRC, 'CMakeLists.txt')).read())
    cached = tmp_path / 'libcuflynx-tests' / f'nlohmann_json-{sha.group(1)[:12]}' / 'json'
    cached.mkdir(parents=True)
    (cached / 'CMakeLists.txt').write_text('')
    assert _nlohmann_json_source(_COUPLER_SRC) == str(cached)


# ---------------------------------------------------------------------------------------------
# unit: api blocks
# ---------------------------------------------------------------------------------------------

@pytest.mark.unit
def test_library_fv1d_api_blocks_are_valid():
    entries = module_library.library_config_entries('coupling')
    apis = [e for e in entries if 'api' in e]
    assert {(e['module_type'], e['module_subtype']) for e in apis} >= {('FV1D_vessel', 'vp'), ('FV1D_volume_sum', 'nn'),
                                                                ('FV1D_solver', 'nn')}
    for e in apis:
        assert e['module_format'] == 'external_api' or e['module_type'] == 'FV1D_volume_sum'
        assert validate_api_block(e['api'], e['module_type'])
    # the pipes are written down once, in the process; every consumer names it
    for e in apis:
        if e['api']['role'] == 'consumer':
            assert e['api']['process'] == 'FV1D_solver' and 'channels' not in e['api']
    resolve_process_apis([((e['module_type'], e['module_subtype']), e['api']) for e in apis])
    solver = next(e['api'] for e in apis if e['module_type'] == 'FV1D_solver')
    for e in apis:
        if e['api']['role'] == 'consumer':
            assert e['api']['channels'] == solver['channels']
            assert e['api']['process_api'] is solver


@pytest.mark.unit
@pytest.mark.parametrize('mutate, message', [
    (lambda a: a.pop('program'), "needs a 'program'"),
    (lambda a: a.update(coordinator='scheduler'), "needs a 'coordinator'"),
    (lambda a: a.update(transport='cpp_class'), "must use transport 'named_pipe'"),
    (lambda a: a.update(calls=[]), 'lists no calls'),
    (lambda a: a['channels'].clear(), "needs a 'channels' dict"),
])
def test_malformed_process_blocks_are_rejected(mutate, message):
    api = copy.deepcopy(_fv1d_solver_api())
    assert validate_api_block(api)
    mutate(api)
    with pytest.raises(APIConfigError, match=message):
        validate_api_block(api)


@pytest.mark.unit
def test_consumer_must_name_an_existing_process():
    consumer = copy.deepcopy(_fv1d_api(resolved=False))
    consumer['process'] = 'no_such_solver'
    with pytest.raises(APIConfigError, match="names process 'no_such_solver'"):
        resolve_process_apis([(('FV1D_vessel', 'vp'), consumer), (('FV1D_solver', 'nn'), _fv1d_solver_api())])
    # a call on a channel the process doesn't have is caught once the channels are known
    consumer = copy.deepcopy(_fv1d_api(resolved=False))
    consumer['calls'][0]['channel'] = 'nowhere'
    with pytest.raises(APIConfigError, match='undeclared channel'):
        resolve_process_apis([(('FV1D_vessel', 'vp'), consumer), (('FV1D_solver', 'nn'), _fv1d_solver_api())])


@pytest.mark.unit
@pytest.mark.parametrize('mutate, message', [
    (lambda a: a.pop('transport'), "missing 'transport'"),
    (lambda a: a.update(role='both'), 'api role'),
    (lambda a: a['calls'][0].update(when='sometimes'), "unknown 'when'"),
    (lambda a: a['calls'][0].update(channel='nowhere'), 'undeclared channel'),
    (lambda a: a['channels']['dt'].pop('recv'), 'has no recv pipe'),
])
def test_malformed_api_blocks_are_rejected(mutate, message):
    api = copy.deepcopy(_fv1d_api())
    mutate(api)
    with pytest.raises(APIConfigError, match=message):
        validate_api_block(api)


@pytest.mark.unit
def test_fv1d_api_matches_the_coupler_and_1d_solver():
    """The api block only describes the 0D side of the pipe protocol; the coupler (C++) and the
    FV 1D solver (Python) hard-code their side. Catch the two drifting apart."""
    src = os.path.join(os.path.dirname(__file__), '..', 'src', 'libcuflynx')
    coupler = os.path.join(src, 'coupler', 'coupler.cpp')
    if not os.path.isfile(coupler):
        pytest.skip('coupler sources need a source checkout')
    coupler_src = open(coupler).read()
    main1d_src = open(os.path.join(src, 'solver1d', 'main1D.py')).read()
    api = _fv1d_solver_api()
    for channel in api['channels'].values():
        for direction in ('send', 'recv'):
            if direction in channel:
                name = channel[direction].replace('{i}', '')
                assert f'"{name}"' in coupler_src, f'{name} is not a pipe the coupler creates'
    assert f"DATA_LENGTH = {api['message_length']}" in main1d_src


@pytest.mark.unit
def test_readable_names_match_the_python_generator():
    """C index names and Python attribute names come from the same scheme."""
    from libcuflynx.generators.naming import build_symbols, make_identifier
    from libcuflynx.generators.PythonGenerator import PythonGenerator
    pairs = [('heart_module', 'q_lv'), ('parameters', 'R-T 1'), ('heart_module', 'q_lv'), ('1st', 'x')]
    assert build_symbols(pairs) == ['heart_module_q_lv', 'parameters_r_t_1', 'heart_module_q_lv_2', 'n_1st_x']
    assert make_identifier('') == 'unnamed'
    infos = [{'component': c, 'name': n} for c, n in pairs]
    _, attrs = PythonGenerator._build_qualified_symbols(PythonGenerator.__new__(PythonGenerator), infos)
    assert [attrs[i] for i in range(len(pairs))] == build_symbols(pairs)


@pytest.mark.unit
def test_api_unit_factors():
    assert unit_factor({'api_units': 'mmHg'}) == pytest.approx(133.322387415)
    assert unit_factor({'api_units': 'ml'}) == pytest.approx(1e-6)
    assert unit_factor({'api_units': 'ml', 'factor': 2.0}) == 2.0
    with pytest.raises(APIConfigError):
        unit_factor({'api_units': 'furlongs'})


@pytest.mark.unit
def test_cvode_solver_init_supports_sundials_5_to_7():
    from libcuflynx.generators.cpp.generator import CVS0DCppGenerator
    gen = CVS0DCppGenerator.__new__(CVS0DCppGenerator)
    gen.solver, gen.reltol, gen.abstol, gen.dtSolver, gen.nMaxSteps = 'CVODE', 1e-7, 1e-9, 1e-4, 5000
    emitted = gen._build_solver_init_function()
    assert 'SUNDIALS_VERSION_MAJOR >= 7' in emitted
    assert 'SUNContext_Create(SUN_COMM_NULL' in emitted
    assert 'CVodeCreate(CV_BDF)' in emitted  # SUNDIALS 5, no context
    assert 'applySolverSettings();' in emitted and 'CVodeSetMaxStep(solver, maxStep)' in emitted


# ---------------------------------------------------------------------------------------------
# integration: generate, build, run
# ---------------------------------------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize('model_type,solver', [('cellml', 'CVODE_myokit'), ('python', 'solve_ivp')])
def test_delay_info_is_refused_outside_cpp(user_inputs_dir, resources_dir, tmp_path, model_type,
                                           solver):
    """Only the C++ generator implements delay_info; the others would generate the delayed
    variable equal to the undelayed one, so generation stops and says why."""
    from libcuflynx.errors import CAInputError
    from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture
    inp = _generation_inputs(user_inputs_dir, resources_dir, tmp_path, 'delay_test', solver,
                             pre_time=0.0, sim_time=3.0, dt=0.01, model_type=model_type,
                             solver_info={'solver': solver})
    with pytest.raises(CAInputError, match=r"delay_info.*\"delay\".*model_type: cpp"):
        generate_with_new_architecture(False, inp)


def test_delay_model_builds_and_delays_exactly(user_inputs_dir, resources_dir, tmp_path):
    """delay_info -> an external variable filled from a time-stamped history (RK4, no SUNDIALS)."""
    from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture
    inp = _generation_inputs(user_inputs_dir, resources_dir, tmp_path, 'delay_test', 'RK4',
                             pre_time=0.0, sim_time=3.0, dt=0.01)
    inp['solver_info']['dt_solver'] = 1e-3
    assert generate_with_new_architecture(False, inp)
    cpp_dir = tmp_path / 'generated_models' / 'delay_test'
    for name in ('model0d_core.c', 'model0d_core.h', 'model0d.h', 'model0d.cpp', 'main0d.cpp', 'CMakeLists.txt'):
        assert (cpp_dir / name).is_file(), name
    # readable: named indices in the libCellML code and in the wrapper, no bare numbers
    header = (cpp_dir / 'model0d_core.h').read_text()
    assert 'S_delay_module_v = 0,' in header and '} StateIndex;' in header and '} VariableIndex;' in header
    core = (cpp_dir / 'model0d_core.c').read_text()
    compute = core[core.index('void initialiseVariables'):]
    assert 'rates[S_delay_module_v]' in compute
    assert 'externalVariable(voi, states, rates, variables, V_delay_module_v_delay)' in compute
    assert not re.search(r'\b(states|rates|variables)\[\d+\]', compute)
    wrapper = (cpp_dir / 'model0d.cpp').read_text()
    assert 'setExternal(V_delay_module_v_delay, ' in wrapper
    _cmake_build(cpp_dir, cpp_dir / 'build')
    out = tmp_path / 'out'
    run = subprocess.run([str(cpp_dir / 'build' / 'main0d'), '-outDir', str(out)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr

    cs, s = _load_output(out / 'sol0D_states.txt')
    cv, v = _load_output(out / 'sol0D_variables.txt')
    t, V = s[:, 0], s[:, cs['delay/V']]
    V_delay = v[:, cv['delay/V_delay']]
    later = t > 0.6
    assert np.max(np.abs(V_delay[later] - np.interp(t[later] - 0.5, t, V))) < 1e-9
    assert np.ptp(V) > 1.0


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize('solver_row', [True, False], ids=['with_FV1D_solver_row', 'without_FV1D_solver_row'])
def test_coupled_fv1d_generation_fills_connection_info(user_inputs_dir, resources_dir, tmp_path, solver_row):
    """The FV1D api block reproduces the connection info the previous generator wrote for
    aortic_bif_hybrid_V1 (two terminals receiving pressure from 1D, sending their inflow state),
    and the FV1D_solver process block gives the coupler's configuration. The FV1D_solver row is
    optional: hybrid arrays written before it existed still get a coupler_config.json."""
    import sys
    from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture
    cpp_dir = tmp_path / 'cpp'
    ini = tmp_path / '1d' / 'run000' / 'input.ini'
    inp = _generation_inputs(user_inputs_dir, resources_dir, tmp_path, 'aortic_bif_hybrid_V1', 'CVODE',
                             couple_to_1d=True, create_main_0d=True, generate_1d=True, solver_1d_type='py',
                             cpp_generated_models_dir=str(cpp_dir), cpp_1d_model_config_path=str(ini),
                             pre_time=1.0, sim_time=2.0, coupler_pipe_dir=str(tmp_path / 'pipes'))
    array = tmp_path / 'resources' / 'aortic_bif_hybrid_V1_module_array.csv'
    assert 'FV1D_solver' in array.read_text()
    if not solver_row:
        array.write_text(''.join(l for l in array.read_text().splitlines(True) if not l.startswith('FV1D_solver')))
    assert generate_with_new_architecture(False, inp)
    with open(cpp_dir / 'aortic_bif_hybrid_V1_coupler1d0d.json') as f:
        info = json.load(f)
    assert list(info) == ['1', '2']
    # each terminal's inlet pressure is an external variable: its index in the one variables array
    core = (cpp_dir / 'model0d_core.c').read_text()
    names = re.findall(r'\{"(\w+)", "\w*", "\w+", \w+\}', core[core.index('VARIABLE_INFO[]'):])
    for key, external, port_idx in (('1', 'u_in_terminal_1', 1), ('2', 'u_in_terminal_2', 4)):
        assert info[key]['cellml_idx'] == names.index(external)
        assert info[key]['port_idx'] == port_idx
        assert info[key]['port_state0_or_var1'] == 0
        assert info[key]['cellml_bc_flow0_or_press1'] == 1
        assert info[key]['R_T_variable_idx'] == -1
        assert 'port_volume_sum' not in info[key]
    source = (cpp_dir / 'model0d.cpp').read_text()
    assert 'zero_to_parent_dt' in source and 'parent_to_zero_2' in source
    # no volume sum in this model, so the volume pipe (which the coupler would not create) is not opened
    assert 'parent_to_zero_vol' not in source

    with open(cpp_dir / 'coupler_config.json') as f:
        config = json.load(f)
    assert config['networkName'] == 'aortic_bif_hybrid_V1'
    assert config['inputFold'] == str(cpp_dir) + '/'
    assert config['ODEsolver'] == 'CVODE'
    assert config['T0'] == pytest.approx(1.1)        # the global period T of the model
    assert config['nCC'] == 3                        # whole periods covering pre_time + sim_time = 3 s
    assert config['tmp_pipe_path'] == str(tmp_path / 'pipes') + '/'
    assert config['solver0d_path'] == str(cpp_dir / 'build' / 'main0d')
    assert config['python_path'] == sys.executable
    assert config['solver1d_path'].endswith(os.path.join('solver1d', 'main1D.py'))
    assert os.path.isfile(config['solver1d_path'])
    assert config['initFile_sim1d_path'] == str(ini)
    # main0d, run without the coupler, defaults to the same run length
    main = (cpp_dir / 'main0d.cpp').read_text()
    assert 'double T0 = 1.1;' in main and 'int nCC = 3;' in main


@pytest.mark.integration
def test_coupled_fv1d_model_with_a_volume_sum_generates(user_inputs_dir, resources_dir, tmp_path):
    """A volume_sum over 1D vessels: the 1D split replaces them with an FV1D_volume_sum row
    (volume_sum_1D) whose q_sum the 1D solver sends through the volume pipe. q_sum is a term of the
    multiport sum and an external variable, so it needs no value in the parameters file."""
    from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture
    cpp_dir = tmp_path / 'cpp'
    inp = _generation_inputs(user_inputs_dir, resources_dir, tmp_path, 'aortic_bif_hybrid_V1', 'CVODE',
                             couple_to_1d=True, create_main_0d=True, generate_1d=True, solver_1d_type='py',
                             cpp_generated_models_dir=str(cpp_dir),
                             cpp_1d_model_config_path=str(tmp_path / '1d' / 'run000' / 'input.ini'),
                             pre_time=0.0, sim_time=1.1, coupler_pipe_dir=str(tmp_path / 'pipes'))
    array = tmp_path / 'resources' / 'aortic_bif_hybrid_V1_module_array.csv'
    rows = []
    for line in array.read_text().splitlines():
        fields = line.split(',')
        if fields[2] == 'FV1D_vessel':
            fields[4] = (fields[4].strip() + ' volume_sum').strip()
        rows.append(','.join(fields))
    rows.append('volume_sum,ArgusUNPUBLISHED_v01,volume_sum,parent daughter_1 daughter_2,')
    array.write_text('\n'.join(rows) + '\n')
    assert 'q_sum' not in (tmp_path / 'resources' / 'aortic_bif_hybrid_V1_parameters.json').read_text()

    assert generate_with_new_architecture(False, inp)
    with open(cpp_dir / 'aortic_bif_hybrid_V1_coupler1d0d.json') as f:
        info = json.load(f)
    volume = [entry for entry in info.values() if entry.get('port_volume_sum') == 1]
    assert len(volume) == 1
    core = (cpp_dir / 'model0d_core.c').read_text()
    names = re.findall(r'\{"(\w+)", "\w*", "\w+", \w+\}', core[core.index('VARIABLE_INFO[]'):])
    assert volume[0]['cellml_idx'] == names.index('q_sum_volume_sum_1D')
    assert '{"q_sum_volume_sum_1D", "m3", "parameters", EXTERNAL}' in core
    assert 'variables[V_multiport_sum_volume_sum_q_q] = variables[V_parameters_q_sum_volume_sum_1d];' in core
    source = (cpp_dir / 'model0d.cpp').read_text()
    assert 'parent_to_zero_vol' in source
    assert 'setExternal(V_parameters_q_sum_volume_sum_1d, msg[0]);' in source


@pytest.mark.integration
def test_a_coupled_model_with_a_supermodule_generates(user_inputs_dir, resources_dir, tmp_path):
    """cvs_model_with_arm_hybrid's heart is a supermodule: the 1D split's 0D part holds its
    expanded submodules (heart__lv), which the generator takes as they are."""
    from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture
    cpp_dir = tmp_path / 'gen' / 'cpp'
    inp = _generation_inputs(user_inputs_dir, resources_dir, tmp_path, 'cvs_model_with_arm_hybrid', 'CVODE',
                             couple_to_1d=True, create_main_0d=True, generate_1d=True, solver_1d_type='py',
                             cpp_generated_models_dir=str(cpp_dir),
                             cpp_1d_model_config_path=str(tmp_path / '1d' / 'run000' / 'input.ini'),
                             pre_time=0.0, sim_time=1.0, coupler_pipe_dir=str(tmp_path / 'pipes'))
    assert generate_with_new_architecture(False, inp)
    assert 'heart__lv' in (cpp_dir / 'model0d_core.c').read_text()


@pytest.mark.integration
def test_coupled_model_writes_outputs_next_to_the_generated_cpp(user_inputs_dir, resources_dir, tmp_path):
    """Coupled to 1D, main0d's default output folder is simulation_outputs_cpp/ in the generated
    C++ models directory, as for an uncoupled model, never a folder above it."""
    from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture
    cpp_dir = tmp_path / 'gen' / 'cpp'
    inp = _generation_inputs(user_inputs_dir, resources_dir, tmp_path, 'aortic_bif_hybrid_V1', 'CVODE',
                             couple_to_1d=True, create_main_0d=True, generate_1d=True, solver_1d_type='py',
                             cpp_generated_models_dir=str(cpp_dir),
                             cpp_1d_model_config_path=str(tmp_path / '1d' / 'run000' / 'input.ini'),
                             pre_time=0.0, sim_time=1.1, coupler_pipe_dir=str(tmp_path / 'pipes'))
    assert generate_with_new_architecture(False, inp)
    main = (cpp_dir / 'main0d.cpp').read_text()
    assert f'std::string resFold = "{cpp_dir / "simulation_outputs_cpp"}/";' in main


@pytest.mark.integration
@pytest.mark.slow
def test_coupled_fv1d_simulation_runs(user_inputs_dir, resources_dir, tmp_path):
    """End to end: generate aortic_bif_hybrid_V1 (CVODE), build main0d and the coupler with CMake,
    and run one cardiac cycle coupled to the Python FV 1D solver, as configured by the generated
    coupler_config.json."""
    from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture
    cpp_dir = tmp_path / 'gen' / 'cpp'
    ini = tmp_path / '1d' / 'run000' / 'input.ini'
    # one period of T = 1.1 s; the pipe folder doesn't exist yet: the coupler creates it
    inp = _generation_inputs(user_inputs_dir, resources_dir, tmp_path, 'aortic_bif_hybrid_V1', 'CVODE',
                             couple_to_1d=True, create_main_0d=True, generate_1d=True, solver_1d_type='py',
                             cpp_generated_models_dir=str(cpp_dir), cpp_1d_model_config_path=str(ini),
                             dt=0.01, pre_time=0.0, sim_time=1.1, coupler_pipe_dir=str(tmp_path / 'pipes'))
    assert generate_with_new_architecture(False, inp)
    _run_coupled(cpp_dir, tmp_path)

    out0d = cpp_dir / 'simulation_outputs_cpp'
    cv, v = _load_output(out0d / 'sol0D_variables.txt')
    assert v.shape[0] > 50 and np.all(np.isfinite(v))
    u_in = v[:, cv['terminal_1/u_in']]           # pressure received from the 1D solver [Pa]
    assert 5e3 < np.max(u_in) < 3e4
    sol1d = np.genfromtxt(ini.parent / 'res' / 'sol1D_parent.txt')
    assert np.all(np.isfinite(sol1d))


def _short_coupled_run(cpp_dir, t0, n_cc=1, **settings):
    """Rewrite the generated coupler_config.json for a run of n_cc periods of t0 seconds."""
    path = cpp_dir / 'coupler_config.json'
    config = json.loads(path.read_text())
    config.update(T0=t0, nCC=n_cc, **settings)
    path.write_text(json.dumps(config))


@pytest.mark.integration
@pytest.mark.slow
def test_coupled_fv1d_run_survives_rejected_cvode_steps(user_inputs_dir, resources_dir, tmp_path):
    """cvs_model_with_arm_hybrid (the tutorial's hybrid model): CVODE rejects 0D step attempts
    inside the coupling steps from the first one on. Each rejected attempt is retried and must
    replace its own contribution to the 1D boundary fluxes; counted as well, the weights of the
    first step summed to 1.29 and the 1D solver stopped ("Sum of integration weights > 1")."""
    from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture
    cpp_dir = tmp_path / 'gen' / 'cpp'
    ini = tmp_path / '1d' / 'run000' / 'input.ini'
    inp = _generation_inputs(user_inputs_dir, resources_dir, tmp_path, 'cvs_model_with_arm_hybrid', 'CVODE',
                             couple_to_1d=True, create_main_0d=True, generate_1d=True, solver_1d_type='py',
                             cpp_generated_models_dir=str(cpp_dir), cpp_1d_model_config_path=str(ini),
                             dt=0.001, pre_time=0.0, sim_time=1.0, coupler_pipe_dir=str(tmp_path / 'pipes'))
    inp['solver_info'] = {'solver': 'CVODE', 'dt_solver': 0.001, 'MaximumNumberOfSteps': 5000}
    assert generate_with_new_architecture(False, inp)
    _short_coupled_run(cpp_dir, t0=0.01)  # about 50 coupling steps
    log = _run_coupled(cpp_dir, tmp_path, timeout=300)
    assert 'integration weights' not in log
    sol1d = np.genfromtxt(ini.parent / 'res' / 'sol1D_A_aorta_ascending_3.txt')
    assert sol1d.shape[0] > 5 and np.all(np.isfinite(sol1d))


@pytest.mark.integration
@pytest.mark.slow
def test_coupler_stops_when_a_solver_fails(user_inputs_dir, resources_dir, tmp_path):
    """A solver that dies leaves the other blocked on a pipe: the coupler stops it and exits
    non-zero instead of waiting for ever."""
    from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture
    cpp_dir = tmp_path / 'gen' / 'cpp'
    ini = tmp_path / '1d' / 'run000' / 'input.ini'
    inp = _generation_inputs(user_inputs_dir, resources_dir, tmp_path, 'aortic_bif_hybrid_V1', 'CVODE',
                             couple_to_1d=True, create_main_0d=True, generate_1d=True, solver_1d_type='py',
                             cpp_generated_models_dir=str(cpp_dir), cpp_1d_model_config_path=str(ini),
                             dt=0.01, pre_time=0.0, sim_time=1.1, coupler_pipe_dir=str(tmp_path / 'pipes'))
    assert generate_with_new_architecture(False, inp)
    # the "1D solver" exits with status 1 as soon as it starts
    _short_coupled_run(cpp_dir, t0=0.05, python_path=shutil.which('false'))
    with pytest.raises(AssertionError) as failed:
        _run_coupled(cpp_dir, tmp_path, timeout=120)
    message = str(failed.value)
    assert 'timed out' not in message
    assert 'the 1D solver failed (exit status 1); stopping the 0D solver' in message


@pytest.mark.integration
@pytest.mark.slow
def test_coupler_runs_the_1d_solver_in_the_configured_venv(user_inputs_dir, resources_dir, tmp_path,
                                                           monkeypatch):
    """The 1D solver runs with python_path's environment even when another python comes first on
    PATH: a venv's python is a symlink, and Python finds its venv from the argv[0] it is given."""
    import venv
    from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture
    cpp_dir = tmp_path / 'gen' / 'cpp'
    ini = tmp_path / '1d' / 'run000' / 'input.ini'
    inp = _generation_inputs(user_inputs_dir, resources_dir, tmp_path, 'aortic_bif_hybrid_V1', 'CVODE',
                             couple_to_1d=True, create_main_0d=True, generate_1d=True, solver_1d_type='py',
                             cpp_generated_models_dir=str(cpp_dir), cpp_1d_model_config_path=str(ini),
                             dt=0.01, pre_time=0.0, sim_time=1.1, coupler_pipe_dir=str(tmp_path / 'pipes'))
    assert generate_with_new_architecture(False, inp)
    env_dir = tmp_path / 'solver_venv'
    venv.EnvBuilder(symlinks=True, with_pip=False).create(env_dir)
    decoy = tmp_path / 'decoy_bin'
    decoy.mkdir()
    (decoy / 'python').symlink_to(os.path.realpath(sys.executable))
    monkeypatch.setenv('PATH', f"{decoy}{os.pathsep}{os.environ['PATH']}")
    prefix_file = tmp_path / 'solver_prefix.txt'
    fake_solver = tmp_path / 'record_prefix.py'
    fake_solver.write_text(f'import sys\nopen({str(prefix_file)!r}, "w").write(sys.prefix)\nsys.exit(1)\n')
    _short_coupled_run(cpp_dir, t0=0.05, python_path=str(env_dir / 'bin' / 'python'),
                       solver1d_path=str(fake_solver))
    with pytest.raises(AssertionError):
        _run_coupled(cpp_dir, tmp_path, timeout=120)
    assert os.path.realpath(prefix_file.read_text()) == os.path.realpath(env_dir)


@pytest.mark.integration
@pytest.mark.slow
def test_coupler_error_line_is_not_split_by_child_output(user_inputs_dir, resources_dir, tmp_path):
    """The coupler's children write to the same log as the coupler. Its error line is one write,
    so output that the children print at that moment cannot land inside it. The fake "1D solver"
    exits with status 1 while a background process it started floods the log with short writes."""
    from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture
    cpp_dir = tmp_path / 'gen' / 'cpp'
    ini = tmp_path / '1d' / 'run000' / 'input.ini'
    inp = _generation_inputs(user_inputs_dir, resources_dir, tmp_path, 'aortic_bif_hybrid_V1', 'CVODE',
                             couple_to_1d=True, create_main_0d=True, generate_1d=True, solver_1d_type='py',
                             cpp_generated_models_dir=str(cpp_dir), cpp_1d_model_config_path=str(ini),
                             dt=0.01, pre_time=0.0, sim_time=1.1, coupler_pipe_dir=str(tmp_path / 'pipes'))
    assert generate_with_new_architecture(False, inp)
    # the flood runs for as long as the coupler (this script's parent) is alive
    fake_solver = tmp_path / 'failing_solver_with_noisy_neighbour.sh'
    fake_solver.write_text('#!/bin/sh\n'
                           'coupler=$PPID\n'
                           '(while kill -0 "$coupler" 2>/dev/null; do echo FLOOD; done) &\n'
                           'sleep 0.3\n'
                           'exit 1\n')
    fake_solver.chmod(0o755)
    _short_coupled_run(cpp_dir, t0=0.05, python_path=str(fake_solver))
    with pytest.raises(AssertionError):
        _run_coupled(cpp_dir, tmp_path, timeout=120)
    log = (tmp_path / 'coupler.log').read_text(errors='replace')  # the whole log, not its tail
    assert 'FLOOD' in log
    assert 'Coupler :: Error :: the 1D solver failed (exit status 1); stopping the 0D solver.\n' in log


@pytest.mark.integration
@pytest.mark.slow
def test_provider_api_module_couples_through_ports(user_inputs_dir, resources_dir, tmp_path):
    """An external (api) module in the module array is coupled to a CellML module through
    matching ports: its api functions name its own port variables, which resolve to the CellML
    variables on the other end. The CellML model itself does not include it."""
    from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture
    ext_dir = tmp_path / 'external_modules'
    ext_dir.mkdir()
    probe = [{
        'module_type': 'api_probe', 'module_subtype': 'nn', 'module_format': 'external_api', 'component_file': '',
        'component_type': 'probe_api',
        'entrance_ports': [{'port_type': 'volume_port', 'variables': ['V_heart']}],
        'exit_ports': [], 'general_ports': [],
        'variables_and_units': [['V_heart', 'm3', 'access', 'variable']],
        'api': {'name': 'probe', 'role': 'provider', 'transport': 'cpp_class', 'namespace': 'probe',
                'class_name': 'Probe',
                'chamber_enum': {'type': 'probe::Chamber', 'header': 'probe/chambers.hpp',
                                 'values': {'H': {'volume': 'V_heart'}}},
                'functions': [{'name': 'get_heart_volume', 'kind': 'get', 'variable': 'V_heart', 'api_units': 'ml'},
                              {'name': 'get_aortic_pressure', 'kind': 'get', 'variable': 'aortic_root/u',
                               'api_units': 'mmHg'},
                              {'name': 'set_time', 'kind': 'time'},
                              {'name': 'solve_time_step', 'kind': 'step'}]},
    }]
    (ext_dir / 'probe_module_config.json').write_text(json.dumps(probe))
    inp = _generation_inputs(user_inputs_dir, resources_dir, tmp_path, '3compartment', 'CVODE',
                             pre_time=0.0, sim_time=1.0, dt=0.01, external_modules_dir=str(ext_dir))
    array = tmp_path / 'resources' / '3compartment_module_array.csv'
    lines = array.read_text().splitlines()
    lines = [(l.rstrip() + ' api_probe') if l.split(',')[0].strip() == 'heart' else l for l in lines]
    lines.append('api_probe, nn, api_probe, heart, ')
    array.write_text('\n'.join(lines) + '\n')

    assert generate_with_new_architecture(False, inp)
    model_dir = tmp_path / 'generated_models' / '3compartment'
    assert 'api_probe' not in (model_dir / '3compartment.cellml').read_text()
    source = (model_dir / 'circulation_api.cpp').read_text()
    assert '// heart/q_heart' in source
    assert '// aortic_root/u' in source
    header = (model_dir / 'circulation_api.h').read_text()
    assert 'class Probe' in header
    # the macro that takes the chamber enum from the other model's header is named for the api's
    # namespace, so the generated code depends only on the api block
    assert '#ifdef CVS_WITH_PROBE\n#include "probe/chambers.hpp"\n#endif' in header
    assert '#ifndef CVS_WITH_PROBE' in header
    assert header.count('#ifdef CVS_WITH_') == 1 and header.count('#ifndef CVS_WITH_') == 1
    _cmake_build(model_dir, model_dir / 'build')


@pytest.mark.unit
def test_converted_vessels_values_become_flat_globals_of_the_hybrid_model(resources_dir, tmp_path):
    """The 1D solver reads a 1D vessel's values by flat name (l_parent, E_K_tube_parent), and the
    hybrid model has no 0D vessel "parent" for a parent/l row to belong to."""
    from libcuflynx.scripts.convert_0d_to_1d import convert_0d_to_1d
    from libcuflynx.utilities.parameters_file import read_parameters_file
    zero = tmp_path / 'zero'
    zero.mkdir()
    for suffix in ('_module_array.csv', '_parameters.json'):
        shutil.copy(os.path.join(resources_dir, 'aortic_bif_0d' + suffix), zero)
    convert_0d_to_1d('aortic_bif', zero, 'aortic_bif_0d_parameters.json', tmp_path / 'hyb', ['parent'])
    doc = read_parameters_file(tmp_path / 'hyb' / 'aortic_bif_hybrid_parameters.json')
    assert 'parent' not in doc and 'K_tube_parent' not in doc
    assert {'l_parent', 'r_0_parent', 'E_K_tube_parent', 'K_m_K_tube_parent'} <= set(doc['global'])
    assert 'daughter_1' in doc and 'l_daughter_1' not in doc['global']


# The hybrid model is the 0D one with its three vessels moved to the FV 1D solver, so the two
# should give close (not identical) haemodynamics: the 1D vessels add wave propagation that a
# lumped vessel can't. Compared over the last of N_CYCLES periods.
N_CYCLES = 3
CONVERTED_VESSELS = ['parent', 'daughter_1', 'daughter_2']
# Measured (CVODE, 1D solver defaults): means equal (mass conservation; mean pressure = mean flow x
# terminal resistance), pulse amplitudes within 0.4 %, largest pointwise difference 3.6 % of the
# cycle's range. The tolerances leave room for solver and platform differences.
MEAN_TOL, PULSE_TOL, SHAPE_TOL = 0.02, 0.05, 0.10


def _last_cycle(path, names, t_start):
    cols, data = _load_output(path)
    keep = data[:, 0] >= t_start - 1e-9
    return data[keep, 0], {n: data[keep, cols[n]] for n in names}


@pytest.mark.integration
@pytest.mark.slow
def test_coupled_fv1d_model_stays_close_to_the_0d_model(user_inputs_dir, resources_dir, tmp_path):
    """aortic_bif_0d (all 0D) against the same model with its vessels converted to 1D by
    convert_0d_to_1d and run through the coupler with the generated coupler_config.json:
    terminal pressures and flows over the last period must stay close."""
    from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture
    from libcuflynx.scripts.convert_0d_to_1d import convert_0d_to_1d

    # the 0D model, generated and run on its own
    zero = tmp_path / 'zero'
    inp0 = _generation_inputs(user_inputs_dir, resources_dir, zero, 'aortic_bif_0d', 'CVODE', dt=0.01)
    T = 1.1  # the global period T in aortic_bif_0d_parameters.json
    t_end = N_CYCLES * T
    inp0.update(pre_time=0.0, sim_time=t_end)
    assert generate_with_new_architecture(False, inp0)
    cpp0 = zero / 'generated_models' / 'aortic_bif_0d'
    _cmake_build(cpp0, cpp0 / 'build')
    run0 = subprocess.run([str(cpp0 / 'build' / 'main0d'), '-tEnd', str(t_end), '-tSave', '0',
                           '-outDir', str(zero / 'out')], capture_output=True, text=True, timeout=600)
    assert run0.returncode == 0, (run0.stdout + run0.stderr)[-3000:]

    # the hybrid model: the vessels moved to 1D, plus the FV1D_solver row
    converted = tmp_path / 'converted'
    convert_0d_to_1d('aortic_bif', zero / 'resources', 'aortic_bif_0d_parameters.json', converted, CONVERTED_VESSELS)
    array = (converted / 'aortic_bif_hybrid_module_array.csv').read_text()
    assert 'FV1D_solver,FV1D_solver,nn' in array
    assert 'K_tube_parent' not in array
    # the 1D solver's artery/vein flag of each 1D vessel: a parameter of the hybrid model only
    from libcuflynx.utilities.parameters_file import (read_parameters_file, set_leaf,
                                                      write_parameters_file)
    hyb_params = converted / 'aortic_bif_hybrid_parameters.json'
    doc = read_parameters_file(hyb_params)
    for vessel in CONVERTED_VESSELS:
        set_leaf(doc, ['global', f'art_ven_type_{vessel}'],
                 {'value': '1', 'units': 'dimensionless', 'data_reference': 'user_defined'})
    write_parameters_file(hyb_params, doc)

    hyb = tmp_path / 'hyb'
    cpp_dir = hyb / 'gen' / 'cpp'
    ini = hyb / '1d' / 'run000' / 'input.ini'
    inph = _generation_inputs(user_inputs_dir, converted, hyb, 'aortic_bif_hybrid', 'CVODE',
                              couple_to_1d=True, create_main_0d=True, generate_1d=True, solver_1d_type='py',
                              cpp_generated_models_dir=str(cpp_dir), cpp_1d_model_config_path=str(ini),
                              dt=0.01, pre_time=0.0, sim_time=t_end, coupler_pipe_dir=str(hyb / 'pipes'))
    assert generate_with_new_architecture(False, inph)
    config = json.loads((cpp_dir / 'coupler_config.json').read_text())
    assert config['T0'] == pytest.approx(T) and config['nCC'] == N_CYCLES
    _run_coupled(cpp_dir, hyb, timeout=1800)

    # last period of each; the coupled main0d saves from (nCC - 2) T0
    t_start = (N_CYCLES - 1) * T
    names = ['terminal_1/u', 'terminal_2/u', 'terminal_1/v', 'terminal_2/v']
    t0d, zero_vals = _last_cycle(zero / 'out' / 'sol0D_states.txt', [n for n in names if n.endswith('/v')], t_start)
    _, zero_vars = _last_cycle(zero / 'out' / 'sol0D_variables.txt', [n for n in names if n.endswith('/u')], t_start)
    zero_vals.update(zero_vars)
    out_hyb = cpp_dir / 'simulation_outputs_cpp'
    thy, hyb_vals = _last_cycle(out_hyb / 'sol0D_states.txt', [n for n in names if n.endswith('/v')], t_start)
    _, hyb_vars = _last_cycle(out_hyb / 'sol0D_variables.txt', [n for n in names if n.endswith('/u')], t_start)
    hyb_vals.update(hyb_vars)
    # the pressure each terminal receives: from the daughter vessel in 0D, from the 1D solver here
    _, z_in = _last_cycle(zero / 'out' / 'sol0D_variables.txt', ['daughter_1/u'], t_start)
    _, h_in = _last_cycle(out_hyb / 'sol0D_variables.txt', ['terminal_1/u_in'], t_start)
    zero_vals['inlet pressure 1'] = z_in['daughter_1/u']
    hyb_vals['inlet pressure 1'] = h_in['terminal_1/u_in']

    report = {}
    for name in zero_vals:
        z, h = zero_vals[name], hyb_vals[name]
        assert np.all(np.isfinite(h)), name
        report[name] = {
            'mean_rel': abs(np.mean(h) - np.mean(z)) / abs(np.mean(z)),
            'ptp_rel': abs(np.ptp(h) - np.ptp(z)) / np.ptp(z),
            # shape: the hybrid trace resampled onto the 0D times, against the 0D cycle's range
            'max_rel': np.max(np.abs(np.interp(t0d, thy, h) - z)) / np.ptp(z),
        }
    print('\nhybrid vs 0D over the last period:')
    for name, r in report.items():
        print(f"  {name:18s} mean {r['mean_rel']:6.1%}  pulse {r['ptp_rel']:6.1%}  max diff / range {r['max_rel']:6.1%}")
    for name, r in report.items():
        assert r['mean_rel'] < MEAN_TOL, f"{name}: mean differs by {r['mean_rel']:.1%}"
        assert r['ptp_rel'] < PULSE_TOL, f"{name}: pulse differs by {r['ptp_rel']:.1%}"
        assert r['max_rel'] < SHAPE_TOL, f"{name}: largest difference is {r['max_rel']:.1%} of the 0D range"



@pytest.mark.unit
def test_cpp_generator_names_the_missing_variable_of_integration_of_a_model_with_an_unused_time():
    """The analyser's error on an algebraic model's unused time becomes the message that names
    CVODE_myokit; a model with a derivative still reports libCellML's own errors."""
    import types
    import libcellml
    from libcuflynx.generators.cpp.generator import CVS0DCppGenerator, CppGenerationError
    from libcuflynx.generators import kernel_ir
    import libcuflynx.utilities.libcellml_helper_funcs as cellml
    resources = os.path.join(os.path.dirname(__file__), 'test_inputs', 'derivations', 'derivations')
    generator = types.SimpleNamespace(DEBUG=False)

    def report(path):
        flat = cellml.flatten_model(cellml.parse_model(path, False), libcellml.Importer())
        analyser = libcellml.Analyser()
        analyser.analyseModel(flat)
        CVS0DCppGenerator._report_analyser_issues(generator, analyser, flat)

    with pytest.raises(CppGenerationError, match='no variable of integration.*CVODE_myokit'):
        report(os.path.join(resources, 'systemic_resistance_unused_time.cellml'))
    unused_time_with_a_state = os.path.join(str(tempfile.mkdtemp()), 'm.cellml')
    with open(os.path.join(resources, 'systemic_resistance_unused_time.cellml')) as f:
        text = f.read()
    with open(unused_time_with_a_state, 'w') as f:
        f.write(text.replace(
            '<variable name="R" units="J_s_per_m6"/>',
            '<variable name="R" units="J_s_per_m6"/>\n    <variable name="x" units="Pa" initial_value="1"/>'
            '\n    <variable name="t" units="second"/>').replace(
            '</math>', '<apply><eq/><apply><diff/><bvar><ci>t</ci></bvar><ci>x</ci></apply>'
            '<ci>MAP</ci></apply></math>'))
    with pytest.raises(CppGenerationError, match='libCellML analyser errors'):
        report(unused_time_with_a_state)
    with pytest.raises(CppGenerationError, match="(?s)libCellML analyser errors:.*type of variable 'Q'"):
        report(os.path.join(resources, 'algebraic_undefined_input.cellml'))
    with pytest.raises(CppGenerationError, match='(?s)libCellML analyser errors:.*The model is null'):
        report(os.path.join(resources, 'state_with_undeclared_units.cellml'))
