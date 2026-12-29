"""``cuflynx-generate-pipeline`` writes a folder that reproduces a configuration.

The thing worth testing is not that files appear but that the folder is *movable*:
every input copied in, every path in the yaml relative to the bundle, and none of
the absolute directories that describe the machine it was written on left behind.
A bundle that only runs where it was made looks identical until someone unpacks it
somewhere else.
"""
import ast
import os
import textwrap

import pytest
import yaml

from libcuflynx.scripts import generate_pipeline_script as gps
from libcuflynx.utilities.mpi_utils import launcher_environment


@pytest.fixture
def study(tmp_path):
    """A configuration with every kind of input the bundler has to carry."""
    src = tmp_path / "elsewhere"
    (src / "generated_models" / "demo").mkdir(parents=True)
    (src / "resources").mkdir(parents=True)

    model = src / "generated_models" / "demo" / "demo.cellml"
    model.write_text("<model/>")
    obs = src / "resources" / "demo_obs_data.json"
    obs.write_text('{"protocol_info": {}, "data_items": [], "prediction_items": []}')
    params = src / "resources" / "demo_params_for_id.json"
    params.write_text('{"version": 1, "params": []}\n')
    funcs = src / "my_ops.py"
    funcs.write_text("def op():\n    return 1\n")

    return {
        "file_prefix": "demo",
        "model_type": "cellml",
        "model_path": str(model),
        "generated_models_dir": str(src / "generated_models"),
        "param_id_output_dir": str(src / "param_id_output"),
        "resources_dir": str(src / "resources"),
        "param_id_obs_path": str(obs),
        "params_for_id_path": str(params),
        "operation_funcs_external_path": str(funcs),
        "solver": "CVODE_myokit",
        "solver_info": {"solver": "CVODE_myokit"},
        "dt": 0.001,
        "pre_time": 1.0,
        "sim_time": 2.0,
        "do_simulation": True,
        "do_calibration": True,
        "do_emulation": True,
        "emulator_settings": {"num_train_samples": 8},
    }


def read_bundle_yaml(out_dir):
    names = [n for n in os.listdir(out_dir) if n.startswith("user_inputs_")]
    assert len(names) == 1, names
    with open(os.path.join(out_dir, names[0])) as file:
        return yaml.safe_load(file)


# --- the bundle ---------------------------------------------------------------------

@pytest.mark.unit
def test_bundle_carries_every_input(study, tmp_path):
    out = tmp_path / "bundle"
    written = gps.write_pipeline_bundle(study, str(out))

    for name in (
        "run_pipeline.py",
        "generated_models/demo/demo.cellml",
        "resources/demo_obs_data.json",
        "resources/demo_params_for_id.json",
        "resources/my_ops.py",
    ):
        assert (out / name).is_file(), f"{name} missing from the bundle"
        assert name in written, f"{name} written but not reported"


@pytest.mark.unit
def test_every_path_in_the_yaml_is_relative(study, tmp_path):
    """An absolute path is the difference between a bundle and a bookmark."""
    out = tmp_path / "bundle"
    gps.write_pipeline_bundle(study, str(out))
    cfg = read_bundle_yaml(str(out))

    assert cfg["resources_dir"] == "resources"
    assert cfg["param_id_obs_path"] == "resources/demo_obs_data.json"
    assert cfg["params_for_id_file"] == "demo_params_for_id.json"
    assert cfg["model_file"] == "demo.cellml"
    assert cfg["operation_funcs_external_path"] == "resources/my_ops.py"

    for key, value in cfg.items():
        if isinstance(value, str):
            assert not os.path.isabs(value), f"{key} is still absolute: {value}"


@pytest.mark.unit
def test_machine_specific_directories_are_dropped(study, tmp_path):
    """run_pipeline.py rebuilds these from its own location; carrying the originals
    would point a moved bundle back at the machine that wrote it."""
    out = tmp_path / "bundle"
    gps.write_pipeline_bundle(study, str(out))
    cfg = read_bundle_yaml(str(out))

    for key in ("generated_models_dir", "param_id_output_dir", "model_path"):
        assert key not in cfg, f"{key} should not survive into the bundle"


@pytest.mark.unit
def test_model_is_found_by_convention_without_model_path(study, tmp_path):
    study.pop("model_path")
    out = tmp_path / "bundle"
    gps.write_pipeline_bundle(study, str(out))
    assert (out / "generated_models" / "demo" / "demo.cellml").is_file()


# --- refusals -----------------------------------------------------------------------

@pytest.mark.unit
def test_missing_model_is_named(study, tmp_path):
    study["model_path"] = str(tmp_path / "nowhere" / "gone.cellml")
    with pytest.raises(gps.PipelineBundleError, match="gone.cellml"):
        gps.write_pipeline_bundle(study, str(tmp_path / "bundle"))


@pytest.mark.unit
def test_missing_file_prefix_is_refused(study, tmp_path):
    study.pop("file_prefix")
    with pytest.raises(gps.PipelineBundleError, match="file_prefix"):
        gps.write_pipeline_bundle(study, str(tmp_path / "bundle"))


@pytest.mark.unit
def test_unlocatable_model_says_why(study, tmp_path):
    study.pop("model_path")
    study.pop("generated_models_dir")
    with pytest.raises(gps.PipelineBundleError, match="cannot be located"):
        gps.write_pipeline_bundle(study, str(tmp_path / "bundle"))


# --- the emulator -------------------------------------------------------------------

@pytest.mark.unit
def test_a_trained_emulator_travels_with_the_bundle(study, tmp_path):
    trained = tmp_path / "trained"
    trained.mkdir()
    (trained / "emulator_metadata.json").write_text("{}")
    study["emulator_settings"] = {"emulator_dir": str(trained)}
    study["use_emulator"] = True

    out = tmp_path / "bundle"
    gps.write_pipeline_bundle(study, str(out))
    cfg = read_bundle_yaml(str(out))

    assert cfg["emulator_settings"]["emulator_dir"] == "emulator"
    assert (out / "emulator" / "emulator_metadata.json").is_file()


@pytest.mark.unit
def test_use_emulator_without_one_warns(study, tmp_path, capsys):
    """The one way this bundle can look complete and not be."""
    study["emulator_settings"] = {"emulator_dir": str(tmp_path / "never_trained")}
    study["use_emulator"] = True

    gps.write_pipeline_bundle(study, str(tmp_path / "bundle"))
    assert "no emulator was found" in capsys.readouterr().err


# --- the generated script -----------------------------------------------------------

@pytest.mark.unit
def test_generated_script_is_valid_python():
    ast.parse(gps.render_pipeline_script())


@pytest.mark.unit
@pytest.mark.parametrize("flag", [
    "do_simulation", "do_emulation", "do_sensitivity", "do_calibration", "do_ia",
])
def test_generated_script_gates_each_stage(flag):
    """Every stage is opt-in from the yaml -- otherwise enabling one enables all."""
    assert f'cfg.get("{flag}")' in gps.render_pipeline_script()


@pytest.mark.unit
def test_generated_script_trains_an_emulator():
    """The stage CUFLynx's exported pipeline never had."""
    src = gps.render_pipeline_script()
    assert "EmulatorTrainer" in src
    assert "num_train_samples" in src, (
        "weak features should say which setting to raise")


@pytest.mark.unit
def test_only_rank_zero_reports_on_the_emulator():
    """train() returns the bundle on rank 0 and None everywhere else, by design.

    Reading the return on every rank would have each non-root rank conclude that
    nothing was trained -- under mpiexec that is N-1 ranks tearing the job down
    while rank 0 is still fitting.
    """
    src = gps.render_pipeline_script()
    stage = src.split("2) Emulator training")[1].split("3) Sensitivity")[0]

    assert 'getattr(trainer, "rank", 0) == 0' in stage, (
        "the emulator stage must gate its reporting on rank 0")
    assert "sys.exit(" not in stage, (
        "a non-root rank must not exit on a None bundle -- that is the expected "
        "return there")


@pytest.mark.unit
def test_generated_script_configures_the_emulator():
    """build_inp_data_dict has to copy the emulator keys, or the stage runs unconfigured."""
    src = gps.render_pipeline_script()
    for key in ("do_emulation", "use_emulator", "emulator_settings"):
        assert f'"{key}"' in src, f"{key} never reaches inp_data_dict"


@pytest.mark.unit
def test_generated_script_finds_its_own_config(tmp_path):
    """It globs for the dated yaml beside it, so the folder needs no arguments."""
    src = gps.render_pipeline_script()
    assert "user_inputs_*.yaml" in src


@pytest.mark.unit
def test_bundle_is_runnable_end_to_end_with_every_stage_off(study, tmp_path):
    """With no stage enabled the script should still load its config and exit clean --
    that is the check that the yaml it wrote is the yaml it can read."""
    for key in list(study):
        if key.startswith("do_"):
            study[key] = False
    out = tmp_path / "bundle"
    gps.write_pipeline_bundle(study, str(out))
    run_bundle(out)


def run_bundle(out):
    """Run the bundle's run_pipeline.py and check it finishes."""
    import subprocess
    import sys

    env = launcher_environment(os.environ)
    src_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(gps.__file__))), "..")
    env["PYTHONPATH"] = os.path.abspath(src_dir) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "run_pipeline.py"], cwd=str(out), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        universal_newlines=True, timeout=300,
    )
    assert result.returncode == 0, result.stdout
    assert "Done." in result.stdout, result.stdout


def python_model_study(resources_dir, model_type, solver, simulate):
    """A bundle config for initial_value_chain.cellml run as a generated Python model."""
    return {
        "file_prefix": "initial_value_chain",
        "model_type": model_type,
        "model_path": os.path.join(resources_dir, "initial_value_chain.cellml"),
        "solver": solver,
        "solver_info": {"solver": solver},
        "dt": 0.01,
        "pre_time": 0.0,
        "sim_time": 1.0,
        "do_simulation": simulate,
    }


@pytest.mark.unit
def test_an_aadc_bundle_generates_its_python_model(resources_dir, tmp_path):
    """run_pipeline.py builds the AADC Python model from the bundled CellML (#1059).

    It gave the AADC helper the CellML before, which stopped every stage at the start.
    Generating needs no aadc, so this runs without a licence.
    """
    out = tmp_path / "bundle"
    gps.write_pipeline_bundle(
        python_model_study(resources_dir, "aadc_python", "aadc_semi_implicit", False), str(out))
    run_bundle(out)
    model = out / "generated_models" / "initial_value_chain" / "initial_value_chain.py"
    assert "import aadc" in model.read_text()


@pytest.mark.unit
def test_a_python_model_path_that_is_not_python_is_named(resources_dir):
    """Every generated-model helper loads through load_generated_model, which names a CellML
    or missing path given as the model instead of failing on a None import spec (#1059)."""
    from libcuflynx.errors import CAInputError
    from libcuflynx.solver_wrappers.generated_module import load_generated_model

    for path in (os.path.join(resources_dir, "initial_value_chain.cellml"),
                 os.path.join(resources_dir, "no_such_model.py")):
        with pytest.raises(CAInputError, match=os.path.basename(path)):
            load_generated_model(path)


def test_an_aadc_bundle_simulates(resources_dir, tmp_path, aadc_licensed):
    """The AADC bundle runs its simulation and saves the outputs (#1059)."""
    out = tmp_path / "bundle"
    gps.write_pipeline_bundle(
        python_model_study(resources_dir, "aadc_python", "aadc_semi_implicit", True), str(out))
    run_bundle(out)
    assert (out / "all_outputs_exp_0.npz").is_file()


# --- the plotting scripts -----------------------------------------------------------

@pytest.mark.unit
def test_the_plotting_scripts_are_valid_python():
    ast.parse(gps.render_plot_utilities())
    ast.parse(gps.render_plotting_script())


@pytest.mark.unit
def test_the_plotting_scripts_travel_with_the_bundle(study, tmp_path):
    """A folder that reproduces a study but cannot draw it is half a bundle."""
    out = tmp_path / "bundle"
    written = gps.write_pipeline_bundle(study, str(out))

    for name in (gps.PLOTTING_SCRIPT_NAME, gps.PLOT_UTILITIES_NAME):
        assert (out / name).is_file()
        assert name in written


@pytest.mark.unit
@pytest.mark.parametrize("panel", [
    "plot_corner", "plot_posterior_predictive", "plot_coverage",
])
def test_the_posterior_panels_exist_and_are_drawn(panel):
    src = gps.render_plotting_script()
    assert "def %s(" % panel in src
    assert panel in src.split("FIGURES = [")[1].split("]")[0], (
        "%s is defined but never drawn" % panel)


@pytest.mark.unit
def test_the_posterior_panels_return_quietly_without_a_run():
    """They are left on for every bundle, so a calibration-only run must simply
    draw fewer figures rather than fail."""
    src = gps.render_plotting_script()
    for panel in ("plot_corner", "plot_posterior_predictive", "plot_coverage"):
        body = src.split("def %s(" % panel)[1].split("\n# ---")[0]
        # A bare `return` reached before anything is drawn -- the docstring sits
        # between the def and the guard, so look at the whole body.
        assert "\n        return\n" in body or "\n        return\n" in body + "\n", (
            "%s does not return early when its input is missing" % panel)
        assert ("is None" in body) or ("if not " in body), (
            "%s does not test for a missing input" % panel)


@pytest.mark.unit
def test_labels_are_not_pushed_through_mathtext():
    """A parameter called V_mid_m_Kv4_2 is not maths.

    Wrapped in ``$``, mathtext reads the second underscore as a second subscript
    and raises "Double subscript", losing the whole figure over one axis label.
    """
    utils = gps.render_plot_utilities()
    plots = gps.render_plotting_script()

    assert "def plain(" in utils
    for panel in ("plot_corner", "plot_posterior_predictive"):
        body = plots.split("def %s(" % panel)[1].split("\n# ---")[0]
        assert "util.tex(" not in body, (
            "%s labels arbitrary identifiers with tex()" % panel)


@pytest.mark.unit
def test_figures_are_cropped_to_their_contents():
    """A legend below the axes or a long observable name is otherwise cropped at
    the figure edge -- silently, since the file is still written."""
    assert 'bbox_inches="tight"' in gps.render_plot_utilities()


@pytest.mark.unit
def test_the_utilities_read_what_the_posterior_check_wrote():
    utils = gps.render_plot_utilities()
    for reader in ("posterior_samples", "posterior_predictive",
                   "posterior_predictive_coverage", "parameter_names",
                   "mcmc_chain"):
        assert "def %s(" % reader in utils
    # The filenames posterior_predictive.save() writes.
    assert "posterior_predictive.npz" in utils
    assert "posterior_predictive_coverage.json" in utils


@pytest.mark.unit
def test_the_trace_panel_is_drawn_and_guarded():
    """What the model actually did, once per draw. The scalar panels cannot say
    *why* an observable is off -- an amplitude right for the wrong reason and one
    that is right look identical once reduced to a number."""
    src = gps.render_plotting_script()

    assert "def plot_sample_traces(" in src
    assert "plot_sample_traces" in src.split("FIGURES = [")[1].split("]")[0]
    body = src.split("def plot_sample_traces(")[1].split("\n# ---")[0]
    assert "is None" in body and "\n        return\n" in body


@pytest.mark.unit
def test_the_trace_panel_draws_the_observables_across_the_traces():
    """A trace on its own says nothing about whether it is right."""
    body = gps.render_plotting_script().split(
        "def plot_sample_traces(")[1].split("\n# ---")[0]

    assert 'plot_type' in body, "the observables are not consulted"
    assert "axhline" in body and "axhspan" in body, "no measured value or std band"


@pytest.mark.unit
def test_the_trace_panel_spaces_its_subplots():
    """bbox_inches only crops the outside; without tight_layout the x-label of
    one row lands on the title of the next."""
    body = gps.render_plotting_script().split(
        "def plot_sample_traces(")[1].split("\n# ---")[0]
    assert "tight_layout()" in body


@pytest.mark.unit
def test_the_utilities_read_the_trace_file():
    utils = gps.render_plot_utilities()
    assert "def posterior_series(" in utils
    assert "posterior_predictive_series.npz" in utils


# --- encoding ------------------------------------------------------------------------
# The bundle's scripts contain non-ASCII characters (em dashes). On Windows a bare open()
# uses the locale's code page (cp1252), so the scripts were written in cp1252 and Python
# then refused to run them ("Non-UTF-8 code starting with '\x97'").

def _opens_without_encoding(tree):
    missing = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "open"):
            continue
        mode = ""
        if len(node.args) > 1 and isinstance(node.args[1], ast.Constant):
            mode = node.args[1].value
        for k in node.keywords:
            if k.arg == "mode" and isinstance(k.value, ast.Constant):
                mode = k.value.value
        if "b" in str(mode):
            continue
        if not any(k.arg == "encoding" for k in node.keywords):
            missing.append(node.lineno)
    return missing


@pytest.mark.unit
def test_the_generator_opens_every_text_file_as_utf8():
    with open(gps.__file__, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    assert _opens_without_encoding(tree) == []


@pytest.mark.unit
def test_the_rendered_scripts_open_every_text_file_as_utf8():
    for name, source in (("run_pipeline.py", gps.render_pipeline_script()),
                         ("plot_utilities.py", gps.render_plot_utilities()),
                         ("plot_outputs.py", gps.render_plotting_script())):
        assert _opens_without_encoding(ast.parse(source)) == [], name


@pytest.mark.unit
def test_the_bundle_is_utf8_under_a_cp1252_default(study, tmp_path, monkeypatch):
    """Run the real writer with Windows' default text encoding."""
    import builtins
    real_open = builtins.open

    def cp1252_default(file, mode="r", *args, **kwargs):
        if "b" not in mode and "encoding" not in kwargs and len(args) < 2:
            kwargs["encoding"] = "cp1252"
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(gps, "open", cp1252_default, raising=False)
    out = tmp_path / "bundle"
    written = gps.write_pipeline_bundle(study, str(out))

    scripts = [n for n in written if n.endswith(".py") and not n.startswith("resources/")]
    assert gps.PIPELINE_SCRIPT_NAME in scripts
    for name in scripts:
        raw = (out / name).read_bytes()
        compile(raw, str(out / name), "exec")


# --- a CellML model that imports other files (#1179) ---------------------------------
UNFLATTENED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_inputs",
                           "3compartment_unflattened")


def _unflattened(study, tmp_path):
    """``study`` for the generated, unflattened 3compartment model, whose 3compartment.cellml
    imports its _modules, _parameters and _units files."""
    import shutil
    model_dir = tmp_path / "elsewhere" / "generated_models" / "3compartment"
    shutil.copytree(UNFLATTENED, str(model_dir))
    for key in list(study):
        if key.startswith("do_"):
            study[key] = False
    study.update(file_prefix="3compartment", model_path=str(model_dir / "3compartment.cellml"),
                 dt=0.01, pre_time=0.0, sim_time=0.1)
    return model_dir


@pytest.mark.unit
def test_the_files_a_cellml_model_imports_travel_with_the_bundle(study, tmp_path):
    _unflattened(study, tmp_path)
    written = gps.write_pipeline_bundle(study, str(tmp_path / "bundle"))
    for name in ("modules", "parameters", "units"):
        path = "generated_models/3compartment/3compartment_%s.cellml" % name
        assert path in written
        assert (tmp_path / "bundle" / path).is_file()


@pytest.mark.integration
def test_a_bundle_of_a_cellml_model_with_imports_simulates(study, tmp_path):
    """#1179: the bundle of a generated, unflattened model runs its simulation stage after the
    model's folder is gone."""
    import shutil
    import subprocess
    import sys

    import json

    _unflattened(study, tmp_path)
    obs = json.load(open(os.path.join(os.path.dirname(UNFLATTENED), "resources",
                                      "3compartment_obs_data.json")))
    obs["protocol_info"].update(pre_times=[0.0], sim_times=[[0.2]])
    with open(study["param_id_obs_path"], "w") as f:
        json.dump(obs, f)
    study["do_simulation"] = True
    out = tmp_path / "bundle"
    gps.write_pipeline_bundle(study, str(out))
    shutil.rmtree(str(tmp_path / "elsewhere"))
    env = launcher_environment(os.environ)
    src_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(gps.__file__))), "..")
    env["PYTHONPATH"] = os.path.abspath(src_dir) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "run_pipeline.py"], cwd=str(out), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        universal_newlines=True, timeout=300,
    )
    assert result.returncode == 0, result.stdout[-3000:]
    assert "=== simulation ===" in result.stdout and "Done." in result.stdout, result.stdout
    assert (out / "all_outputs_exp_0.npz").is_file(), sorted(os.listdir(str(out)))


@pytest.mark.unit
@pytest.mark.parametrize("href, refused", [
    ("missing_units.cellml", "missing_units.cellml, which does not exist"),
    ("../outside.cellml", "outside its folder"),
])
def test_a_cellml_import_the_bundle_cannot_carry_is_refused(study, tmp_path, href, refused):
    model_dir = _unflattened(study, tmp_path)
    (model_dir.parent / "outside.cellml").write_text("<model/>")
    model = model_dir / "3compartment.cellml"
    model.write_text(model.read_text().replace('"3compartment_units.cellml"', '"%s"' % href, 1))
    with pytest.raises(gps.PipelineBundleError, match=refused):
        gps.write_pipeline_bundle(study, str(tmp_path / "bundle"))


@pytest.mark.unit
@pytest.mark.parametrize("extra", [
    '<!-- <import xlink:href="old.cellml"/> -->',
    '<documentation xmlns:xlink="http://www.w3.org/1999/xlink">'
    '<a xlink:href="figs/model.png"/></documentation>',
    '<documentation xmlns:xlink="http://www.w3.org/1999/xlink">'
    '<a xlink:href="#sec1"/></documentation>',
], ids=["commented-out import", "documentation link", "fragment link"])
def test_only_import_elements_are_imports(study, tmp_path, extra):
    """A comment or another element's xlink:href is not an import: the bundle neither refuses
    it nor copies it, and the real imports come back in the same order."""
    from libcuflynx.calibration_workflow.cellml_files import cellml_imports
    model_dir = _unflattened(study, tmp_path)
    model = model_dir / "3compartment.cellml"
    before = cellml_imports(str(model))
    model.write_text(model.read_text().replace("</model>", extra + "</model>", 1))
    assert cellml_imports(str(model)) == before
    assert len(before) == 3
    written = gps.write_pipeline_bundle(study, str(tmp_path / "bundle"))
    assert not [p for p in written if "old.cellml" in p or "figs" in p or "#" in p], written
