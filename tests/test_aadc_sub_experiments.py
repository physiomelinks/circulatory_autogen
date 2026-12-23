"""The AADC forward run over several sub-experiments (#943).

Each sub-experiment continues from the state and the time the previous one ended at, for every
forward method. The model has a closed form in each segment:

    dx/dt = u + c t - k x
"""
import numpy as np
import pytest

from libcuflynx.protocol_runners.protocol_executor import ProtocolExecutor

pytest.importorskip("aadc")
from libcuflynx.solver_wrappers import get_simulation_helper  # noqa: E402
from libcuflynx.solver_wrappers.aadc_python_solver_helper import AADC_FORWARD_METHODS  # noqa: E402

K, X0, DT = 0.7, 2.0, 0.01
SIM_TIMES = [[1.0, 0.8, 0.5], [0.6, 0.9]]
PRE_TIMES = [0.3, 0.0]
U = [[1.0, 3.0, 0.5], [2.0, 2.0]]

_CELLML = """<?xml version="1.0" encoding="UTF-8"?>
<model xmlns="http://www.cellml.org/cellml/2.0#" name="subs">
  <units name="per_s"><unit units="second" exponent="-1"/></units>
  <units name="per_s2"><unit units="second" exponent="-2"/></units>
  <component name="m">
    <variable name="t" units="second"/>
    <variable name="x" units="dimensionless" initial_value="2"/>
    <variable name="u" units="per_s" initial_value="1"/>
    <variable name="k" units="per_s" initial_value="0.7"/>
    {declare}
    <math xmlns="http://www.w3.org/1998/Math/MathML">
      <apply><eq/>
        <apply><diff/><bvar><ci>t</ci></bvar><ci>x</ci></apply>
        <apply><minus/>{drive}<apply><times/><ci>k</ci><ci>x</ci></apply></apply>
      </apply>
    </math>
  </component>
</model>
"""


def _helper(tmp_path, c, solver_info):
    from libcuflynx.generators.PythonGenerator import PythonGenerator
    declare, drive = "", "<ci>u</ci>"
    if c:
        declare = f'<variable name="c" units="per_s2" initial_value="{c}"/>'
        drive = "<apply><plus/><ci>u</ci><apply><times/><ci>c</ci><ci>t</ci></apply></apply>"
    cellml = tmp_path / "subs.cellml"
    cellml.write_text(_CELLML.format(declare=declare, drive=drive))
    path = PythonGenerator(str(cellml), output_dir=str(tmp_path), module_name="subs_aadc",
                           aadc_compat=True).generate()
    return get_simulation_helper(model_path=path, solver="aadc_semi_implicit",
                                 model_type="aadc_python", dt=DT, sim_time=1.0, pre_time=0.0,
                                 solver_info=solver_info)


def _exact(c):
    """{(experiment, sub-experiment): x at the output times}."""
    out = {}
    for e, sims in enumerate(SIM_TIMES):
        x, start = X0, 0.0
        for s, sim in enumerate(sims):
            pre = PRE_TIMES[e] if s == 0 else 0.0
            t = start + pre + np.arange(round(sim / DT) + 1) * DT

            def particular(tt, u=U[e][s]):
                return u / K + c * (tt / K - 1 / K ** 2)

            out[e, s] = particular(t) + (x - particular(start)) * np.exp(-K * (t - start))
            x, start = out[e, s][-1], t[-1]
    return out


@pytest.mark.integration
@pytest.mark.parametrize("c", [0.0, 1.5], ids=["autonomous", "time-dependent"])
@pytest.mark.parametrize("method", AADC_FORWARD_METHODS)
def test_each_sub_experiment_continues_the_previous_one(aadc_licensed, tmp_path, method, c):
    if method == "bdf_newton" and c:
        pytest.skip("bdf_newton refuses rates that depend on time")
    helper = _helper(tmp_path, c, {"method": method, "max_step": 0.001})
    protocol = {"sim_times": SIM_TIMES, "pre_times": PRE_TIMES, "params_to_change": {"m/u": U}}
    # twice: the second evaluation starts from the model's initial state again
    for _ in range(2):
        ok, results, _, _ = ProtocolExecutor(helper).run_protocol(
            protocol, result_variables=[["m/x"]])
        assert ok
        # the first-order methods step at DT; rk45 is interpolated linearly onto the output times
        tol = {"rk4": 1e-8, "bdf_newton": 1e-5, "adaptive_rk45": 1e-3}.get(method, 2e-2)
        for key, exact in _exact(c).items():
            x = np.asarray(results[key][0][0], dtype=float).ravel()
            np.testing.assert_allclose(x, exact, rtol=tol, err_msg=f"{method} {key}")
