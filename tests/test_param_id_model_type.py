"""An unsupported model_type must say so, not crash on a missing attribute later.

CUFLynx #270 reported `AttributeError: 'CVS0DParamID' object has no attribute 'param_id'`
from inside EmulatorTrainer.init_from_dict. The attribute was never the problem: __init__
only builds `self.param_id` for the model types parameter identification supports, and
`set_output_dir` -- called a few lines later, unconditionally -- then dereferenced it. So
any unsupported model_type surfaced several frames from the config key that caused it, in
terms that name an internal attribute rather than the setting the user chose.
"""
import pytest

from libcuflynx.param_id.paramID import CVS0DParamID, PARAM_ID_MODEL_TYPES


@pytest.mark.unit
def test_every_model_type_can_be_calibrated():
    """cpp included, through its C interface (tests/test_cpp_simulation_helper.py calibrates one)."""
    from libcuflynx.parsers.PrimitiveParsers import SOLVER_SCHEMA

    assert sorted(PARAM_ID_MODEL_TYPES) == sorted(SOLVER_SCHEMA['model_types'])


@pytest.mark.unit
@pytest.mark.parametrize('model_type', ['not_a_model_type', None])
def test_an_unsupported_model_type_names_itself(model_type):
    with pytest.raises(ValueError) as excinfo:
        CVS0DParamID(model_path='/nonexistent/model.cellml', model_type=model_type,
                     param_id_method='genetic_algorithm')

    message = str(excinfo.value)
    assert 'parameter identification' in message
    assert repr(model_type) in message, 'the message must name what was actually passed'
    for supported in PARAM_ID_MODEL_TYPES:
        assert supported in message, 'and say what it could have been'
    # The symptom this replaces.
    assert 'has no attribute' not in message
