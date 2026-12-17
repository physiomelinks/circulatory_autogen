"""CVS0DParamID.plot_outputs under MPI: rank 0 plots, the other ranks return.

Only rank 0 has the output directories (``plot_dir`` and the rest), and scripts call
plot_outputs on every rank after a calibration.
"""
import pytest

from libcuflynx.param_id import paramID
from libcuflynx.param_id.paramID import CVS0DParamID

pytestmark = pytest.mark.unit


class _RecordingPlots:
    clients = []

    def __init__(self, client):
        self.client = client

    def plot_outputs(self):
        _RecordingPlots.clients.append(self.client)
        assert self.client.plot_dir == 'plots'


def _param_id(rank):
    pid = CVS0DParamID.__new__(CVS0DParamID)
    pid.rank = rank
    pid.mcmc_instead = False
    pid._resolve_best_param_vals_for_outputs = lambda: None
    if rank == 0:
        pid.plot_dir = 'plots'
    return pid


@pytest.mark.parametrize('rank, plots', [(0, True), (1, False), (3, False)])
def test_only_rank_0_plots(monkeypatch, rank, plots):
    monkeypatch.setattr(paramID, 'ParamIDPlotOutputs', _RecordingPlots)
    _RecordingPlots.clients = []
    pid = _param_id(rank)
    pid.plot_outputs()
    assert _RecordingPlots.clients == ([pid] if plots else [])
