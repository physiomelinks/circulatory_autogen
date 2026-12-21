'''The image pipeline (tutorial/interactive/image_proc_funcs.py) names a network's vessels with the
module library's types and versions: its inlet, outlet and junction vessels used to get the
microvasculature's old types (artery_inlet, artery_Nout, ...), which the library no longer has.'''
import importlib.util
import os

import numpy as np
import pytest

from libcuflynx.utilities.module_library import ModuleSources

PIPELINE = os.path.join(os.path.dirname(__file__), '..', 'tutorial', 'interactive', 'image_proc_funcs.py')


@pytest.fixture(scope='module')
def image_proc_funcs():
    if not os.path.isfile(PIPELINE):
        pytest.skip('the image pipeline needs a source checkout')
    for name in ('skimage', 'h5py', 'tqdm'):  # the pipeline's own imports, not CA's dependencies
        pytest.importorskip(name)
    spec = importlib.util.spec_from_file_location('image_proc_funcs', PIPELINE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_branching_network_uses_library_modules(image_proc_funcs):
    # A -> B, B splits to C and D, which merge into E: an inlet, a split, a merge and an outlet
    names = np.array(['A', 'B', 'C', 'D', 'E'])
    C = np.zeros((5, 5), dtype=int)
    for i, j in [(0, 1), (1, 2), (1, 3), (2, 4), (3, 4)]:
        C[i, j] = 1
    network = image_proc_funcs.VesselNetwork(C_vessel=C, vessel_names=names,
                                             vessel_mods=np.array(['artery'] * 5))
    network.generate_module_array()
    network.use_library_versions()
    registry = ModuleSources({}).component_registry()
    pairs = list(zip(network.vessel_df['module_type'], network.vessel_df['module_subtype']))
    assert all(pair in registry for pair in pairs), pairs
    assert list(network.vessel_df['name']) == list(names)
    network.generate_parameter_array()
    # an empty connection is None, as generate_module_array leaves it, not a float NaN
    inlet = network.vessel_df.set_index('name').loc['A']
    assert inlet['inp_instances'] is None
