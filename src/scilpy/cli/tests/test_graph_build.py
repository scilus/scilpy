#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import tempfile
import numpy as np

from scilpy import SCILPY_HOME
from scilpy.io.fetcher import fetch_data, get_testing_files_dict

# If they already exist, this only takes 5 seconds (check md5sum)
fetch_data(get_testing_files_dict(), keys=['fibercup.zip'])
tmp_dir = tempfile.TemporaryDirectory()

output_file = "test_output_graph.npz"

def test_help_option(script_runner):
    ret = script_runner.run(['scil_graph_build', '-h'])
    assert ret.success


def test_execution_normal(script_runner, monkeypatch):
    monkeypatch.chdir(os.path.expanduser(tmp_dir.name))
    wm_path = os.path.join(SCILPY_HOME, 'fibercup',
                           'wm.nii.gz')
    fods_path = os.path.join(SCILPY_HOME, 'fibercup',
                             'fODFs.nii.gz')
    nufo_path = os.path.join(SCILPY_HOME, 'fibercup',
                             'hotspots.nii.gz')

    ret = script_runner.run([
        'scil_graph_build',
        nufo_path, 
        "2",
        fods_path,
        output_file,
        "--wm_mask", 
        wm_path,
        "--sh_order_max",
        "4"
        ])
    
    assert ret.success
    assert os.path.exists(output_file)
    data = np.load(output_file)
    assert "csr_data" in data
    assert data["csr_data"].shape[0] > 0
    assert "node_to_voxel" in data

    # Clean up
    os.remove(output_file)


def test_missing_args(script_runner):
    # Test case : missing args
    ret = script_runner.run([
        'scil_graph_build', output_file
    ])
    assert not ret.success
    assert not os.path.exists(output_file)
