#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import tempfile
import numpy as np
import json

from scilpy import SCILPY_HOME
from scilpy.io.fetcher import fetch_data, get_testing_files_dict

# If they already exist, this only takes 5 seconds (check md5sum)
fetch_data(get_testing_files_dict(), keys=['tracking.zip'])
fetch_data(get_testing_files_dict(), keys=['fibercup.zip'])

tmp_dir = tempfile.TemporaryDirectory()


def test_help_option(script_runner):
    ret = script_runner.run(['scil_tracking_local_dev',
                            '--help'])
    assert ret.success


def test_execution_tracking_fodf(script_runner, monkeypatch):
    monkeypatch.chdir(os.path.expanduser(tmp_dir.name))
    in_fodf = os.path.join(SCILPY_HOME, 'tracking',
                           'fodf.nii.gz')
    in_mask = os.path.join(SCILPY_HOME, 'tracking',
                           'seeding_mask.nii.gz')
    ret = script_runner.run(['scil_tracking_local_dev', in_mask, in_mask,
                             '--in_odf', in_fodf, 'local_prob.trk',
                             '--nt', '10',
                             '--compress', '0.1', '--sh_basis', 'descoteaux07',
                             '--min_length', '20', '--max_length', '200',
                             '--save_seeds', '--rng_seed', '0',
                             '--sub_sphere', '2',
                             '--rk_order', '4'])
    assert ret.success


def test_execution_tracking_rap(script_runner, monkeypatch):
    monkeypatch.chdir(os.path.expanduser(tmp_dir.name))
    in_fodf = os.path.join(SCILPY_HOME, 'tracking',
                           'fodf.nii.gz')
    in_mask = os.path.join(SCILPY_HOME, 'tracking',
                           'seeding_mask.nii.gz')

    in_rap_mask = os.path.join(SCILPY_HOME, 'tracking',
                               'seeding_mask.nii.gz')
    ret = script_runner.run(['scil_tracking_local_dev',
                             in_mask, in_mask, 'local_prob_rap.trk',
                             '--in_odf', in_fodf,
                             '--nt', '10',
                             '--compress', '0.1', '--sh_basis', 'descoteaux07',
                             '--min_length', '20', '--max_length', '200',
                             '--save_seeds', '--rng_seed', '0',
                             '--sub_sphere', '2',
                             '--rk_order', '1',
                             '--rap_mask', in_rap_mask,
                             '--rap_method', "continue"])
    assert ret.success


def test_execution_tracking_fodf_custom_seeds(script_runner, monkeypatch):
    monkeypatch.chdir(os.path.expanduser(tmp_dir.name))
    in_fodf = os.path.join(SCILPY_HOME, 'tracking',
                           'fodf.nii.gz')
    in_mask = os.path.join(SCILPY_HOME, 'tracking',
                           'seeding_mask.nii.gz')
    in_custom_seeds = 'custom_seeds.npy'

    custom_seeds = [[1., 1., 1.], [2., 2., 2.], [3., 3., 3.]]
    np.save(in_custom_seeds, custom_seeds)

    ret = script_runner.run(['scil_tracking_local_dev',
                             in_mask, in_mask, 'local_prob2.trk',
                             '--in_odf', in_fodf,
                             '--in_custom_seeds', in_custom_seeds,
                             '--compress', '0.1', '--sh_basis', 'descoteaux07',
                             '--min_length', '20', '--max_length', '200',
                             '--save_seeds', '--rng_seed', '0',
                             '--sub_sphere', '2',
                             '--rk_order', '4'])
    assert ret.success


def test_execution_tracking_global_sf_threshold(script_runner, monkeypatch):
    monkeypatch.chdir(os.path.expanduser(tmp_dir.name))
    in_fodf = os.path.join(SCILPY_HOME, 'tracking', 'fodf.nii.gz')
    in_mask = os.path.join(SCILPY_HOME, 'tracking', 'seeding_mask.nii.gz')

    # Test with relative threshold
    ret = script_runner.run(['scil_tracking_local_dev', in_mask, in_mask,
                             'local_prob_sf.trk', '--in_odf', in_fodf,
                             '--nt', '10', '--global_sf_rel_thr', '0.1',
                             '--sh_basis', 'descoteaux07'])
    assert ret.success

def test_execution_tracking_hybrid_graph(script_runner, monkeypatch):
    monkeypatch.chdir(os.path.expanduser(tmp_dir.name))
    in_seed_mask = os.path.join(SCILPY_HOME, 'fibercup', 'hybrid_seeds.nii.gz')
    in_wm_mask = os.path.join(SCILPY_HOME, 'fibercup', 'wm.nii.gz')
    in_rap_labels = os.path.join(SCILPY_HOME, 'fibercup', 'hotspots.nii.gz')
    policies = {
        "methods": {
            "1": {
                "propagator": "odf",
                "filename": os.path.join(SCILPY_HOME, 'fibercup', 'fODFs.nii.gz'),
                "sh_basis": "descoteaux07_legacy",
                "algo": "det",
                "theta": 20,
                "step_size": 0.5
            },
            "2": {
                "propagator": "graph",
                "filename": os.path.join(SCILPY_HOME, 'fibercup', 'graph.npz'),
                "sh_basis": "descoteaux07_legacy",
                "algo": "det",
                "theta": 20,
                "step_size": 0.8
            }
        }
    }
    in_rap_policies = os.path.join(SCILPY_HOME, 'fibercup', 'rap_policies.json')
    with open(in_rap_policies, "w") as f:
        json.dump(policies, f, indent=4)

    ret = script_runner.run(['scil_tracking_local_dev', in_seed_mask, in_wm_mask,
                             'hybrid_tracking.trk', '--rap_params', in_rap_policies, 
                             '--rap_labels', in_rap_labels, '--rap_method', 'switch',
                             '--nt', '10'])

    os.remove(in_rap_policies)
    
    assert ret.success
