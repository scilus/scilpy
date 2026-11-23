#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os
import tempfile

from scilpy import SCILPY_HOME
from scilpy.io.fetcher import fetch_data, get_testing_files_dict

# If they already exist, this only takes 5 seconds (check md5sum)
fetch_data(get_testing_files_dict(), keys=['bundles.zip'])
tmp_dir = tempfile.TemporaryDirectory()


def test_help_option(script_runner):
    ret = script_runner.run(['scil_tractogram_segment_with_bundleseg',
                             '--help'])
    assert ret.success


def test_execution_bundles(script_runner, monkeypatch):
    monkeypatch.chdir(os.path.expanduser(tmp_dir.name))
    in_tractogram = os.path.join(SCILPY_HOME, 'bundles',
                                 'bundle_all_1mm.trk')
    in_models = os.path.join(SCILPY_HOME, 'bundles', 'fibercup_atlas')
    in_aff = os.path.join(SCILPY_HOME, 'bundles',
                          'affine.txt')

    tmp_config = {}
    for i in range(1, 6):
        tmp_config['bundle_{}.trk'.format(i)] = 4

    with open('config.json', 'w') as outfile:
        json.dump(tmp_config, outfile)

    ret = script_runner.run(['scil_tractogram_segment_with_bundleseg',
                             in_tractogram, 'config.json',
                             in_models,
                             in_aff, '--inverse',
                             '--processes', '1', '-v', 'WARNING',
                             '--out_dir', 'single/'])
    assert ret.success


def test_execution_bundles_metadata_multiple_format(script_runner, monkeypatch):
    monkeypatch.chdir(os.path.expanduser(tmp_dir.name))
    in_tractograms = [os.path.join(SCILPY_HOME, 'bundles', path) for path in
                      ['bundle_all_1mm.trk', 'bundle_0_reco.tck']]
    reference = os.path.join(SCILPY_HOME, 'bundles', 'bundle_all_1mm.nii.gz')
    in_models = os.path.join(SCILPY_HOME, 'bundles', 'fibercup_atlas')
    in_aff = os.path.join(SCILPY_HOME, 'bundles',
                          'affine.txt')

    tmp_config = {}
    for i in range(1, 6):
        tmp_config['bundle_{}.trk'.format(i)] = 4

    with open('config.json', 'w') as outfile:
        json.dump(tmp_config, outfile)

    ret = script_runner.run(['scil_tractogram_segment_with_bundleseg',
                            *in_tractograms, 'config.json',
                            in_models,
                            in_aff, '--inverse', '--reference', reference,
                            '--ignore_metadata', '--processes', '1',
                            '--save_empty', '-v', 'WARNING',
                            '--out_dir', 'multiple/'])
    assert ret.success


def test_execution_bundles_same_result_any_processes(script_runner,
                                                     monkeypatch):
    monkeypatch.chdir(os.path.expanduser(tmp_dir.name))
    in_tractogram = os.path.join(SCILPY_HOME, 'bundles',
                                 'bundle_all_1mm.trk')
    in_models = os.path.join(SCILPY_HOME, 'bundles', 'fibercup_atlas')
    in_aff = os.path.join(SCILPY_HOME, 'bundles', 'affine.txt')

    tmp_config = {'bundle_{}.trk'.format(i): 4 for i in range(1, 6)}
    with open('config.json', 'w') as outfile:
        json.dump(tmp_config, outfile)

    results = []
    for nbr_processes in ['1', '2']:
        out_dir = 'seed_p{}/'.format(nbr_processes)
        ret = script_runner.run(['scil_tractogram_segment_with_bundleseg',
                                 in_tractogram, 'config.json', in_models,
                                 in_aff, '--inverse', '--seed', '1',
                                 '--processes', nbr_processes,
                                 '-v', 'WARNING', '--out_dir', out_dir])
        assert ret.success
        with open(os.path.join(out_dir, 'results.json')) as f:
            results.append(json.load(f))
    assert results[0] == results[1]


def test_execution_save_empty_multiple_inputs(script_runner, monkeypatch):
    monkeypatch.chdir(os.path.expanduser(tmp_dir.name))
    in_tractograms = [os.path.join(SCILPY_HOME, 'bundles', path) for path in
                      ['bundle_all_1mm.trk', 'bundle_0_reco.tck']]
    reference = os.path.join(SCILPY_HOME, 'bundles', 'bundle_all_1mm.nii.gz')
    in_models = os.path.join(SCILPY_HOME, 'bundles', 'fibercup_atlas')
    in_aff = os.path.join(SCILPY_HOME, 'bundles', 'affine.txt')

    tmp_config = {'bundle_{}.trk'.format(i): 4 for i in range(1, 6)}
    with open('config.json', 'w') as outfile:
        json.dump(tmp_config, outfile)

    # Pruning at 0.01mm: nothing is recognized, all bundles are empty.
    ret = script_runner.run(['scil_tractogram_segment_with_bundleseg',
                             *in_tractograms, 'config.json', in_models,
                             in_aff, '--inverse', '--reference', reference,
                             '--ignore_metadata', '--processes', '1',
                             '--modify_distance_thr', '-3.99',
                             '--save_empty', '-v', 'WARNING',
                             '--out_dir', 'multiple_empty/'])
    assert ret.success
    for i in range(1, 6):
        assert os.path.isfile(
            os.path.join('multiple_empty', 'bundle_{}.trk'.format(i)))
