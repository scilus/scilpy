#! /usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Local streamline HARDI tractography using scilpy-only methods -- no dipy (i.e
no cython). The goal of this is to have a python-only version that can be
modified more easily by our team when testing new algorithms and parameters,
and that can be used as parent classes in sub-projects of our lab such as in
dwi_ml.

WARNING. MUCH SLOWER THAN scil_tracking_local. We recommand using multi-
processing with option --nb_processes.

Similar to scil_tracking_local:
    The tracking direction is chosen in the aperture cone defined by the
    previous tracking direction and the angular constraint.
    - Algo 'det': the maxima of the spherical function (SF) the most closely
    aligned to the previous direction.
    - Algo 'prob': a direction drawn from the empirical distribution function
    defined from the SF.

Contrary to scil_tracking_local:
    - Algo 'eudx' is not yet available!
    - Input nifti files do not necessarily need to be in isotropic resolution.
    - The script works with asymmetric input ODF.
    - The interpolation for the tracking mask and spherical function can be
      one of 'nearest' or 'trilinear'.
    - Runge-Kutta integration is supported for the step function.

A few notes on Runge-Kutta integration.
    1. Runge-Kutta integration is used to approximate the next tracking
       direction by estimating directions from future tracking steps. This
       works well for deterministic tracking. However, in the context of
       probabilistic tracking, the next tracking directions cannot be estimated
       in advance, because they are picked randomly from a distribution. It is
       therefore recommended to keep the rk_order to 1 for probabilistic
       tracking.
    2. As a rule of thumb, doubling the rk_order will double the computation
       time in the worst case.

A few notes on Region-Adaptive Propagation (RAP):
    RAP allows dynamic parameter switching during tracking based on a label
    volume (--rap_labels) or a binary mask (--rap_mask)
    - Method 'continue': continues tracking with the same parameters inside the
      RAP region.
    - Method 'switch': switches propagator (ODF or graph), algo, theta, 
      step_size, and fODF/graph model per label, based on a JSON policy file 
      (--rap_params). --in_odf and --rap_params are mutually exclusive. 
      Each label in the JSON must specify a propagator type, filename and sh_basis.
      Multiple labels can share the same file without loading it twice in memory. 
      Multiple labels can share the same graph file, but only one graph file can
      be loaded for the moment. The graph must correspond exactly to only the regions 
      labeled as graph regions. See --rap_params help for expected JSON format.

-------------------------------------------------------------------------------
Reference:
[1] Girard, G., Whittingstall K., Deriche, R., and Descoteaux, M. (2014).
    Towards quantitative connectivity analysis:reducing tractography biases.
    Neuroimage, 98, 266-278.
-------------------------------------------------------------------------------
"""

import argparse
import json
import logging
import time

import dipy.core.geometry as gm
from dipy.io.stateful_tractogram import Origin, Space, StatefulTractogram
from dipy.io.streamline import save_tractogram
import nibabel as nib
from nibabel.streamlines import TrkFile, detect_format
import numpy as np

from scilpy.image.labels import get_data_as_labels
from scilpy.image.volume_space_management import DataVolume
from scilpy.io.image import assert_same_resolution, get_data_as_mask
from scilpy.io.utils import (add_processes_arg, add_sphere_arg,
                             add_verbose_arg, assert_inputs_exist,
                             assert_outputs_exist, load_matrix_in_any_format,
                             parse_sh_basis_arg, verify_compression_th)
from scilpy.tracking.propagator import ODFPropagator
from scilpy.tracking.rap import RAPContinue, RAPSwitch, RAPHybrid
from scilpy.tracking.seed import CustomSeedsDispenser, SeedGenerator
from scilpy.tracking.tracker import Tracker
from scilpy.tracking.utils import (add_mandatory_options_tracking,
                                   add_out_options, add_seeding_options,
                                   add_tracking_options,
                                   get_global_sf_threshold_mask, get_theta,
                                   verify_seed_options,
                                   verify_streamline_length_options)
from scilpy.version import version_string


def _build_arg_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter,
                                epilog=version_string)

    # Options common to both scripts
    add_mandatory_options_tracking(p, fodf_optional=True)
    track_g = add_tracking_options(p)
    add_seeding_options(p)

    # Options only for here.
    track_g.add_argument('--algo', default='prob', choices=['det', 'prob'],
                         help='Algorithm to use. [%(default)s]')
    add_sphere_arg(track_g, symmetric_only=False)
    track_g.add_argument('--sub_sphere',
                         type=int, default=0,
                         help='Subdivides each face of the sphere into 4^s new'
                              ' faces. [%(default)s]')
    track_g.add_argument('--sfthres_init', metavar='sf_th', type=float,
                         default=0.5, dest='sf_threshold_init',
                         help="Spherical function relative threshold value "
                              "for the \ninitial direction. [%(default)s]")
    track_g.add_argument('--rk_order', metavar="K", type=int, default=1,
                         choices=[1, 2, 4],
                         help="The order of the Runge-Kutta integration used "
                              "for the step function.\n"
                              "For more information, refer to the note in the"
                              " script description. [%(default)s]")
    track_g.add_argument('--max_invalid_nb_points', metavar='MAX', type=float,
                         default=0,
                         help="Maximum number of steps without valid "
                              "direction, \nex: if threshold on ODF or max "
                              "angles are reached.\n"
                              "Default: 0, i.e. do not add points following "
                              "an invalid direction.")
    track_g.add_argument('--forward_only', action='store_true',
                         help="If set, tracks in one direction only (forward) "
                              "given the \ninitial seed. The direction is "
                              "randomly drawn from the ODF.")
    track_g.add_argument('--sh_interp', default='trilinear',
                         choices=['nearest', 'trilinear'],
                         help="Spherical harmonic interpolation: "
                              "nearest-neighbor \nor trilinear. [%(default)s]")
    track_g.add_argument('--mask_interp', default='nearest',
                         choices=['nearest', 'trilinear'],
                         help="Mask interpolation: nearest-neighbor or "
                              "trilinear. [%(default)s]")
    track_g.add_argument(
        '--keep_last_out_point', action='store_true',
        help="If set, keep the last point (once out of the tracking mask) "
             "of \nthe streamline. Default: discard them. This is the default "
             " in \nDipy too. Note that points obtained after an invalid "
             "direction \n(ex when angle is too sharp or sh_threshold not "
             "reached) are \nnever added.")
    track_g.add_argument(
        "--n_repeats_per_seed", type=int, default=1,
        help="By default, each seed position is used only once. This option\n"
             "allows for tracking from the exact same seed n_repeats_per_seed"
             "\ntimes. [%(default)s]")

    r_g = p.add_argument_group('Random seeding options')
    r_g.add_argument('--rng_seed', type=int, default=0,
                     help='Initial value for the random number generator. '
                          '[%(default)s]')
    r_g.add_argument('--skip', type=int, default=0,
                     help="Skip the first N random number. \n"
                          "Useful if you want to create new streamlines to "
                          "add to \na previously created tractogram with a "
                          "fixed --rng_seed.\nEx: If tractogram_1 was created "
                          "with -nt 1,000,000, \nyou can create tractogram_2 "
                          "with \n--skip 1,000,000.")
    rap_g = p.add_argument_group('Region-Adaptive Propagation options')
    rap_mode = rap_g.add_mutually_exclusive_group()
    rap_mode.add_argument('--rap_mask', default=None,
                          help='Region-Adaptive Propagation mask '
                               '(.nii.gz).\nRegion-Adaptive Propagation '
                               'tractography will start within this mask.')
    rap_mode.add_argument('--rap_labels', default=None,
                          help='Region-Adaptive Propagation label volume '
                               '(.nii.gz) .\nVoxel values are integer labels '
                               '(0=background, 1..N=regions) .\nUsed with '
                               '--rap_method switch to select policies per '
                               'label.')
    rap_g.add_argument('--rap_method', default=None,
                       choices=['continue', 'switch'],
                       help="Region-Adaptive Propagation tractography "
                            "method.\n'continue': continues tracking with "
                            "same params,\n'switch': switches tracking "
                            "params inside RAP mask.\n [%(default)s]")
    rap_g.add_argument('--rap_save_entry_exit', default=None,
                       help='Save RAP entry/exit coordinates as a binary '
                            'mask.\nProvide output filename (.nii.gz).')

    m_g = p.add_argument_group('Memory options')
    add_processes_arg(m_g)

    add_out_options(p)
    add_verbose_arg(p)

    return p


def main():
    parser = _build_arg_parser()
    args = parser.parse_args()
    logging.getLogger().setLevel(logging.getLevelName(args.verbose))

    # ------- CHECKS -------
    if not nib.streamlines.is_supported(args.out_tractogram):
        parser.error('Invalid output streamline file format (must be trk or ' +
                     'tck): {0}'.format(args.out_tractogram))

    if args.rap_params:
        with open(args.rap_params, 'r') as f:
            rap_params = json.load(f)
        filenames = [cfg['filename'] for cfg
                     in rap_params.get('methods', {}).values()
                     if 'filename' in cfg]
        assert_inputs_exist(parser, filenames)

    inputs = [args.in_seed, args.in_mask]
    assert_inputs_exist(parser, inputs, optional=args.in_odf)
    assert_outputs_exist(parser, args, args.out_tractogram)

    verify_streamline_length_options(parser, args)
    verify_compression_th(args.compress_th)
    verify_seed_options(parser, args)

    if (args.rap_mask is not None or args.rap_labels is not None) \
            and args.rap_method is None:
        parser.error(
            'Invalid parameter combination. You must choose a RAP method with '
            '--rap_mask or --rap_labels.')
    if args.rap_method == 'continue' and args.rap_mask is None:
        parser.error('RAP method "continue" requires --rap_mask.')
    if args.rap_method == 'switch' and (
            args.rap_mask is None and args.rap_labels is None):
        parser.error(
            'RAP method "switch" requires --rap_mask or --rap_labels.')
    if args.rap_method == 'switch' and args.rap_params is None:
        parser.error(
            'RAP method "switch" requires --rap_params to be specified.')
    if args.rap_params is not None and args.rap_method != 'switch':
        parser.error('--rap_params can only be used with --rap_method switch.')

    if (args.global_sf_rel_thr is not None or
            args.global_sf_abs_thr is not None) and not args.in_odf:
        parser.error('Global SF thresholding requires a global ODF '
                     '(--in_odf).')

    tracts_format = detect_format(args.out_tractogram)
    if tracts_format is not TrkFile and args.save_seeds:
        logging.warning("You have selected option --save_seeds but you are "
                        "not saving your tractogram as a .trk file. \n"
                        "Data_per_point information CANNOT be saved.\n"
                        "Ignoring.")
        args.save_seeds = False

    # ------- PREPARING DATA -------
    theta = gm.math.radians(get_theta(args.theta, args.algo))

    if args.in_odf:
        assert_same_resolution([args.in_mask, args.in_odf, args.in_seed])

    # Choosing our space and origin for this tracking
    # If save_seeds, space and origin must be vox, center. Choosing those
    # values.
    our_space = Space.VOX
    our_origin = Origin('center')

    logging.info("Loading seeding mask.")
    seed_img = nib.load(args.in_seed)
    seed_data = seed_img.get_fdata(caching='unchanged', dtype=float)
    if np.count_nonzero(seed_data) == 0:
        raise IOError('The image {} is empty. '
                      'It can\'t be loaded as '
                      'seeding mask.'.format(args.in_seed))

    seed_res = seed_img.header.get_zooms()[:3]

    # ------- INSTANTIATING SEED GENERATOR -------
    if args.in_custom_seeds:
        seeds = np.squeeze(load_matrix_in_any_format(args.in_custom_seeds))
        seed_generator = CustomSeedsDispenser(seeds, space=our_space,
                                              origin=our_origin)
        nbr_seeds = len(seeds)
    else:
        seed_generator = SeedGenerator(seed_data, seed_res,
                                       space=our_space, origin=our_origin,
                                       n_repeats=args.n_repeats_per_seed)

        if args.npv:
            # toDo. This will not really produce n seeds per voxel, only true
            #  in average.
            nbr_seeds = len(seed_generator.seeds_vox_corner) * args.npv
        elif args.nt:
            nbr_seeds = args.nt
        else:
            # Setting npv = 1.
            nbr_seeds = len(seed_generator.seeds_vox_corner)
        if len(seed_generator.seeds_vox_corner) == 0:
            parser.error('Seed mask "{}" does not have any voxel with'
                         ' value > 0.'.format(args.in_seed))

    logging.info("Loading tracking mask.")
    mask_img = nib.load(args.in_mask)
    mask_data = mask_img.get_fdata(caching='unchanged', dtype=float)

    # ------- INSTANTIATING PROPAGATOR -------
    if args.in_odf:
        logging.info("Loading ODF SH data.")
        odf_sh_img = nib.load(args.in_odf)
        odf_sh_data = odf_sh_img.get_fdata(caching='unchanged', dtype=float)
        odf_sh_res = odf_sh_img.header.get_zooms()[:3]
        dataset = DataVolume(odf_sh_data, odf_sh_res, args.sh_interp)

        sh_basis, is_legacy = parse_sh_basis_arg(args)

        if args.global_sf_rel_thr is not None or \
                args.global_sf_abs_thr is not None:
            sf_mask = get_global_sf_threshold_mask(
                odf_sh_data, args, sh_basis, is_legacy)

            mask_data = np.logical_and(mask_data, sf_mask)

        logging.info("Instantiating propagator.")
        # Converting step size to vox space
        # We only support iso vox for now but allow slightly different vox
        # 1e-3.
        assert np.allclose(np.mean(odf_sh_res[:3]),
                           odf_sh_res, atol=1e-03)
        voxel_size = odf_sh_img.header.get_zooms()[0]
        vox_step_size = args.step_size / voxel_size

        # Using space and origin in the propagator: vox and center, like
        # in dipy.

        propagator = ODFPropagator(
            dataset, vox_step_size, args.rk_order, args.algo, sh_basis,
            args.sf_threshold, args.sf_threshold_init, theta, args.sphere,
            sub_sphere=args.sub_sphere,
            space=our_space, origin=our_origin, is_legacy=is_legacy)
        propagators = {args.in_odf: propagator}

    elif args.rap_method == "switch":
        propagator = None
        propagators = {}
        loaded_datasets = {}
        prev_res = None
        graph_tracking = False
        for label, cfg in rap_params.get('methods', {}).items():
            if cfg.get('propagator').lower() == 'odf':
                filename = cfg['filename']

                # Load data if needed
                if filename not in loaded_datasets:
                    odf_sh_img = nib.load(filename)
                    odf_sh_res = odf_sh_img.header.get_zooms()[:3]
                    voxel_size = odf_sh_img.header.get_zooms()[0]
                    loaded_datasets[filename] = DataVolume(
                        odf_sh_img.get_fdata(caching='unchanged', dtype=float),
                        odf_sh_res, args.sh_interp)
                    if prev_res is not None and odf_sh_res != prev_res:
                        raise Exception(
                            "All files must have the same voxel size.")
                    prev_res = odf_sh_res

                # Get params from rap_policies file
                vox_step_size = cfg.get('step_size', args.step_size) / voxel_size
                sh_basis_name = cfg.get('sh_basis', 'descoteaux07_legacy')
                if sh_basis_name not in ['descoteaux07', 'descoteaux07_legacy', 'tournier07', 'tournier07_legacy']:
                    logging.warning("Invalid choice of sh_basis. You must choose between "
                                    "'descoteaux07', 'descoteaux07_legacy', 'tournier07', or 'tournier07_legacy'. \n"
                                    "Defaulting to 'descoteaux07_legacy'.")
                    sh_basis_name = 'descoteaux07_legacy'
                sh_basis = ('descoteaux07' if 'descoteaux07' in sh_basis_name
                            else 'tournier07')
                algo = cfg.get('algo', args.algo)
                theta = gm.math.radians(get_theta(
                    cfg.get('theta', args.theta), algo))
                is_legacy = 'legacy' in sh_basis_name

                # Build propagator from rap_policies file
                propagators[label] = ODFPropagator(
                    loaded_datasets[filename], vox_step_size, args.rk_order,
                    algo, sh_basis, args.sf_threshold,
                    args.sf_threshold_init, theta, args.sphere,
                    sub_sphere=args.sub_sphere, space=our_space,
                    origin=our_origin, is_legacy=is_legacy)
            elif cfg.get('propagator').lower() == 'graph':
                propagators[label] = cfg['filename']
                graph_tracking = True
                logging.warning("You are using graph tracking. Make sure that " \
                "the seed mask excludes all graph regions. Think of using " \
                "scil_volume_math difference [your seed mask] [graph mask]")
            else:
                raise ValueError(
                    f"Unknown propagator type '{cfg.get('propagator')}"
                    f"for label {label}. Supported types: 'ODF")
        del loaded_datasets

        if not propagators:
            parser.error('No valid propagators found in rap_policies.json.'
                         'Make sure at least one label has a valid '
                         'propagator type.')

    if propagator is None and propagators:
        propagator = next(iter(propagators.values()))

    mask_res = mask_img.header.get_zooms()[:3]
    mask = DataVolume(mask_data, mask_res, args.mask_interp)

    # ------- INSTANTIATING RAP OBJECT -------
    if args.rap_mask:
        logging.info("Loading RAP mask.")
        rap_img = nib.load(args.rap_mask)
        rap_mask_data = get_data_as_mask(rap_img)
        rap_mask_res = rap_img.header.get_zooms()[:3]
        rap_volume = DataVolume(rap_mask_data, rap_mask_res, args.mask_interp)
    elif args.rap_labels:
        logging.info("Loading RAP labels.")
        rap_label_img = nib.load(args.rap_labels)

        # Convert the rap_labels image to int if float
        if np.issubdtype(rap_label_img.get_data_dtype(), np.floating):
            int_data = np.round(rap_label_img.get_fdata()).astype(np.int16)
            rap_label_img = nib.Nifti1Image(int_data, rap_label_img.affine)

        rap_label_data = get_data_as_labels(rap_label_img)
        rap_label_res = rap_label_img.header.get_zooms()[:3]
        rap_volume = DataVolume(rap_label_data, rap_label_res, 'nearest')

    bbox_valid_check = True
    if args.rap_method == "continue":
        rap = RAPContinue(rap_volume, propagator, step_size=vox_step_size)
    elif args.rap_method == "switch":
        if graph_tracking is True:
            rap = RAPHybrid(rap_volume, propagators)
            # Interpolation and path correction (offset) makes some streamlines
            # exit the bounding box. For now, we set the bounding box check to false
            # to be able to save the tractogram. 
            # We should fix the root cause to eventually be able to set
            # the bounding box check to true. 
            bbox_valid_check = False
        else:
            rap = RAPSwitch(rap_volume, propagators)
    else:
        rap = None

    logging.info("Instantiating tracker.")
    tracker = Tracker(propagator, mask, seed_generator, nbr_seeds, args.min_length,
                      args.max_length, args.max_invalid_nb_points,
                      compression_th=args.compress_th,
                      nbr_processes=args.nbr_processes,
                      save_seeds=args.save_seeds,
                      mmap_mode='r+', rng_seed=args.rng_seed,
                      track_forward_only=args.forward_only,
                      skip=args.skip,
                      append_last_point=args.keep_last_out_point,
                      rap=rap, verbose=args.verbose)

    start = time.time()
    logging.info("Tracking...")
    streamlines, seeds = tracker.track()

    str_time = "%.2f" % (time.time() - start)
    logging.info("Tracked {} streamlines (out of {} seeds), in {} seconds.\n"
                 "Now saving..."
                 .format(len(streamlines), nbr_seeds, str_time))

    # save seeds if args.save_seeds is given
    # We seeded (and tracked) in vox, center, which is what is expected for
    # seeds.
    if args.save_seeds:
        data_per_streamline = {'seeds': seeds}
    else:
        data_per_streamline = {}

    # Save RAP entry/exit mask if requested
    if args.rap_save_entry_exit:
        tracker.save_rap_entry_exit_mask(args.rap_save_entry_exit, mask_img)

    # Compared with scil_tracking_local, using sft rather than
    # LazyTractogram to deal with space.
    # Contrary to scilpy or dipy, where space after tracking is vox, here
    # space after tracking is voxmm.
    # Smallest possible streamline coordinate is (0,0,0), equivalent of
    # corner origin (TrackVis)
    sft = StatefulTractogram(streamlines, mask_img,
                             space=our_space, origin=our_origin,
                             data_per_streamline=data_per_streamline)
    save_tractogram(sft, args.out_tractogram, bbox_valid_check=bbox_valid_check)


if __name__ == "__main__":
    main()
