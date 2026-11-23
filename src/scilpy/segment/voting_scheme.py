# -*- coding: utf-8 -*-

import gc
from itertools import product, repeat
import json
import logging
import multiprocessing
import os
import sys
from time import time
import warnings

from dipy.io.streamline import save_tractogram, load_tractogram
from dipy.io.stateful_tractogram import StatefulTractogram
from dipy.segment.clustering import (AveragePointwiseEuclideanMetric,
                                     QuickBundlesX)
from dipy.tracking.streamline import transform_streamlines
import nibabel as nib
from nibabel.streamlines.array_sequence import ArraySequence
from numba import njit
import numpy as np

from scilpy.io.streamlines import streamlines_to_memmap
from scilpy.segment.bundleseg import BundleSeg
from scilpy.utils import get_duration
from scilpy.utils.dipy_hotpath import DIPY_BUNDLESEG, undecorated_dipy

logger = logging.getLogger("BundleSeg")

# These parameters are leftovers from Recobundles.
# Now with BundleSeg, they do not need to be modified.
global MCT, TCT
MCT, TCT = 4, 12
# TCT means Tractogram Clustering Threshold (mm)
# MCT means Model Clustering Threshold (mm)

# Tractograms larger than this are clustered by chunks of (at most) this
# many streamlines, then the chunk centroids are merged. The number of chunks
# only depends on the tractogram size (not on the number of processes), so a
# given seed gives the same clusters for any --processes value.
QBX_CHUNK_SIZE = 100000

_SHARED_RESAMPLED = None
_SHARED_BSG = None


def _can_fork():
    """Fork start method, only where it is the safe default (Linux).
    On macOS fork is available but unsafe (Accelerate BLAS, ObjC runtime)."""
    return (sys.platform.startswith('linux')
            and 'fork' in multiprocessing.get_all_start_methods())


@njit(cache=True)
def _resample_streamlines_numba(data, offsets, lengths, nb_pts):
    """Resample an ArraySequence's flat buffers to (N, nb_pts, 3) float32
    without Python per-streamline iteration (single-threaded, fork-safe).
    Raises ValueError for empty (0-point) streamlines, like dipy's
    set_number_of_points (IndexError)."""
    n = len(lengths)
    out = np.empty((n, nb_pts, 3), dtype=np.float32)
    if n == 0:
        return out
    max_len = 0
    for i in range(n):
        if lengths[i] > max_len:
            max_len = lengths[i]
    cum = np.empty(max_len, dtype=np.float64)
    for i in range(n):
        off = offsets[i]
        m = lengths[i]
        if m == 0:
            raise ValueError('Cannot resample an empty (0-point) streamline.')
        if m == 1:
            for k in range(nb_pts):
                out[i, k, 0] = data[off, 0]
                out[i, k, 1] = data[off, 1]
                out[i, k, 2] = data[off, 2]
            continue
        cum[0] = 0.0
        for j in range(1, m):
            dx = float(data[off + j, 0]) - float(data[off + j - 1, 0])
            dy = float(data[off + j, 1]) - float(data[off + j - 1, 1])
            dz = float(data[off + j, 2]) - float(data[off + j - 1, 2])
            cum[j] = cum[j - 1] + np.sqrt(dx * dx + dy * dy + dz * dz)
        total = cum[m - 1]
        out[i, 0, 0] = data[off, 0]
        out[i, 0, 1] = data[off, 1]
        out[i, 0, 2] = data[off, 2]
        out[i, nb_pts - 1, 0] = data[off + m - 1, 0]
        out[i, nb_pts - 1, 1] = data[off + m - 1, 1]
        out[i, nb_pts - 1, 2] = data[off + m - 1, 2]
        if total == 0.0:
            for k in range(1, nb_pts - 1):
                out[i, k, 0] = data[off, 0]
                out[i, k, 1] = data[off, 1]
                out[i, k, 2] = data[off, 2]
            continue
        step = total / (nb_pts - 1)
        j = 1
        for k in range(1, nb_pts - 1):
            target = k * step
            while j < m - 1 and cum[j] < target:
                j += 1
            seg = cum[j] - cum[j - 1]
            t = (target - cum[j - 1]) / seg if seg > 0.0 else 0.0
            out[i, k, 0] = data[off + j - 1, 0] + t * (
                data[off + j, 0] - data[off + j - 1, 0])
            out[i, k, 1] = data[off + j - 1, 1] + t * (
                data[off + j, 1] - data[off + j - 1, 1])
            out[i, k, 2] = data[off + j - 1, 2] + t * (
                data[off + j, 2] - data[off + j - 1, 2])
    return out


def _qbx_chunk_worker(args):
    start, end, thresholds, chunk_seed, chunk = args
    if chunk is None:
        chunk = _SHARED_RESAMPLED[start:end]
    rng = np.random.RandomState(chunk_seed)
    ordering = rng.permutation(len(chunk))
    qbx = QuickBundlesX(thresholds, metric=AveragePointwiseEuclideanMetric())
    cm = qbx.cluster(chunk, ordering=ordering).get_clusters(len(thresholds))
    return (
        [c.centroid.astype(np.float32) for c in cm],
        [np.asarray(c.indices, dtype=np.uint32) + np.uint32(start)
         for c in cm],
    )


def _fast_qbx_and_merge(resampled, thresholds, rng, nbr_processes=1,
                        chunk_size=QBX_CHUNK_SIZE):
    """
    Run QuickBundlesX + merge on pre-resampled (N, nb_pts, 3) float32
    streamlines.

    Up to chunk_size streamlines, this is dipy's qbx_and_merge (same RNG
    draws, same result). Above, the streamlines are split in
    ceil(N / chunk_size) chunks clustered independently (in parallel when
    nbr_processes > 1), and the chunk centroids are merged. The chunks and
    their seeds only depend on N and rng, so the result does not depend on
    nbr_processes.
    """
    global _SHARED_RESAMPLED
    n = len(resampled)
    n_chunks = max(1, int(np.ceil(n / chunk_size)))
    if n_chunks > 1:
        splits = np.linspace(0, n, n_chunks + 1, dtype=np.int64)
        seeds = rng.randint(0, 2**31 - 1, size=n_chunks)
        nbr_processes = min(nbr_processes, n_chunks)
        use_fork = nbr_processes > 1 and _can_fork()
        # With fork, workers read the chunks from the inherited global.
        tasks = [(int(splits[i]), int(splits[i + 1]), thresholds,
                  int(seeds[i]),
                  None if use_fork or nbr_processes == 1
                  else resampled[splits[i]:splits[i + 1]])
                 for i in range(n_chunks)]
        _SHARED_RESAMPLED = resampled
        try:
            if nbr_processes == 1:
                chunk_results = [_qbx_chunk_worker(t) for t in tasks]
            else:
                ctx = multiprocessing.get_context('fork' if use_fork
                                                  else None)
                with ctx.Pool(nbr_processes) as pool:
                    chunk_results = pool.map(_qbx_chunk_worker, tasks,
                                             chunksize=1)
        finally:
            _SHARED_RESAMPLED = None
        all_centroids = []
        all_indices = []
        for cents, inds in chunk_results:
            all_centroids.extend(cents)
            all_indices.extend(inds)
    else:
        ordering = rng.choice(n, n, replace=False)
        qbx = QuickBundlesX(thresholds,
                            metric=AveragePointwiseEuclideanMetric())
        cm = qbx.cluster(resampled, ordering=ordering).get_clusters(
            len(thresholds))
        all_centroids = [c.centroid.astype(np.float32) for c in cm]
        all_indices = [np.asarray(c.indices, dtype=np.uint32) for c in cm]

    qbx_merge = QuickBundlesX([thresholds[-1]],
                              metric=AveragePointwiseEuclideanMetric())
    merge_order = rng.choice(len(all_centroids), len(all_centroids),
                             replace=False)
    merged = qbx_merge.cluster(all_centroids,
                               ordering=merge_order).get_clusters(1)

    centroids = ArraySequence([c.centroid for c in merged])
    clusters_indices = ArraySequence([
        np.concatenate([all_indices[i] for i in c.indices]).astype(
            np.uint32, copy=False)
        for c in merged
    ])
    clusters_indices._data = clusters_indices._data.astype(
        np.uint32, copy=False)
    return centroids, clusters_indices


class VotingScheme(object):
    def __init__(self, config, atlas_directory, transformation,
                 output_directory, minimal_vote_ratio=0.5,
                 save_empty=False, ignore_metadata=False):
        """
        Parameters
        ----------
        config : dict
            Dictionary containing information relative to bundle recognition.
        atlas_directory : list
            List of all directories to be used as atlas by BundleSeg.
            Must contain all bundles as declared in the config file.
        transformation : numpy.ndarray
            Transformation (4x4) bringing the models into subject space.
        output_directory : str
            Directory name where all files will be saved.
        minimal_vote_ratio : float
            Value for the vote ratio for a streamline to be considered.
            (0 < minimal_vote_ratio < 1)
        save_empty : bool
            If True, save empty files for bundles that were not recognized.
        ignore_metadata : bool
            If True, ignore metadata in the tractogram if present. This will
            only \nconsider the geometry of the streamlines for saving.
        """
        self.config = config
        self.minimal_vote_ratio = minimal_vote_ratio
        self.ignore_metadata = ignore_metadata
        self.save_empty = save_empty

        # Scripts parameters
        if isinstance(atlas_directory, list):
            self.atlas_dir = atlas_directory
        else:
            self.atlas_dir = [atlas_directory]

        self.transformation = transformation
        self.output_directory = output_directory

    def _load_bundles_dictionary(self):
        """
        Using all bundles in the configuration file and the input models
        folders, generate all model filepaths.
        Bundles must exist across all folders.
        """
        bundle_names = []
        bundles_filepath = []
        # Generate all input files based on the config file and model directory
        for key in self.config.keys():
            bundle_names.append(key)
            all_atlas_models = product(self.atlas_dir, [key])

            tmp_list = [os.path.join(tag, bundle)
                        for tag, bundle in all_atlas_models]
            for filepath in tmp_list:
                if not os.path.isfile(filepath):
                    basename = os.path.basename(filepath)
                    tmp_list.remove(filepath)
                    bundle_names.remove(basename)

            if len(tmp_list) > 0:
                bundles_filepath.append(tmp_list)

        logger.info(f"{len(self.atlas_dir)} sub-model directories were found. "
                    f"with {len(bundle_names)} model bundles total")

        model_bundles_dict = {}
        bundle_counts = []
        for i, basename in enumerate(bundle_names):
            count = 0
            for j, filename in enumerate(bundles_filepath[i]):
                if not os.path.isfile(filename):
                    continue
                count += 1

                model_bundles_dict[filename] = self.config[basename]
            bundle_counts.append(count)

        if sum(bundle_counts) == 0:
            raise IOError("No model bundles found, check input directory.")

        return model_bundles_dict, bundle_names, bundle_counts

    def _find_max_in_sparse_matrix(self, bundle_id, min_vote,
                                   bundles_wise_vote):
        """
        Will find the maximum values of a specific row (bundle_id), make
        sure they are the maximum values across bundles (argmax) and above the
        min_vote threshold. Return the indices respecting all three conditions.

        Parameters
        ----------
        bundle_id : int
            Indices of the bundles in the csr_matrix.
        min_vote : int
            Minimum value for considering (voting).
        bundles_wise_vote : scipy.sparse.csr_matrix
            bundles-wise sparse matrix use for voting.

        Returns
        -------
        streamlines_ids : numpy.ndarray
            Indices of the streamlines that are above the min_vote
            threshold and are the maximum values across bundles.
        """
        if min_vote == 0:
            streamlines_ids = np.asarray([], dtype=np.uint32)
            return streamlines_ids

        streamlines_ids = np.argwhere(bundles_wise_vote[bundle_id] >= min_vote)
        streamlines_ids = np.asarray(streamlines_ids, dtype=np.uint32)

        return streamlines_ids.reshape((-1,))

    def _extract_results(self, bundle_names, minimum_vote,
                         bundles_wise_vote, bundles_wise_score):
        """
        Apply the vote threshold and gather the final indices and scores of
        each bundle.

        Parameters
        ----------
        bundle_names : list
            Bundle names as defined in the configuration file.
        minimum_vote : np.ndarray
            Minimum number of votes for each bundle.
        bundles_wise_vote : np.ndarray
            Votes of shape (nbr_bundles x nbr_streamlines).
        bundles_wise_score : np.ndarray
            Mean scores of shape (nbr_bundles x nbr_streamlines).

        Returns
        -------
        results_dict : dict
            {basename: {"indices": list, "scores": list}}, with indices into
            the concatenation of all input tractograms.
        """
        results_dict = {}
        for bundle_id in range(len(bundle_names)):
            basename = os.path.splitext(bundle_names[bundle_id])[0]
            if basename in results_dict:
                continue
            streamlines_id = self._find_max_in_sparse_matrix(
                bundle_id, minimum_vote[bundle_id], bundles_wise_vote)
            logger.info(f"{bundle_names[bundle_id]} final recognition got "
                        f"{len(streamlines_id)} streamlines")
            scores = np.array([], dtype=np.float16)
            if len(streamlines_id) > 0:
                scores = bundles_wise_score[
                    bundle_id, streamlines_id].flatten()
            results_dict[basename] = {"indices": streamlines_id.tolist(),
                                      "scores": scores.tolist()}
        return results_dict

    def _save_recognized_bundles(self, input_tractograms_path, reference,
                                 bundle_names, results_dict, extension):
        """
        Will save multiple TRK/TCK file and results.json (contains indices)
        To preserve DPS and DPP but preserve memory, will reload each input
        tractogram.

        Parameters
        ----------
        input_tractograms_path : list
            List of input tractograms path used to reload the streamlines.
        reference : str
            Reference file for the header.
        bundle_names : list
            Bundle names as defined in the configuration file.
            Will save the bundle using that filename and the extension.
        results_dict : dict
            Output of _extract_results.
        extension : str
            Extension for file saving (TRK or TCK).
        """
        single_input = len(input_tractograms_path) == 1
        results_sft = {}
        empty_template = None
        tot_sft_len = 0

        # To avoid loading all input tractograms to slice them, reload each
        # one after the other and keep track of the indices/streamlines only
        for in_tractogram in input_tractograms_path:
            # No bbox check on the whole tractogram: it makes several
            # full-size copies (RAM peak of the whole script) and each saved
            # bundle goes through remove_invalid_streamlines anyway.
            sft = load_tractogram(in_tractogram, reference,
                                  bbox_valid_check=False)
            curr_sft_len = len(sft)
            for bundle_id in range(len(bundle_names)):
                # All models of the same bundle have the same basename
                basename = os.path.splitext(bundle_names[bundle_id])[0]
                streamlines_id = np.asarray(
                    results_dict[basename]["indices"], dtype=np.int64)

                # Need to make sure the indices are valid for this sft
                # Convert back to local indices (for this sft)
                if len(sft) and len(streamlines_id):
                    streamlines_id = streamlines_id[
                        streamlines_id >= tot_sft_len]
                    streamlines_id = streamlines_id[
                        streamlines_id < tot_sft_len + curr_sft_len]
                elif not (single_input and self.save_empty):
                    continue

                if len(streamlines_id) > 0:
                    new_sft = sft[streamlines_id - tot_sft_len]
                else:
                    new_sft = StatefulTractogram.from_sft([], sft)

                if single_input:
                    if len(new_sft) > 0 or self.save_empty:
                        new_sft.remove_invalid_streamlines()
                        save_tractogram(new_sft, os.path.join(
                            self.output_directory, basename + extension))
                    del new_sft
                elif basename in results_sft:
                    try:
                        results_sft[basename] += new_sft
                    except ValueError:
                        # This error message will be raised if the
                        # DPP and DPS are not the same across (+= operator)
                        raise ValueError(f"Could not merge SFT for {basename}, "
                                         f"try --ignore_metadata.")
                else:
                    results_sft[basename] = new_sft
            if empty_template is None:
                empty_template = StatefulTractogram.from_sft([], sft)
            del sft
            tot_sft_len += curr_sft_len

        # Bundles found in no input tractogram
        if not single_input and self.save_empty:
            for bundle_name in bundle_names:
                basename = os.path.splitext(bundle_name)[0]
                if basename not in results_sft:
                    results_sft[basename] = empty_template

        # Save merged bundles when multiple input tractograms were given
        for basename in results_sft:
            sft = results_sft[basename]
            if len(sft) > 0 or self.save_empty:
                sft.remove_invalid_streamlines()
                save_tractogram(sft, os.path.join(self.output_directory,
                                                  basename + extension))

        out_logfile = os.path.join(self.output_directory, "results.json")
        with open(out_logfile, "w") as outfile:
            json.dump(results_dict, outfile)

    def __call__(self, input_tractograms_path, nbr_processes=1, seed=None,
                 reference=None):
        """
        Entry point function that generate the 'stack' of commands for
        dispatching and launch them using multiprocessing.

        Parameters
        ----------
        input_tractograms_path : str
            Filepath of the whole brain tractogram to segment.
        nbr_processes : int
            Number of processes used for the parallel bundle recognition.
        seed : int
            Seed for the RandomState.
        """
        global _SHARED_BSG
        # Load the subject tractogram without copying when there is one file
        load_timer = time()
        reference = input_tractograms_path[0] if reference is None else reference

        wb_streamlines = nib.streamlines.load(
            input_tractograms_path[0]).streamlines
        for in_tractogram in input_tractograms_path[1:]:
            wb_streamlines.extend(
                nib.streamlines.load(in_tractogram).streamlines)
        len_wb_streamlines = len(wb_streamlines)

        logger.debug(f"Tractogram {input_tractograms_path} with "
                     f"{len_wb_streamlines} streamlines "
                     f"is loaded in {get_duration(load_timer)} seconds")

        total_timer = time()
        # Each type of bundle is processed separately
        model_bundles_dict, bundle_names, bundle_count = \
            self._load_bundles_dictionary()

        # Write float16 memmap and resample to 12 pts, then free the full
        # float32 streamlines BEFORE running QuickBundlesX.
        tmp_dir, tmp_memmap_filenames = streamlines_to_memmap(wb_streamlines,
                                                              "float16")
        cluster_timer = time()
        resampled = _resample_streamlines_numba(
            wb_streamlines._data, wb_streamlines._offsets,
            wb_streamlines._lengths, 12)
        del wb_streamlines
        gc.collect()

        thresholds = [45, 35, 25, TCT]
        rng = np.random.RandomState(seed)
        with warnings.catch_warnings(record=True) as _:
            with undecorated_dipy(DIPY_BUNDLESEG):
                centroids, clusters_indices = _fast_qbx_and_merge(
                    resampled, thresholds, rng, nbr_processes=nbr_processes)
        del resampled
        gc.collect()

        logger.info(f"QBx with seed {seed} at {TCT}mm took "
                    f"{get_duration(cluster_timer)}sec. gave "
                    f"{len(centroids)} centroids")

        bsg = BundleSeg(tmp_memmap_filenames, self.transformation,
                        clusters_indices, centroids, rng=rng)
        # Every model starts from the same RNG state (as when each task got
        # its own pickled copy of bsg), so the result does not depend on the
        # order of the tasks nor on which worker runs them.
        rng_state = rng.get_state()

        use_fork = nbr_processes > 1 and _can_fork()
        with undecorated_dipy(DIPY_BUNDLESEG, carriers=[bsg]):
            if nbr_processes == 1:
                tasks = list(zip(repeat(bsg), model_bundles_dict.keys(),
                                 model_bundles_dict.values(),
                                 repeat(bundle_names), repeat(rng_state)))
                all_recognized_dict = [single_recognize(t) for t in tasks]
            elif use_fork:
                _SHARED_BSG = bsg
                try:
                    tasks = list(zip(repeat(None), model_bundles_dict.keys(),
                                     model_bundles_dict.values(),
                                     repeat(bundle_names),
                                     repeat(rng_state)))
                    ctx = multiprocessing.get_context('fork')
                    with ctx.Pool(nbr_processes) as pool:
                        all_recognized_dict = list(pool.imap(
                            single_recognize, tasks))
                finally:
                    _SHARED_BSG = None
            else:
                tasks = list(zip(repeat(bsg), model_bundles_dict.keys(),
                                 model_bundles_dict.values(),
                                 repeat(bundle_names), repeat(rng_state)))
                with multiprocessing.Pool(nbr_processes) as pool:
                    all_recognized_dict = list(pool.imap(
                        single_recognize, tasks))
        del bsg, clusters_indices, centroids

        logger.info(f"BundleSeg took {get_duration(total_timer)} sec. for "
                    f"{len(bundle_names)} bundles from {len(self.atlas_dir)} atlas")

        bundles_wise_vote = np.zeros((len(bundle_names),
                                      len_wb_streamlines),
                                     dtype=np.uint8)
        bundles_wise_score = np.zeros((len(bundle_names),
                                       len_wb_streamlines),
                                      dtype=np.float16)

        # Results are summed in task order (pool.imap, not imap_unordered):
        # float16 accumulation is order-dependent.
        for bundle_id, recognized_indices, recognized_scores in all_recognized_dict:
            if recognized_indices is not None:
                if len(recognized_indices) == 0:
                    continue

                bundles_wise_vote[bundle_id, recognized_indices.T] += 1
                bundles_wise_score[bundle_id,
                                   recognized_indices.T] += recognized_scores
        del all_recognized_dict

        bundles_wise_score[bundles_wise_vote != 0] \
            /= bundles_wise_vote[bundles_wise_vote != 0]

        # Once everything was run, save the results using a voting system
        minimum_vote = np.array(bundle_count) * self.minimal_vote_ratio
        minimum_vote[np.logical_and(minimum_vote > 0, minimum_vote < 1)] = 1
        minimum_vote = minimum_vote.astype(np.uint8)

        # Extract final indices & scores and free the dense vote/score arrays
        # before reloading the tractograms for saving.
        results_dict = self._extract_results(bundle_names, minimum_vote,
                                             bundles_wise_vote,
                                             bundles_wise_score)
        del bundles_wise_vote, bundles_wise_score
        gc.collect()

        _, ext = os.path.splitext(input_tractograms_path[0])

        save_timer = time()
        self._save_recognized_bundles(input_tractograms_path,
                                      reference,
                                      bundle_names, results_dict, ext)
        tmp_dir.cleanup()
        saved_bundles = [f for f in os.listdir(self.output_directory)
                         if os.path.splitext(f)[1] in [".trk", ".tck"]]
        logger.info(f"Saving of {len(saved_bundles)} files in "
                    f"{self.output_directory} took "
                    f"{get_duration(save_timer)} sec.")


def single_recognize_parallel(args):
    """Wrapper function to multiprocess recobundles execution."""
    rbx = args[0]
    model_filepath = args[1]
    bundle_pruning_thr, model_bundle = args[2]
    bundle_names = args[3]
    return single_recognize(rbx, model_filepath, model_bundle,
                            bundle_pruning_thr, bundle_names)


def single_recognize(args):
    """
    Recobundle for a single bundle.

    Parameters
    ----------
    bsg : Object
        Initialize BundleSeg object with QBx ClusterMap as values
    model_filepath : str
        Path to the model bundle file
    model_bundle: ArraySequence
        Model bundle.
    bundle_pruning_thr : float
        Threshold for pruning the model bundle
    bundle_names : list
        List of string with bundle names for models (to get bundle_id)
    rng_state : tuple, optional
        State given to bsg.rng before the recognition (same for all models).

    Returns
    -------
    transf_neighbor : tuple
        bundle_id : (int)
            Unique value to each bundle to identify them.
        recognized_indices : (numpy.ndarray)
            Streamlines indices from the original tractogram.
        recognized_scores : (numpy.ndarray)
            Scores of the recognized streamlines.
    """
    bsg = args[0] if args[0] is not None else _SHARED_BSG
    model_filepath = args[1]
    bundle_pruning_thr = args[2]
    bundle_names = args[3]
    if len(args) > 4 and args[4] is not None:
        bsg.rng = np.random.RandomState()
        bsg.rng.set_state(args[4])

    model_bundle = nib.streamlines.load(model_filepath).streamlines
    model_bundle = transform_streamlines(model_bundle,
                                         bsg.transformation)

    # Use for logging and finding the bundle_id
    shorter_tag, ext = os.path.splitext(os.path.basename(model_filepath))

    # Now hardcoded (not useful with FSS from Etienne)
    slr_transform_type = "similarity"

    recognize_timer = time()
    results = bsg.recognize(model_bundle,
                            model_clust_thr=MCT,
                            pruning_thr=bundle_pruning_thr,
                            slr_transform_type=slr_transform_type,
                            identifier=shorter_tag)
    recognized_indices, recognized_scores = results
    del model_bundle._data, model_bundle

    logger.info(f"Model {shorter_tag} recognized {len(recognized_indices)} "
                "streamlines")
    logger.debug(f"Model {model_filepath} with parameters tct={TCT}, mct={MCT}, "
                 f"bpt={bundle_pruning_thr} "
                 f"took {get_duration(recognize_timer)} sec.")

    bundle_id = bundle_names.index(shorter_tag+ext)
    return bundle_id, recognized_indices, recognized_scores
