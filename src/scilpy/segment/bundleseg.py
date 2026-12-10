# -*- coding: utf-8 -*-

import gc
from itertools import chain
import logging
from time import time
import warnings

from dipy.align.streamlinear import (BundleMinDistanceMetric,
                                     StreamlineLinearRegistration)
from dipy.segment.fss import FastStreamlineSearch, nearest_from_matrix_col
from dipy.tracking.streamlinespeed import set_number_of_points
from dipy.segment.clustering import qbx_and_merge
from dipy.tracking.distances import bundles_distances_mdf
from dipy.tracking.streamline import (select_random_set_of_streamlines,
                                      transform_streamlines)
from nibabel.streamlines.array_sequence import ArraySequence
from numba import njit
import numpy as np
from scipy.sparse import coo_array, vstack

from scilpy.io.streamlines import reconstruct_streamlines_from_memmap
from scilpy.utils import get_duration

logger = logging.getLogger('BundleSeg')


@njit(cache=True)
def _mdf_pairs_within(q_slines, ref_slines, ids_s, ids_ref, radius):
    """
    For each candidate pair (ids_s[k], ids_ref[k]), the mean Euclidean
    distance between the two (nb_pts, 3) float32 streamlines, without
    gathering copies of the streamlines. Same float32 operations and
    summation order as numpy's dipy.segment.metric.mean_euclidean_distance
    (pairwise sum for the mean), so the distances are bit-identical.
    Returns the indices of the pairs with distance < radius and the
    distances.
    """
    n_pairs = len(ids_s)
    nb_pts = q_slines.shape[1]
    keep = np.empty(n_pairs, dtype=np.int64)
    dist = np.empty(n_pairs, dtype=np.float32)
    v = np.empty(nb_pts, dtype=np.float32)
    radius32 = np.float32(radius)
    n_keep = 0
    for k in range(n_pairs):
        a = q_slines[ids_s[k]]
        b = ref_slines[ids_ref[k]]
        for p in range(nb_pts):
            dx = np.float32(a[p, 0] - b[p, 0])
            dy = np.float32(a[p, 1] - b[p, 1])
            dz = np.float32(a[p, 2] - b[p, 2])
            v[p] = np.sqrt(np.float32(np.float32(dx * dx + dy * dy)
                                      + dz * dz))
        if nb_pts >= 8:
            # numpy pairwise summation (8 partial sums, then the rest)
            t = np.float32(np.float32(np.float32(v[0] + v[1])
                                      + np.float32(v[2] + v[3]))
                           + np.float32(np.float32(v[4] + v[5])
                                        + np.float32(v[6] + v[7])))
            for p in range(8, nb_pts):
                t = np.float32(t + v[p])
        else:
            t = np.float32(0)
            for p in range(nb_pts):
                t = np.float32(t + v[p])
        d = np.float32(t / np.float32(nb_pts))
        if d < radius32:
            keep[n_keep] = k
            dist[n_keep] = d
            n_keep += 1
    return keep[:n_keep], dist[:n_keep]


@njit(cache=True)
def _bin_pairs_within(q_slines, ref_slines, q_mpts, ref_mpts, q_ids, ref_ids,
                      l1_max, radius):
    """
    All pairs (q_ids[i], ref_ids[j]) of one bin with mean Euclidean distance
    < radius. Candidates are first filtered by the L1 distance of their
    mean-points (<= l1_max, in float64, as dipy's cKDTree query), then
    refined with the same float32 operations as numpy's
    mean_euclidean_distance (bit-identical distances).
    """
    nb_pts = q_slines.shape[1]
    n_mdims = q_mpts.shape[1]
    cap = 1024
    out_s = np.empty(cap, dtype=np.int64)
    out_r = np.empty(cap, dtype=np.int64)
    out_d = np.empty(cap, dtype=np.float32)
    v = np.empty(nb_pts, dtype=np.float32)
    radius32 = np.float32(radius)
    n_out = 0
    for i in range(len(q_ids)):
        qi = q_ids[i]
        a = q_slines[qi]
        for j in range(len(ref_ids)):
            rj = ref_ids[j]
            l1 = 0.0
            for m in range(n_mdims):
                l1 += abs(np.float64(q_mpts[qi, m]) - np.float64(ref_mpts[rj, m]))
            if l1 > l1_max:
                continue
            b = ref_slines[rj]
            for p in range(nb_pts):
                dx = np.float32(a[p, 0] - b[p, 0])
                dy = np.float32(a[p, 1] - b[p, 1])
                dz = np.float32(a[p, 2] - b[p, 2])
                v[p] = np.sqrt(np.float32(np.float32(dx * dx + dy * dy)
                                          + dz * dz))
            if nb_pts >= 8:
                t = np.float32(np.float32(np.float32(v[0] + v[1])
                                          + np.float32(v[2] + v[3]))
                               + np.float32(np.float32(v[4] + v[5])
                                            + np.float32(v[6] + v[7])))
                for p in range(8, nb_pts):
                    t = np.float32(t + v[p])
            else:
                t = np.float32(0)
                for p in range(nb_pts):
                    t = np.float32(t + v[p])
            d = np.float32(t / np.float32(nb_pts))
            if d < radius32:
                if n_out == cap:
                    cap *= 2
                    tmp_s = np.empty(cap, dtype=np.int64)
                    tmp_r = np.empty(cap, dtype=np.int64)
                    tmp_d = np.empty(cap, dtype=np.float32)
                    tmp_s[:n_out] = out_s[:n_out]
                    tmp_r[:n_out] = out_r[:n_out]
                    tmp_d[:n_out] = out_d[:n_out]
                    out_s, out_r, out_d = tmp_s, tmp_r, tmp_d
                out_s[n_out] = qi
                out_r[n_out] = rj
                out_d[n_out] = d
                n_out += 1
    return out_s[:n_out], out_r[:n_out], out_d[:n_out]


class _FastStreamlineSearch(FastStreamlineSearch):
    """
    dipy's FastStreamlineSearch with the same results, but without one
    Python iteration per streamline: streamlines are resampled in one call
    and the candidate pairs of each bin are refined by a numba kernel
    (same float32 operations, same pairs).
    """

    # Max (n_query * n_ref) pairs in a bin for which brute-force L1+MDF
    # refinement in numba is used instead of cKDTree.query_ball_point.
    BRUTE_FORCE_MAX_PAIRS = 50000

    _REQUIRED_DIPY_ATTRS = (
        'ref_slines', 'ref_nb_slines', 'bin_dict', 'nb_mpts',
        'bidirectional', 'max_radius', 'resampling',
        '_slines_mean_points', '_barycenters_binning', '_slines_barycenters',
    )

    def _brute_force(self, n_query, n_ref):
        return n_query * n_ref <= self.BRUTE_FORCE_MAX_PAIRS

    def _resample(self, streamlines):
        s = np.zeros([len(streamlines), self.resampling, 3],
                     dtype=np.float32)
        if len(streamlines) == 0:
            return s
        if not isinstance(streamlines, ArraySequence):
            streamlines = ArraySequence(streamlines)
        lengths = np.asarray(streamlines._lengths)
        long_ids = np.flatnonzero(lengths >= 2)
        if len(long_ids):
            subset = streamlines[long_ids] if len(long_ids) < len(lengths) \
                else streamlines
            subset = subset.copy()
            subset._data = subset._data.astype(np.float32, copy=False)
            s[long_ids] = np.asarray(
                set_number_of_points(subset, nb_points=self.resampling))
        for i in np.flatnonzero(lengths < 2):
            s[i] = streamlines[i]
        return s

    def radius_search(self, streamlines, radius, use_negative=True):
        if not all(hasattr(self, attr) for attr in self._REQUIRED_DIPY_ATTRS):
            return super().radius_search(streamlines, radius,
                                         use_negative=use_negative)
        if radius > self.max_radius:
            raise ValueError("radius should be smaller or equal to the given"
                             "\n 'max_radius' in FastStreamlineSearch init")

        q_slines = self._resample(streamlines)
        q_nb_slines = len(q_slines)
        q_baryc = self._slines_barycenters(q_slines)
        u_bin, binned_slines_ids = self._barycenters_binning(q_baryc)
        q_mpts = self._slines_mean_points(q_slines)
        if getattr(self, 'ref_mpts', None) is None:
            self.ref_mpts = self._slines_mean_points(self.ref_slines)
        l1_sum_dist = 1.73205081 * radius * self.nb_mpts

        list_id, list_id_ref, list_dist = [], [], []
        for i, bin_id in enumerate(u_bin):
            if bin_id not in self.bin_dict:
                continue
            slines_id_ref, ref_tree = self.bin_dict[bin_id]
            slines_id = binned_slines_ids[i]
            if self._brute_force(len(slines_id), len(slines_id_ref)):
                ids_s, ids_ref, d = _bin_pairs_within(
                    q_slines, self.ref_slines, q_mpts, self.ref_mpts,
                    np.asarray(slines_id, dtype=np.int64),
                    np.asarray(slines_id_ref, dtype=np.int64),
                    l1_sum_dist, radius)
            else:
                res = ref_tree.query_ball_point(q_mpts[slines_id],
                                                l1_sum_dist, p=1)
                counts = np.fromiter(map(len, res), dtype=np.intp,
                                     count=len(res))
                total = int(counts.sum())
                if total == 0:
                    continue
                ref_local = np.fromiter(chain.from_iterable(res),
                                        dtype=np.intp, count=total)
                ids_s = np.repeat(slines_id, counts)
                ids_ref = slines_id_ref[ref_local]
                keep, d = _mdf_pairs_within(q_slines, self.ref_slines, ids_s,
                                            ids_ref, radius)
                ids_s, ids_ref = ids_s[keep], ids_ref[keep]
            list_id.append(ids_s)
            list_id_ref.append(ids_ref)
            list_dist.append(d)

        if len(list_id) > 0:
            ids_in = np.hstack(list_id)
            ids_ref = np.hstack(list_id_ref)
            dist = np.hstack(list_dist)
            if self.bidirectional:
                flipped = ids_ref >= self.ref_nb_slines
                ids_ref[flipped] -= self.ref_nb_slines
                if use_negative:
                    dist[flipped] *= -1.0
            return coo_array((dist, (ids_in, ids_ref)),
                             shape=(q_nb_slines, self.ref_nb_slines))
        return coo_array((q_nb_slines, self.ref_nb_slines))


def _transform_to_float16(streamlines, matrix):
    """
    Apply a 4x4 transformation to streamlines and store the result as
    float16 (for memory management).
    """
    transformed = transform_streamlines(streamlines, matrix)
    transformed._data = transformed._data.astype(np.float16)
    return transformed


class BundleSeg(object):
    """
    This class is a 'remastered' version of the Dipy Recobundles class.
    Made to be used in sync with the voting_scheme.
    Adapted in many way for HPC processing and increase control over
    parameters and logger.
    However, in essence they do the same thing.
    https://github.com/nipy/dipy/blob/master/dipy/segment/bundles.py

    Only the data shared by all bundles is stored on the object: the
    tractogram (as memmaps), its QBx clusters and centroids, and the random
    generator. Each step of recognize() receives its inputs as arguments and
    returns its outputs.

    References
    ----------
    [1] Garyfallidis et al. Recognition of white matter
        bundles using local and global streamline-based registration and
        clustering, Neuroimage, 2017.
    """

    def __init__(self, memmap_filenames, clusters_indices, wb_centroids,
                 rng=None):
        """
        Parameters
        ----------
        memmap_filenames : tuple
            tuple of filenames for the data, offsets and lengths.
        clusters_indices: ArraySequence
            ArraySequence containing the indices of the streamlines per
            cluster.
        wb_centroids : list of numpy.ndarray
            List contaning the average streamline per cluster as obtained
            from qbx.
        rng : RandomState
            If None then RandomState is initialized internally.
        """
        self.memmap_filenames = memmap_filenames
        self.wb_clusters_indices = clusters_indices
        self.wb_centroids = wb_centroids
        self.rng = rng

        # For memory management
        self.wb_centroids._data = self.wb_centroids._data.astype(np.float16)

    def recognize(self, model_bundle,
                  model_clust_thr=8, pruning_thr=8,
                  slr_transform_type='similarity', identifier=None):
        """
        Recognize the streamlines of the tractogram that belong to the model
        bundle:
        1. Cluster the model (QBx).
        2. Keep the tractogram clusters within 16 mm of the model.
        3. Register the model to these clusters (local SLR).
        4. Keep the tractogram clusters within 14 mm of the registered model.
        5. Keep the streamlines of these clusters that are within
           pruning_thr of the registered model.

        Parameters
        ----------
        model_bundle : list or ArraySequence
            Model bundle as loaded by the nibabel API.
        model_clust_thr : obj
            Distance threshold (mm) for model clustering (QBx)
        pruning_thr : int
            Distance threshold (mm) for the final pruning.
        slr_transform_type : str
            Define the transformation for the local SLR.
            [translation, rigid, similarity, scaling]
        identifier : str
            Identify the current bundle being recognized for the logger.

        Returns
        -------
        indices : numpy.ndarray
            Indices (in the tractogram) of the recognized streamlines.
            Empty list if nothing was recognized.
        scores : numpy.ndarray
            Distance of each recognized streamline to the model.
            Empty list if nothing was recognized.
        """
        model_centroids = self._cluster_model_bundle(model_bundle,
                                                     model_clust_thr,
                                                     identifier=identifier)

        neighb_indices, neighb_centroids = self._reduce_search_space(
            model_centroids, neighbors_reduction_thr=16)
        if neighb_indices.size == 0:
            if identifier:
                logger.error(f'{identifier} did not find any neighbors in '
                             'the tractogram (first search space '
                             'reduction, 16 mm)')
            return [], []

        slr_matrix = self._register_model_to_neighb(
            model_centroids, neighb_centroids,
            slr_transform_type=slr_transform_type)
        del neighb_centroids

        # The model streamlines and centroids are moved together, so the
        # second search space reduction and the pruning both use the
        # registered model.
        model_streamlines = _transform_to_float16(model_bundle, slr_matrix)
        model_centroids = _transform_to_float16(model_centroids, slr_matrix)

        neighb_indices, _ = self._reduce_search_space(
            model_centroids, neighbors_reduction_thr=14)
        if neighb_indices.size == 0:
            if identifier:
                logger.error(f'{identifier} did not find any neighbors in '
                             'the tractogram (second search space '
                             'reduction, 14 mm, after the local SLR)')
            return [], []
        del model_centroids
        gc.collect()

        return self._prune_far_from_model(model_streamlines, neighb_indices,
                                          pruning_thr=pruning_thr)

    def _cluster_model_bundle(self, model_bundle, model_clust_thr,
                              identifier=None):
        """
        Compute QBx for the model and log information.

        Parameters
        ----------
        model_bundle : list or ArraySequence
            Model bundle.
        model_clust_thr : float
            Distance in mm for clustering.
        identifier : str
            Name of the bundle for the logger.

        Returns
        -------
        model_centroids : ArraySequence
            Centroids of the model clusters (float16).
        """
        thresholds = [30, 20, 15, model_clust_thr]
        model_cluster_map = qbx_and_merge(model_bundle, thresholds,
                                          nb_pts=12,
                                          rng=self.rng,
                                          verbose=False)

        model_centroids = ArraySequence(model_cluster_map.centroids)
        model_centroids._data = model_centroids._data.astype(np.float16)

        len_centroids = len(model_centroids)
        if len_centroids > 1000:
            logger.warning(f'Model {identifier} simplified at threshold '
                           f'{model_clust_thr}mm with {len_centroids} '
                           'centroids')

        return model_centroids

    def _reduce_search_space(self, model_centroids,
                             neighbors_reduction_thr=18):
        """
        Discard the tractogram clusters too far from the model.

        Parameters
        ----------
        model_centroids : ArraySequence
            Centroids of the model clusters.
        neighbors_reduction_thr : float
            Distance in mm (MDF between centroids) above which a tractogram
            cluster is discarded.

        Returns
        -------
        neighb_indices : numpy.ndarray
            Indices (in the tractogram) of the streamlines of the clusters
            kept (uint32).
        neighb_centroids : ArraySequence
            Centroids of the clusters kept (float16).
        """
        centroid_matrix = bundles_distances_mdf(model_centroids,
                                                self.wb_centroids)
        centroid_matrix = centroid_matrix.astype(np.float16)
        centroid_matrix[centroid_matrix >
                        neighbors_reduction_thr] = np.inf

        mins = np.min(centroid_matrix, axis=0)
        close_clusters_indices = np.array(np.where(mins != np.inf)[0],
                                          dtype=np.uint32)

        if close_clusters_indices.size == 0:
            return np.empty(0, dtype=np.uint32), ArraySequence()

        neighb_indices = np.concatenate(
            [self.wb_clusters_indices[i] for i in close_clusters_indices]
        ).astype(np.uint32, copy=False)

        neighb_centroids = ArraySequence([self.wb_centroids[i]
                                          for i in close_clusters_indices])
        neighb_centroids._data = neighb_centroids._data.astype(np.float16)

        return neighb_indices, neighb_centroids

    def _register_model_to_neighb(self, model_centroids, neighb_centroids,
                                  select_model=250, select_target=250,
                                  slr_transform_type='similarity'):
        """
        Local streamline-based linear registration (SLR) between the model
        centroids and the neighborhood centroids.

        Parameters
        ----------
        model_centroids : ArraySequence
            Centroids of the model clusters.
        neighb_centroids : ArraySequence
            Centroids of the tractogram clusters near the model.
        select_model : int
            Maximum number of clusters to select from the model.
        select_target : int
            Maximum number of clusters to select from the neighborhood.
        slr_transform_type : str
            Define the transformation for the local SLR.
            [translation, rigid, similarity, scaling].

        Returns
        -------
        matrix : numpy.ndarray
            4x4 transformation moving the model onto the neighborhood.
        """
        possible_slr_transform_type = {'translation': 0, 'rigid': 1,
                                       'similarity': 2, 'scaling': 3}

        static = select_random_set_of_streamlines(model_centroids,
                                                  select_model, rng=self.rng)
        moving = select_random_set_of_streamlines(neighb_centroids,
                                                  select_target, rng=self.rng)

        # Tuple 0,1,2 are the min & max bound in x,y,z for translation
        # Tuple 3,4,5 are the min & max bound in x,y,z for rotation
        # Tuple 6,7,8 are the min & max bound in x,y,z for scaling
        # For uniform scaling (similarity), tuple #6 is enough
        bounds_dof = [(-20, 20), (-20, 20), (-20, 20),
                      (-10, 10), (-10, 10), (-10, 10),
                      (0.8, 1.2), (0.8, 1.2), (0.8, 1.2)]
        metric = BundleMinDistanceMetric(num_threads=1)
        slr_transform_type_id = possible_slr_transform_type[slr_transform_type]
        if slr_transform_type_id >= 0:
            init_transfo_dof = np.zeros(3)
            slr = StreamlineLinearRegistration(metric=metric,
                                               method="L-BFGS-B",
                                               x0=init_transfo_dof,
                                               bounds=bounds_dof[:3],
                                               num_threads=1)
            slm = slr.optimize(static, moving)

        if slr_transform_type_id >= 1:
            init_transfo_dof = np.zeros(6)
            init_transfo_dof[:3] = slm.xopt

            slr = StreamlineLinearRegistration(metric=metric,
                                               x0=init_transfo_dof,
                                               bounds=bounds_dof[:6],
                                               num_threads=1)
            slm = slr.optimize(static, moving)

        if slr_transform_type_id >= 2:
            init_transfo_dof = np.zeros(7)
            init_transfo_dof[:6] = slm.xopt
            init_transfo_dof[6] = 1.

            slr = StreamlineLinearRegistration(metric=metric,
                                               x0=init_transfo_dof,
                                               bounds=bounds_dof[:7],
                                               num_threads=1)
            slm = slr.optimize(static, moving)

        if slr_transform_type_id >= 3:
            init_transfo_dof = np.zeros(9)
            init_transfo_dof[:6] = slm.xopt[:6]
            init_transfo_dof[6:] = np.array((slm.xopt[6],) * 3)

            slr = StreamlineLinearRegistration(metric=metric,
                                               x0=init_transfo_dof,
                                               bounds=bounds_dof[:9],
                                               num_threads=1)
            slm = slr.optimize(static, moving)

        # The SLR moves the neighborhood onto the model: invert it to move
        # the model onto the neighborhood.
        return np.linalg.inv(slm.matrix)

    def _prune_far_from_model(self, model_streamlines, neighb_indices,
                              pruning_thr=10):
        """
        Keep the candidate streamlines that are close to the model.

        Parameters
        ----------
        model_streamlines : ArraySequence
            Model streamlines (registered).
        neighb_indices : numpy.ndarray
            Indices (in the tractogram) of the candidate streamlines.
        pruning_thr : float
            Distance in mm above which a candidate streamline is discarded.

        Returns
        -------
        indices : numpy.ndarray
            Indices (in the tractogram) of the recognized streamlines.
            Empty list if nothing was recognized.
        scores : numpy.ndarray
            Distance of each recognized streamline to the model.
            Empty list if nothing was recognized.
        """
        # Neighbors can be refined since the search space is smaller
        t0 = time()
        neighb_streamlines = reconstruct_streamlines_from_memmap(
            self.memmap_filenames, neighb_indices, strs_dtype=np.float16)

        # Typically the neighbors is bigger than the model, so we flip the
        # FSS to be more memory efficient
        with warnings.catch_warnings(record=True) as _:
            fss = _FastStreamlineSearch(model_streamlines,
                                        pruning_thr, resampling=12)

            CHUNK_SIZE = 10000
            dist_mat_list = []
            for chuck_id in range(0, len(neighb_streamlines), CHUNK_SIZE):
                tmp_dist_mat = fss.radius_search(
                    neighb_streamlines[chuck_id:chuck_id+CHUNK_SIZE],
                    pruning_thr)
                tmp_dist_mat.data = tmp_dist_mat.data.astype(
                    np.float32, copy=False)
                dist_mat_list.append(tmp_dist_mat)

            dist_mat = vstack(dist_mat_list)
            del dist_mat_list
            dist_mat.data = dist_mat.data.astype(np.float32, copy=False)
            dist_mat = dist_mat.T

        logger.debug(f'Fast search took of dimensions {dist_mat.shape}: '
                     f'{get_duration(t0)} sec.')
        if dist_mat.size == 0 or dist_mat.shape[1] <= 1:
            return [], []

        # Identify the closest neighbors (remove the zeros, not matched)
        np.absolute(dist_mat.data, out=dist_mat.data)
        non_zero_ids, _, scores = nearest_from_matrix_col(dist_mat)

        del dist_mat, neighb_streamlines
        del fss.ref_slines, fss.bin_dict, fss

        # If no streamlines were recognized, return an empty array
        if len(non_zero_ids) != 0:
            # Since the neighbors were clustered, a mapping of indices is
            # necessary
            final_pruned_indices = neighb_indices[non_zero_ids].astype(
                np.uint32)
            final_pruned_scores = scores.astype(np.float16)
            return final_pruned_indices, final_pruned_scores
        else:
            return [], []
