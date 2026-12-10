# -*- coding: utf-8 -*-
import numpy as np
import pytest
from dipy.tracking.streamlinespeed import set_number_of_points
from nibabel.streamlines.array_sequence import ArraySequence

from scilpy.segment.voting_scheme import (_fast_qbx_and_merge,
                                          _resample_streamlines_numba)


from dipy.segment.clustering import qbx_and_merge
from nibabel.streamlines.array_sequence import ArraySequence
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from scilpy.io.streamlines import streamlines_to_memmap
from scilpy.segment.bundleseg import BundleSeg


NB_STREAMLINES = 50


def _make_arc_bundle(rng, center, radius=40., nb_points=40):
    """Half-circle bundle in the xy plane, with small random variations."""
    t = np.linspace(0, np.pi, nb_points)
    arc = np.stack([radius * np.cos(t), radius * np.sin(t),
                    np.zeros(nb_points)], axis=1)

    streamlines = []
    for _ in range(NB_STREAMLINES):
        offset = rng.normal(0, 0.5, 3)
        noise = rng.normal(0, 0.3, (nb_points, 3))
        streamlines.append((arc + center + offset + noise).astype(np.float32))
    return streamlines


def _init_shifted_target(shift):
    """
    Tractogram: a target bundle and a distractor bundle 40 mm below it.
    Model: the target bundle, translated by `shift` mm in x.
    BundleSeg is initialized the same way as in VotingScheme.

    Returns the BundleSeg object, the model, and the temporary directory
    holding the memmaps (to clean up at the end of the test).
    """
    rng = np.random.RandomState(0)
    target = _make_arc_bundle(rng, np.array([0., 0., 0.]))
    distractor = _make_arc_bundle(rng, np.array([0., 0., -40.]))
    tractogram = ArraySequence(target + distractor)
    model = ArraySequence([s + np.array([shift, 0., 0.], dtype=np.float32)
                           for s in target])

    cluster_map = qbx_and_merge(tractogram, [45, 35, 25, 12], nb_pts=12,
                                rng=rng, verbose=False)
    centroids = ArraySequence(cluster_map.centroids)
    clusters_indices = ArraySequence([c.indices
                                      for c in cluster_map.clusters])
    clusters_indices._data = clusters_indices._data.astype(np.uint32)
    tmp_dir, memmap_filenames = streamlines_to_memmap(tractogram, 'float16')

    bsg = BundleSeg(memmap_filenames, clusters_indices, centroids,
                    rng=rng)
    return bsg, model, tmp_dir


def _recognize_shifted_target(shift):
    bsg, model, tmp_dir = _init_shifted_target(shift)
    indices, _ = bsg.recognize(model, model_clust_thr=4, pruning_thr=8)
    tmp_dir.cleanup()
    return np.sort(indices)


def test_recognize():
    # Small shift: the local SLR barely matters, the target (indices 0 to
    # 49) must be recognized and the distractor (50 to 99) must not.
    indices = _recognize_shifted_target(shift=5)
    assert_array_equal(indices, np.arange(NB_STREAMLINES))


def test_recognize_after_local_slr():
    # Regression test for #1371.
    # The first search space reduction (16 mm) finds the target, 15 mm away,
    # and the local SLR moves the model back onto it. The second reduction
    # (14 mm) must use the registered model: around the model's original
    # position, the target is still 15 mm away and would be missed.
    indices = _recognize_shifted_target(shift=15)
    assert_array_equal(indices, np.arange(NB_STREAMLINES))


def test_reduce_search_space():
    # The model is 15 mm from the target: kept at 16 mm, discarded at 14 mm.
    # The distractor (more than 40 mm away) is never kept.
    bsg, model, tmp_dir = _init_shifted_target(shift=15)
    model_centroids = bsg._cluster_model_bundle(model, 4)

    indices_16, centroids_16 = bsg._reduce_search_space(
        model_centroids, neighbors_reduction_thr=16)
    indices_14, centroids_14 = bsg._reduce_search_space(
        model_centroids, neighbors_reduction_thr=14)
    tmp_dir.cleanup()

    assert_array_equal(np.sort(indices_16), np.arange(NB_STREAMLINES))
    assert len(centroids_16) > 0
    assert indices_14.size == 0
    assert len(centroids_14) == 0


@pytest.mark.parametrize('slr_transform_type',
                         ['translation', 'rigid', 'similarity', 'scaling'])
def test_register_model_to_neighb(slr_transform_type):
    # The model is the target shifted by 15 mm in x: the local SLR must move
    # it back by about -15 mm in x, with almost no rotation or scaling.
    bsg, model, tmp_dir = _init_shifted_target(shift=15)
    model_centroids = bsg._cluster_model_bundle(model, 4)
    _, neighb_centroids = bsg._reduce_search_space(
        model_centroids, neighbors_reduction_thr=16)
    matrix = bsg._register_model_to_neighb(
        model_centroids, neighb_centroids,
        slr_transform_type=slr_transform_type)
    tmp_dir.cleanup()

    assert matrix.shape == (4, 4)
    assert_allclose(matrix[:3, 3], [-15, 0, 0], atol=1)
    assert_allclose(matrix[:3, :3], np.eye(3), atol=0.05)


def test_resample_streamlines_numba_matches_dipy():
    rng = np.random.default_rng(0)
    sls = [
        np.cumsum(rng.normal(size=(n, 3)), axis=0).astype(np.float32)
        for n in (2, 5, 12, 37, 80)
    ]
    # Include a single-point streamline and a zero-length streamline.
    sls.append(np.array([[1.0, 2.0, 3.0]], dtype=np.float32))
    sls.append(np.repeat([[4.0, 5.0, 6.0]], 4, axis=0).astype(np.float32))
    arr_seq = ArraySequence(sls)

    res = _resample_streamlines_numba(
        arr_seq._data, arr_seq._offsets, arr_seq._lengths, 12)
    assert res.shape == (len(sls), 12, 3)
    assert res.dtype == np.float32

    # Compare non-degenerate streamlines against dipy's set_number_of_points.
    ref = np.asarray(list(set_number_of_points(arr_seq[:5], 12)))
    np.testing.assert_allclose(res[:5], ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(res[5], np.repeat([[1.0, 2.0, 3.0]], 12,
                                                    axis=0))
    np.testing.assert_array_equal(res[6], np.repeat([[4.0, 5.0, 6.0]], 12,
                                                    axis=0))


def test_fast_qbx_and_merge_partition():
    rng = np.random.default_rng(1)
    base = np.linspace(0, 20, 12)[:, None] * np.array([[1.0, 0.0, 0.0]])
    resampled = np.stack([
        (base + rng.normal(scale=0.5, size=(12, 3))
         + np.array([0.0, 30.0 * (i % 3), 0.0])).astype(np.float32)
        for i in range(60)
    ])
    centroids, clusters_indices = _fast_qbx_and_merge(
        resampled, [45, 35, 25, 12], np.random.RandomState(0))
    assert len(centroids) == len(clusters_indices)
    assert len(centroids) >= 3
    all_idx = np.sort(np.concatenate(list(clusters_indices)))
    np.testing.assert_array_equal(all_idx, np.arange(60, dtype=np.uint32))


def test_resample_streamlines_numba_empty_streamline():
    # Second streamline has 0 points (and is the last one).
    data = np.ones((3, 3), dtype=np.float32)
    offsets = np.array([0, 3], dtype=np.int64)
    lengths = np.array([3, 0], dtype=np.int64)
    with pytest.raises(ValueError):
        _resample_streamlines_numba(data, offsets, lengths, 12)


def test_fast_qbx_and_merge_matches_dipy():
    # Same seed: same clusters as dipy's qbx_and_merge (used by master).
    from dipy.segment.clustering import qbx_and_merge
    rng = np.random.default_rng(2)
    base = np.linspace(0, 20, 12)[:, None] * np.array([[1.0, 0.0, 0.0]])
    sls = ArraySequence([
        (base + rng.normal(scale=0.5, size=(12, 3))
         + np.array([0.0, 30.0 * (i % 4), 15.0 * (i % 3)])).astype(
            np.float32) for i in range(600)])
    thresholds = [45, 35, 25, 12]
    ref = qbx_and_merge(sls, thresholds, nb_pts=12,
                        rng=np.random.RandomState(0), verbose=False)
    resampled = _resample_streamlines_numba(sls._data, sls._offsets,
                                            sls._lengths, 12)
    centroids, clusters_indices = _fast_qbx_and_merge(
        resampled, thresholds, np.random.RandomState(0))
    assert len(centroids) == len(ref.centroids)
    for cluster, indices in zip(ref.clusters, clusters_indices):
        np.testing.assert_array_equal(np.sort(cluster.indices),
                                      np.sort(indices))


def test_fast_streamline_search_matches_dipy():
    import warnings
    from dipy.segment.fss import FastStreamlineSearch
    from scilpy.segment.bundleseg import _FastStreamlineSearch

    rng = np.random.default_rng(3)
    base = np.linspace(0, 40, 30)[:, None] * np.array([[1.0, 0.2, 0.0]])

    def make(n):
        sls = [(base[:rng.integers(2, 30)] + rng.normal(scale=2, size=(1, 3))
                + rng.normal(scale=0.3, size=(1, 1))).astype(np.float16)
               for _ in range(n)]
        # Some reversed streamlines and a single-point one
        sls[::7] = [s[::-1].copy() for s in sls[::7]]
        sls[1] = sls[1][:1]
        return ArraySequence(sls)

    model, query = make(300), make(2000)

    def key(c):
        c = c.tocoo()
        o = np.lexsort((c.data, c.col, c.row))
        return c.row[o], c.col[o], c.data[o]

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ref = FastStreamlineSearch(model, 5, resampling=12).radius_search(
            query, 4)
        assert ref.nnz > 0
        # KD-tree candidates (default at 4mm) and brute force in each bin
        for brute_force_radius in (_FastStreamlineSearch.BRUTE_FORCE_RADIUS,
                                   0.0):
            fss = _FastStreamlineSearch(model, 5, resampling=12)
            fss.BRUTE_FORCE_RADIUS = brute_force_radius
            new = fss.radius_search(query, 4)
            for a, b in zip(key(ref), key(new)):
                np.testing.assert_array_equal(a, b)


def test_reconstruct_streamlines_from_memmap_matches_loop():
    from nibabel.streamlines import ArraySequence
    from scilpy.io.streamlines import (reconstruct_streamlines_from_memmap,
                                       streamlines_to_memmap)
    rng = np.random.default_rng(0)
    sls = ArraySequence([rng.normal(size=(rng.integers(1, 50), 3)).astype(
        np.float32) for _ in range(300)])
    tmp_dir, filenames = streamlines_to_memmap(sls, 'float16')
    indices = rng.choice(300, 70, replace=False).astype(np.uint32)
    new = reconstruct_streamlines_from_memmap(filenames, indices,
                                              strs_dtype=np.float16)
    assert len(new) == 70
    for i, s in zip(indices, new):
        np.testing.assert_array_equal(s, sls[i].astype(np.float16))
    assert len(reconstruct_streamlines_from_memmap(
        filenames, np.array([], dtype=np.uint32), strs_dtype=np.float16)) == 0
    tmp_dir.cleanup()
