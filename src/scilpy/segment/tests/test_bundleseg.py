# -*- coding: utf-8 -*-
import numpy as np
from dipy.tracking.streamlinespeed import set_number_of_points
from nibabel.streamlines.array_sequence import ArraySequence

from scilpy.segment.voting_scheme import (_fast_qbx_and_merge,
                                          _resample_streamlines_numba)


def test_recognize():
    # todo:
    # bundleseg = BundleSeg(...)
    # bundleseg.recognize.
    pass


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
        resampled, [45, 35, 25, 12], np.random.RandomState(0), nbr_processes=1)
    assert len(centroids) == len(clusters_indices)
    assert len(centroids) >= 3
    all_idx = np.sort(np.concatenate(list(clusters_indices)))
    np.testing.assert_array_equal(all_idx, np.arange(60, dtype=np.uint32))
