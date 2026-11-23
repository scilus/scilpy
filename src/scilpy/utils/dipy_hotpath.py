# -*- coding: utf-8 -*-
"""
Bypass dipy's ``@warning_for_keywords`` decorator in per-voxel hot loops.

In dipy <= 1.12, ``dipy.testing.decorators.warning_for_keywords`` wraps many
public functions and methods. On *every* call, its wrapper parses version
strings (``packaging.version.parse``, 4 times) and calls
``inspect.signature``. This costs ~10-20 us per call: nothing for a call on a
whole volume, but a lot when dipy loops over voxels and calls decorated
functions for each one (e.g. ``peaks_from_model``, which calls ``model.fit``
on every voxel). The wrapper only converts keyword-only arguments that were
given positionally (with a deprecation warning); it does not change results.

``undecorated_dipy`` temporarily replaces such decorated callables by the
original function (the wrapper's ``__wrapped__``). It is safe to use with any
dipy version:

- a target that is not wrapped by ``warning_for_keywords`` (e.g. when dipy
  fixes the overhead) is left untouched, and a missing target is ignored;
- everything is restored when leaving the context, even on errors;
- dipy's multiprocessing code uses the ``spawn`` start method (workers import
  dipy again, so they do not inherit the patch). Objects given as
  ``carriers`` (typically the model, which dipy sends to its workers) carry a
  small token that applies the same unwrapping in the worker process when it
  is unpickled there. Workers created with ``fork`` simply inherit the patch.

Example::

    with undecorated_dipy(DIPY_SH_MODEL_FIT, carriers=[model]):
        pam = peaks_from_model(model, data, ...)
"""

from contextlib import contextmanager
import importlib
import logging
import os

# Callables called once per voxel by dipy.direction.peaks.peaks_from_model
# with the spherical harmonics ODF models of dipy.reconst.shm (CSA, Q-ball,
# OPDT).
DIPY_SH_MODEL_FIT = (
    'dipy.reconst.shm:QballBaseModel.fit',
    'dipy.reconst.shm:normalize_data',
    'dipy.reconst.shm:CsaOdfModel._get_shm_coef',
    'dipy.reconst.shm:QballModel._get_shm_coef',
    'dipy.reconst.shm:OpdtModel._get_shm_coef',
    'dipy.reconst.cache:Cache.cache_get',
)

# Called once per voxel by ConstrainedSphericalDeconvModel.fit (single-shell
# CSD), e.g. through scilpy.reconst.fodf.fit_from_model.
DIPY_CSD_FIT = (
    'dipy.reconst.csdeconv:csdeconv',
)

# Created / called many times by repeated QuickBundles clusterings (e.g.
# scilpy.tractanalysis.bundle_operations.outliers_removal_using_hierarchical_quickbundles).
DIPY_CLUSTERING = tuple('dipy.segment.clustering:' + name for name in (
    'Cluster.__init__', 'ClusterCentroid.__init__', 'ClusterMap.__init__',
    'Clustering.cluster', 'QuickBundles.__init__', 'QuickBundles.cluster',
    'QuickBundlesX.__init__', 'QuickBundlesX.cluster',
    'TreeCluster.__init__'))

# Hot-loop callables in BundleSeg / RecoBundles (10k+ SLR cost evaluations,
# QBx clustering, MDF distance, and FastStreamlineSearch).
DIPY_BUNDLESEG = DIPY_CLUSTERING + (
    'dipy.align.streamlinear:bundle_min_distance_fast',
    'dipy.align.streamlinear:compose_matrix44',
    'dipy.align.streamlinear:StreamlineLinearRegistration.__init__',
    'dipy.align.streamlinear:StreamlineLinearRegistration.optimize',
    'dipy.align.streamlinear:BundleMinDistanceMetric.__init__',
    'dipy.tracking.distances:bundles_distances_mdf',
    'dipy.tracking.streamline:transform_streamlines',
    'dipy.tracking.streamline:select_random_set_of_streamlines',
    'dipy.segment.clustering:qbx_and_merge',
    'dipy.segment.fss:FastStreamlineSearch.__init__',
    'dipy.segment.fss:FastStreamlineSearch.radius_search',
    'dipy.segment.fss:nearest_from_matrix_col',
    # Same functions, as bound by 'from ... import' in the calling modules
    # (patching the defining module does not change these names).
    'dipy.align.streamlinear:transform_streamlines',
    'dipy.align.streamlinear:select_random_set_of_streamlines',
    'dipy.align.streamlinear:qbx_and_merge',
    'dipy.align.streamlinear:compose_matrix',
    'dipy.align.streamlinear:decompose_matrix44',
    'scilpy.segment.bundleseg:transform_streamlines',
    'scilpy.segment.bundleseg:select_random_set_of_streamlines',
    'scilpy.segment.bundleseg:qbx_and_merge',
    'scilpy.segment.bundleseg:bundles_distances_mdf',
    'scilpy.segment.bundleseg:nearest_from_matrix_col',
    'scilpy.segment.voting_scheme:transform_streamlines',
)

_TOKEN_ATTR = '_scilpy_undecorated_dipy'


def is_keyword_warning_wrapper(func):
    """
    True if ``func`` is the wrapper created by dipy's
    ``warning_for_keywords`` decorator.

    ``functools.wraps`` copies the name of the decorated function onto the
    wrapper, so the wrapper is recognised by its code object instead.
    """
    code = getattr(func, '__code__', None)
    if code is None or not hasattr(func, '__wrapped__'):
        return False
    filename = code.co_filename.replace(os.sep, '/')
    return (code.co_name == 'wrapper' and
            filename.endswith('dipy/testing/decorators.py'))


def _resolve(target):
    """
    Return (owner, name) for a 'module:Owner.attribute' string, or None if
    the module or the owner cannot be found.
    """
    module_name, _, path = target.partition(':')
    *owner_path, name = path.split('.')
    try:
        owner = importlib.import_module(module_name)
    except ImportError:
        return None
    for part in owner_path:
        owner = getattr(owner, part, None)
        if owner is None:
            return None
    return owner, name


def _raw_attribute(owner, name):
    """The attribute as stored in the namespace (no descriptor binding),
    looked up along the MRO for classes. None if absent."""
    for klass in getattr(owner, '__mro__', (owner,)):
        namespace = vars(klass)
        if name in namespace:
            return namespace[name]
    return None


def _unwrapped(raw):
    """The undecorated version of ``raw``, or None if it is not a
    ``warning_for_keywords`` wrapper (static/class methods supported)."""
    if isinstance(raw, (staticmethod, classmethod)):
        inner = _unwrapped(raw.__func__)
        return None if inner is None else type(raw)(inner)
    if is_keyword_warning_wrapper(raw):
        return raw.__wrapped__
    return None


def _patch(targets):
    """Replace the decorated targets by their undecorated version. Returns
    the list of (owner, name, had_own_attribute, raw) needed to restore."""
    saved = []
    for target in targets:
        resolved = _resolve(target)
        if resolved is None:
            logging.debug('undecorated_dipy: %s not found, skipped.', target)
            continue
        owner, name = resolved
        raw = _raw_attribute(owner, name)
        new = _unwrapped(raw)
        if new is None:
            continue
        saved.append((owner, name, name in vars(owner), raw))
        setattr(owner, name, new)
    return saved


def _restore(saved):
    for owner, name, had_own, raw in reversed(saved):
        if had_own:
            setattr(owner, name, raw)
        else:
            delattr(owner, name)


def _patch_in_subprocess(targets, parent_pid):
    """Called when a carrier is unpickled. Patches for good, but only in
    another process (a worker): unpickling a copy in the parent process
    (e.g. ``copy.deepcopy``) must not leave dipy patched."""
    if os.getpid() != parent_pid:
        _patch(targets)
    return _SubprocessToken(targets, parent_pid)


class _SubprocessToken:
    """Attached to carrier objects. Pickling it records the targets; its
    unpickling applies them (see _patch_in_subprocess)."""

    def __init__(self, targets, parent_pid):
        self.targets = tuple(targets)
        self.parent_pid = parent_pid

    def __reduce__(self):
        return _patch_in_subprocess, (self.targets, self.parent_pid)


@contextmanager
def undecorated_dipy(targets=DIPY_SH_MODEL_FIT, carriers=()):
    """
    Context manager that temporarily replaces dipy callables decorated with
    ``warning_for_keywords`` by their undecorated version.

    Parameters
    ----------
    targets : iterable of str
        Callables to unwrap, as 'module:attribute' or 'module:Class.method'
        (e.g. 'dipy.reconst.shm:normalize_data'). Missing or undecorated
        targets are ignored.
    carriers : iterable of objects, optional
        Objects that dipy will pickle and send to worker processes (e.g. the
        model given to ``peaks_from_model(parallel=True)``). They temporarily
        get an attribute that applies the same unwrapping in the worker
        process that unpickles them. Objects without a ``__dict__`` are
        ignored.

    Notes
    -----
    Calling an undecorated function with keyword-only arguments given
    positionally raises a TypeError instead of a deprecation warning; dipy's
    own internal calls in the hot loops listed here use keywords.
    """
    targets = tuple(targets)
    saved = _patch(targets)
    tagged = []
    if saved:
        token = _SubprocessToken(targets, os.getpid())
        for obj in carriers:
            namespace = getattr(obj, '__dict__', None)
            if namespace is not None and _TOKEN_ATTR not in namespace:
                namespace[_TOKEN_ATTR] = token
                tagged.append(namespace)
    try:
        yield
    finally:
        for namespace in tagged:
            namespace.pop(_TOKEN_ATTR, None)
        _restore(saved)
