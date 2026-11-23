# -*- coding: utf-8 -*-
import dipy.reconst.shm as shm

from scilpy.utils.dipy_hotpath import (DIPY_SH_MODEL_FIT,
                                       is_keyword_warning_wrapper,
                                       undecorated_dipy)


def test_unwraps_and_restores():
    before = shm.normalize_data
    fit_before = vars(shm.QballBaseModel)['fit']
    with undecorated_dipy(DIPY_SH_MODEL_FIT):
        if is_keyword_warning_wrapper(before):
            assert shm.normalize_data is before.__wrapped__
            assert not is_keyword_warning_wrapper(shm.normalize_data)
    assert shm.normalize_data is before
    assert vars(shm.QballBaseModel)['fit'] is fit_before


def test_missing_targets_are_ignored():
    with undecorated_dipy(['dipy.no_such_module:f',
                           'dipy.reconst.shm:NoSuchClass.fit',
                           'dipy.reconst.shm:no_such_function']):
        pass


def test_restored_on_error():
    before = shm.normalize_data
    try:
        with undecorated_dipy(DIPY_SH_MODEL_FIT):
            raise RuntimeError
    except RuntimeError:
        pass
    assert shm.normalize_data is before


def test_names_bound_by_from_import_are_unwrapped():
    import dipy.align.streamlinear as streamlinear
    import scilpy.segment.bundleseg as bundleseg
    from scilpy.utils.dipy_hotpath import DIPY_BUNDLESEG
    before = bundleseg.transform_streamlines
    with undecorated_dipy(DIPY_BUNDLESEG):
        for module in (bundleseg, streamlinear):
            assert not is_keyword_warning_wrapper(
                module.transform_streamlines)
            assert not is_keyword_warning_wrapper(module.qbx_and_merge)
    assert bundleseg.transform_streamlines is before
