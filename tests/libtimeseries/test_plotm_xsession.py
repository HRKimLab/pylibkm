"""plotm_xsession vs MATLAB (ref_plotm_xsession.mat, made by
validation/demo/matlab_scripts/make_ref_plotm_xsession.m)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io

from libtimeseries.plotm_xsession import plotm_xsession

REF = scipy.io.loadmat(Path(__file__).parents[1] / "fixtures" / "ref_plotm_xsession.mat", squeeze_me=True)


def nanmedian(a):
    return np.nanmedian(a, axis=0)


def _run(**kw):
    _, ax = plt.subplots()
    out = plotm_xsession(REF["mX"], ax=ax, **kw)
    plt.close("all")
    return out


def test_mean_estimator_matches_matlab():
    _, n_vs, p_diff, p_ref, r, p_r = _run()
    np.testing.assert_array_equal(n_vs, REF["nVS"])
    np.testing.assert_allclose(p_diff, REF["pDiff"], rtol=1e-10)
    np.testing.assert_allclose(p_ref, REF["pDiffRef"], rtol=1e-10, equal_nan=True)
    np.testing.assert_allclose(r, REF["R"], rtol=1e-10)
    np.testing.assert_allclose(p_r, REF["pR"], rtol=1e-8)


def test_median_estimator_uses_signrank_p():
    _, n_vs, p_diff, p_ref, r, p_r = _run(estimator=nanmedian)
    np.testing.assert_allclose(p_diff, REF["med_pDiff"], rtol=1e-10)
    np.testing.assert_allclose(r, REF["med_R"], rtol=1e-10)
    # MATLAB itself stores signrank's h (0/1) here -- see plotm_xsession's docstring
    np.testing.assert_array_equal(REF["med_pDiffRef"][~np.isnan(REF["med_pDiffRef"])] % 1, 0)
    np.testing.assert_allclose(p_ref, REF["med_pDiffRef_p"], rtol=1e-10, equal_nan=True)


def test_other_estimator_leaves_pdiffref_nan():
    def nanmax(a):
        return np.nanmax(a, axis=0)

    _, _, _, p_ref, _, _ = _run(estimator=nanmax)
    assert np.all(np.isnan(p_ref))
