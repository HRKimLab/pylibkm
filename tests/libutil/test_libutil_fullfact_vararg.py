"""Tests for libutil/fullfact_vararg.py (fullfact_vararg.m).

The first real caller in this port, surfaced by
protocol_specific/DARamping/pop_DA_GCaMP_ramping.py's VS_FILT/etc.
construction -- see CLAUDE.md's libutil scope note. Checked against real
MATLAB output via the MATLAB MCP tool: the ordering (first argument
varies fastest, the opposite of itertools.product's default) is the
whole point of this port, so both the 1-multi-element-arg and
2-multi-element-arg cases are checked precisely, not just set-equality.
"""
import numpy as np

from libutil.fullfact_vararg import fullfact_vararg


def test_fullfact_vararg_matches_matlab_single_multi_arg():
    """fullfact_vararg([108], 1:3, NaN, 0, 1) -- real MATLAB output:
    [108 1 NaN 0 1; 108 2 NaN 0 1; 108 3 NaN 0 1]."""
    y = fullfact_vararg([108], list(range(1, 4)), [np.nan], [0], [1])
    expected = np.array(
        [
            [108, 1, np.nan, 0, 1],
            [108, 2, np.nan, 0, 1],
            [108, 3, np.nan, 0, 1],
        ]
    )
    np.testing.assert_allclose(y, expected)


def test_fullfact_vararg_matches_matlab_two_multi_args_first_varies_fastest():
    """fullfact_vararg([10 20], [1 2 3]) -- real MATLAB output:
    [10 1;20 1;10 2;20 2;10 3;20 3] -- the first arg cycles fastest."""
    y = fullfact_vararg([10, 20], [1, 2, 3])
    expected = np.array([[10, 1], [20, 1], [10, 2], [20, 2], [10, 3], [20, 3]])
    np.testing.assert_allclose(y, expected)


def test_fullfact_vararg_vs_filt_style_call():
    """Matches the exact call shape VS_FILT/etc. use in
    pop_DA_GCaMP_ramping.py."""
    y = fullfact_vararg([81, 110, 123], [np.nan], [np.nan], [0], [1])
    assert y.shape == (3, 5)
    np.testing.assert_allclose(y[:, 0], [81, 110, 123])
    assert np.all(np.isnan(y[:, 1]))
    assert np.all(np.isnan(y[:, 2]))
    np.testing.assert_allclose(y[:, 3], [0, 0, 0])
    np.testing.assert_allclose(y[:, 4], [1, 1, 1])
