# Tests for libutil/split_axes.py -- geometry checked against real
# MATLAB's own split_axes.m formula (hand-derived, not fixture-based:
# the function is pure position arithmetic with no data dependency).
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from libutil.split_axes import split_axes


@pytest.fixture(autouse=True)
def _close_figs():
    yield
    plt.close("all")


def test_split_axes_vertical_stack_matches_matlab_formula():
    fig, ax = plt.subplots()
    ax.set_position([0.1, 0.1, 0.3, 0.3])
    grid = split_axes(ax, h=1, v=2, p_gap=0.1)

    assert grid.shape == (2, 1)
    bottom = grid[0, 0].get_position().bounds
    top = grid[1, 0].get_position().bounds

    np.testing.assert_allclose(bottom, (0.1, 0.1, 0.27, 0.135), atol=1e-9)
    np.testing.assert_allclose(top, (0.1, 0.25, 0.27, 0.135), atol=1e-9)


def test_split_axes_side_by_side_matches_matlab_formula():
    fig, ax = plt.subplots()
    ax.set_position([0.0, 0.0, 0.4, 0.2])
    grid = split_axes(ax, h=2, v=1, p_gap=0.0)

    assert grid.shape == (1, 2)
    left = grid[0, 0].get_position().bounds
    right = grid[0, 1].get_position().bounds

    np.testing.assert_allclose(left, (0.0, 0.0, 0.2, 0.2), atol=1e-9)
    np.testing.assert_allclose(right, (0.2, 0.0, 0.2, 0.2), atol=1e-9)


def test_split_axes_reuses_original_axes_for_first_cell():
    fig, ax = plt.subplots()
    grid = split_axes(ax, h=1, v=2)
    assert grid[0, 0] is ax
    assert grid[1, 0] is not ax


def test_split_axes_default_single_cell_is_shrunk_copy():
    fig, ax = plt.subplots()
    ax.set_position([0.2, 0.2, 0.5, 0.5])
    grid = split_axes(ax)
    assert grid.shape == (1, 1)
    np.testing.assert_allclose(grid[0, 0].get_position().bounds, (0.2, 0.2, 0.45, 0.45), atol=1e-9)
