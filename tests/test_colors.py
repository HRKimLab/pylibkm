import numpy as np

from libtimeseries.colors import get_cmap, resolve_cmap


def test_resolve_cmap_none_falls_back_to_get_cmap():
    np.testing.assert_allclose(resolve_cmap(3, None), get_cmap(3))


def test_resolve_cmap_dict_normalizes_0_255_and_matches_key():
    override = {2: [[255, 0, 0], [255, 100, 0]]}
    out = resolve_cmap(2, override)
    np.testing.assert_allclose(out, [[1.0, 0, 0], [1.0, 100 / 255, 0]])


def test_resolve_cmap_dict_missing_key_falls_back_to_jet():
    out = resolve_cmap(7, {2: [[255, 0, 0], [255, 100, 0]]})
    assert out.shape == (7, 3)
    assert np.all((out >= 0) & (out <= 1))


def test_resolve_cmap_dict_empty_entry_falls_back_to_jet():
    out = resolve_cmap(3, {3: []})
    assert out.shape == (3, 3)


def test_resolve_cmap_array_matching_rows_used_directly():
    override = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]])
    out = resolve_cmap(3, override)
    np.testing.assert_allclose(out, override / 255.0)


def test_resolve_cmap_array_mismatched_rows_falls_back_to_get_cmap():
    override = np.array([[255, 0, 0], [0, 255, 0]])
    out = resolve_cmap(4, override)
    np.testing.assert_allclose(out, get_cmap(4))


def test_resolve_cmap_callable_single_group_is_black():
    out = resolve_cmap(1, lambda n: np.tile([0.2, 0.4, 0.6], (n, 1)))
    np.testing.assert_allclose(out, [[0.0, 0.0, 0.0]])


def test_resolve_cmap_callable_multi_group_calls_function():
    calls = []

    def fake_hsv(n):
        calls.append(n)
        return np.tile([100.0, 50.0, 25.0], (n, 1))

    out = resolve_cmap(4, fake_hsv)
    assert calls == [4]
    np.testing.assert_allclose(out, np.tile([100 / 255, 50 / 255, 25 / 255], (4, 1)))
