"""Round 10: write_data, generate_header, tc2array, pd2tb, add_pcd_col, save_table.

Fixtures (MATLAB, Z:\\km_lab\\libkm read-only):
- ref_round10_writedata.txt: WriteData(f, {'A','B','C'}, [1 2.5 -3; 123456.789 1e-5 NaN]);
  WriteData(f, {'A','B','C'}, [7 8 9], true)
- ref_round10.mat: tb = pd2tb(keys, [10;20;30], tD) with keys m3s2r1, m3s4r1, m5s1r1
  and the cell grid below.
- TC2array({struct('v',[1 2;3 4]), [], struct('v',[5 6])}, 'v', [], [7 8 9]) gave
  v = [1 2;3 4;5 6], mids = [7 7 9], num = [2 0 1].
"""
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from libbigtable.population_data import PopulationData, read_cell_data_key
from libbigtable.table_utils import add_pcd_col, generate_header, pd2tb, save_table, tc2array, write_data

FIX = Path(__file__).parent.parent / "fixtures"


def test_write_data_matches_matlab_bytes(tmp_path):
    f = tmp_path / "sub" / "d.txt"
    write_data(f, ["A", "B", "C"], [[1, 2.5, -3], [123456.789, 1e-5, np.nan]])
    write_data(f, ["A", "B", "C"], [[7, 8, 9]], append=True)
    assert f.read_bytes() == (FIX / "ref_round10_writedata.txt").read_bytes()


def test_generate_header():
    assert generate_header(3) == ["CELL", "H1", "H2", "H3"]
    assert generate_header(np.zeros((2, 4)), "X") == ["CELL", "H1", "H2", "H3", "H4"]


def test_tc2array_matches_matlab():
    v, mids, num = tc2array([{"v": np.array([[1, 2], [3, 4]])}, None, {"v": np.array([5, 6])}], "v", mid_list=[7, 8, 9])
    np.testing.assert_array_equal(v, [[1, 2], [3, 4], [5, 6]])
    np.testing.assert_array_equal(mids, [7, 7, 9])
    np.testing.assert_array_equal(num, [2, 0, 1])


def test_pd2tb_matches_matlab():
    keys = [[3, 2, 1, -1, -1], [3, 4, 1, -1, -1], [5, 1, 1, -1, -1]]
    grid = [["tag", "m3", "m5"], ["A", "m3s2r1", "m5s1r1 % note"], ["B", "%m3s4r1", "m3s4r1-x"], ["C", "", "m9s9r1"]]
    with pytest.warns(UserWarning):
        tb = pd2tb(keys, [10, 20, 30], grid)
    np.testing.assert_array_equal(tb, loadmat(FIX / "ref_round10.mat")["tb"])


def test_add_pcd_col():
    pop = PopulationData(apd=np.zeros((2, 5)), colname=["MonkID", "CellID", "ElectID", "UnitID", "rid"])
    pop.col = {n: i for i, n in enumerate(pop.colname)}
    p2 = add_pcd_col(pop, ["x", "y"], [[1, 2], [3, 4]])
    assert p2.col["y"] == 6 and p2.apd.shape == (2, 7)
    with pytest.raises(ValueError):
        add_pcd_col(p2, ["x"], [5, 6])


def test_save_table_roundtrip(tmp_path):
    save_table("res", ["a", "b"], [1.5, 2], "m3s2r1", analysis_dir=tmp_path)
    out = read_cell_data_key(tmp_path / "res.dat", None)
    assert out is not None


@pytest.mark.parametrize("name", ["load_population_data_key", "load_tuning_curves", "load_tuning_curves_key",
                                  "match_neuron_key", "read_cell_data", "read_cell_data_by_headers",
                                  "read_data_file_header"])
def test_legacy_4key_stubs_raise(name):
    import libbigtable.legacy_4key as L

    with pytest.raises(NotImplementedError, match="4-part-key"):
        getattr(L, name)("anything")


def test_append_psth_save_key_stubs_raise():
    from libbigtable.table_utils import save_key
    from libtimeseries.psth_io import append_psth

    for f in (append_psth, save_key):
        with pytest.raises(NotImplementedError, match="not to port"):
            f("anything")
