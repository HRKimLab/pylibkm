"""Ports of small libbigtable helpers: WriteData.m, generate_header.m,
TC2array.m, pd2tb.m, add_pcd_col.m, save_table.m."""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np

from .population_data import PopulationData, store_results


def _fmt_g5(v: float) -> str:
    """MATLAB dlmwrite's default number format (%.5g, 'NaN'/'Inf')."""
    if np.isnan(v):
        return "NaN"
    if np.isinf(v):
        return "Inf" if v > 0 else "-Inf"
    return f"{v:.5g}"


def write_data(fpath, header, data, append: bool = False) -> None:
    """Port of WriteData.m: write a tab-delimited table. The header line (if
    given, and only when the file is new or not appending) ends with \\r\\n;
    data rows are written like dlmwrite (5 significant digits, \\n endings).
    Without append, an existing file is replaced."""
    fpath = Path(fpath)
    data = np.atleast_2d(np.asarray(data, dtype=float))
    if header:
        if data.shape[1] != len(header):
            raise ValueError("data size does not match to header")
    print_header = not (append and fpath.exists())
    if not append and fpath.exists():
        fpath.unlink()
    fpath.parent.mkdir(parents=True, exist_ok=True)
    with open(fpath, "ab") as f:
        if print_header and header:
            f.write(("\t".join(header) + "\r\n").encode())
        for row in data:
            f.write(("\t".join(_fmt_g5(v) for v in row) + "\n").encode())


def generate_header(x, prefix: str = "H") -> list[str]:
    """Port of generate_header.m: ['CELL', 'H1', ..., 'Hn'] where n is x
    itself (scalar) or x's column count. MATLAB ignores `prefix` (always
    'H'); kept for parity."""
    a = np.asarray(x)
    if a.size == 0:
        raise ValueError("# of elements is zero")
    n = int(a.item()) if a.size == 1 else np.atleast_2d(a).shape[1]
    return ["CELL"] + [f"H{i}" for i in range(1, n + 1)]


def _get_fval(x, fname):
    if x is None or (isinstance(x, np.ndarray) and x.size == 0):
        return None
    return x[fname] if isinstance(x, dict) else getattr(x, fname)


def tc2array(tc, fname: str, filter_func=None, mid_list=None):
    """Port of TC2array.m: stack field `fname` (after filter_func) of every
    per-unit entry of `tc` (e.g. TuningCurveData.cell column) row-wise.
    Empty entries contribute nothing. Returns (v, mids, num_psth): mids
    repeats mid_list[i] once per row from entry i (empty unless mid_list)."""
    f = filter_func or (lambda a: a)
    vals = []
    for x in tc:
        y = _get_fval(x, fname)
        vals.append(None if y is None else np.atleast_2d(f(y)))
    rows = [v for v in vals if v is not None and v.size]
    v = np.vstack(rows) if rows else np.empty((0, 0))
    num = np.array([0 if a is None else a.shape[0] for a in vals])
    mids = np.empty(0)
    if mid_list is not None:
        if len(tc) != len(mid_list):
            raise ValueError("TC and mid_list lengths differ")
        mids = np.repeat(np.asarray(mid_list, dtype=float), num)
    return v, mids, num


def pd2tb(keys, v, grid, row_off: int = 2, col_off: int = 2) -> np.ndarray:
    """Port of pd2tb.m: fill a NaN array shaped like `grid` (cell grid from
    load_tabular_dataset_info) with v's value for each cell's dataname, matched
    against `keys` (unitkey5 rows). Offsets are 1-based like MATLAB. Cells
    empty or starting with '%'/'-' are skipped; text after '%' or '-' is cut
    (keeping any space before it, which makes the name unparsable, as in MATLAB)."""
    from libtimeseries.population import str2unitkey5

    keys = np.atleast_2d(np.asarray(keys, dtype=float))
    v = np.asarray(v, dtype=float).ravel()
    if keys.shape[0] != v.size:
        raise ValueError("keys and v must have the same number of rows")
    n_r, n_c = len(grid), max(len(r) for r in grid)
    out = np.full((n_r, n_c), np.nan)
    for i_c in range(col_off - 1, n_c):
        for i_r in range(row_off - 1, n_r):
            s = grid[i_r][i_c] if i_c < len(grid[i_r]) else ""
            if not s or s[0] in "%-":
                continue
            for ch in "%-":
                if ch in s:
                    s = s[: s.index(ch)]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                nk = np.asarray(str2unitkey5([s]), dtype=float).ravel()
            b = np.all(np.abs(keys - nk) < 1e-5, axis=1)
            if b.sum() == 1:
                out[i_r, i_c] = v[b][0]
            elif b.sum() == 0:
                warnings.warn(f"Cannot find key {s} in aPD")
            else:
                warnings.warn(f"Multiple elements find match {s}")
    return out


def add_pcd_col(pop: PopulationData, col_names, ar_data) -> PopulationData:
    """Port of add_pcd_col.m: append columns to a PopulationData. MATLAB
    edits aPD/pcd_colname/column-index variables in the base workspace; this
    returns a new PopulationData (col gains the new 0-based indices). Raises
    on a name already present, as MATLAB does."""
    ar = np.asarray(ar_data, dtype=float)
    if ar.ndim == 1:
        ar = ar[:, None]
    if len(col_names) != ar.shape[1]:
        raise ValueError("number of names and data columns differ")
    if ar.shape[0] != pop.apd.shape[0]:
        raise ValueError("row count differs from apd")
    colname = list(pop.colname)
    for name in col_names:
        if name in colname:
            raise ValueError(f"adding column name {name} is redundant to [{colname.index(name) + 1}] column")
        colname.append(name)
    return PopulationData(apd=np.hstack([pop.apd, ar]), colname=colname,
                          col={n: i for i, n in enumerate(colname)})


def save_table(fpath, col_names, values, unitkey: str, analysis_dir=None) -> None:
    """Port of save_table.m: store one row (named columns) for `unitkey` in
    `<dir>/<name>.dat` via store_results. MATLAB takes a one-row table and
    reads unitkey/analysis dir from the global `data`; here they're
    arguments (analysis_dir is used when fpath has no directory)."""
    fdir, fn = os.path.split(str(fpath))
    fn = os.path.splitext(fn)[0]
    if not fdir:
        if analysis_dir is None:
            raise ValueError("fpath has no directory: pass analysis_dir")
        fdir = str(analysis_dir)
    store_results(fdir, fn + ".dat", unitkey, list(col_names), np.atleast_1d(np.asarray(values, dtype=float)))


def save_key(*args, **kwargs):
    """Port stub of save_key.m. WON'T PORT (HRK, 2026-12-14): only used by the legacy
    save_psth.m. Always raises NotImplementedError; use libtimeseries.psth_io.save_psth."""
    raise NotImplementedError("save_key: legacy key-based save not implemented -- HRK decided not to "
                              "port it (2026-12-14). Use libtimeseries.psth_io.save_psth instead.")
