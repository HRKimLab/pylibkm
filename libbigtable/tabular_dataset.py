# Port of libbigtable's tabular-dataset-info loading pipeline:
# load_tabular_dataset_info.m, get_datanames.m, get_datanames_col.m.
# trim2table.m is not ported as a separate function -- see CLAUDE.md.
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from libtimeseries.population import str2unitkey5

_STRTOK_COMMENT_DELIMS = ", %?"


def _strtok(s: str, delims: str) -> str:
    """Port of MATLAB's strtok(s, delims) (first output only): skip
    leading delimiter chars, then return the token up to the next
    delimiter char (or the whole rest of the string)."""
    i = 0
    while i < len(s) and s[i] in delims:
        i += 1
    j = i
    while j < len(s) and s[j] not in delims:
        j += 1
    return s[i:j]


def _str2num(s: str) -> float | None:
    """Port of MATLAB's str2num(x) for the plain-numeric case used here:
    returns the parsed number, or None if x isn't numeric (str2num
    returns [] in MATLAB, which is falsy/empty)."""
    s = s.strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def load_tabular_dataset_info(
    fpath: str | Path,
    delim: str | None = None,
    num_skip_lines: int = 0,
    num_header: int = 0,
) -> list[list[str]]:
    """Port of load_tabular_dataset_info.m, cell-array output only.

    Real MATLAB returns [cD, tD, cTag, tTag]: cD (cell array) and tD (a
    MATLAB `table` built from cD) carry the same data, cTag/tTag are
    declared outputs that are never assigned anywhere in the function
    body (would error "not assigned" if requested). Both real callers of
    this function request only 1-2 outputs and, in every case found, end
    up using the cell array (see CLAUDE.md for the full explanation) --
    so this only returns that: a rectangular grid (row 0 = header, i.e.
    corner cell + animal ids for a row-oriented file, or tag names for a
    columnar file; remaining rows = data, first column = row label).
    """
    fpath = Path(fpath)
    if delim is None:
        ext = fpath.suffix.lower()
        delim = "," if ext == ".csv" else "\t"

    text = fpath.read_text()
    # Google Sheets exports an embedded soft line-break within a cell as
    # "\r " (CR followed by a space) -- must not be treated as a real row
    # break, unlike a genuine "\r\n"/"\n" row terminator.
    text = text.replace("\r ", ";")

    lines = text.splitlines()
    lines = lines[num_skip_lines:]
    if not lines:
        return []

    # MATLAB textscan('%s', 'Delimiter', delim) skips leading whitespace
    # (' ' and '\b', minus the delimiter) in each field and keeps trailing
    # whitespace, so a cell holding only a space reads as ''.
    ws = "".join(c for c in " \b" if c != delim)

    def _split(line):
        return [f.lstrip(ws) for f in line.split(delim)]

    header = _split(lines[0])
    n_col = len(header)
    data_lines = lines[1 + num_header :]

    grid = [header]
    for line in data_lines:
        row = _split(line)
        if len(row) < n_col:
            row = row + [""] * (n_col - len(row))
        else:
            row = row[:n_col]
        grid.append(row)

    # eliminate rows whose first column starts with '%'/'-' (row 0 protected)
    grid = [grid[0]] + [row for row in grid[1:] if not (row[0] and row[0][0] in "%-")]

    # eliminate columns whose header (row 0) cell is empty or starts with '%'/'-' (col 0 protected)
    keep_cols = [0] + [c for c in range(1, n_col) if grid[0][c] and grid[0][c][0] not in "%-"]
    grid = [[row[c] for c in keep_cols] for row in grid]

    # trim comments from every row's first column (including the header/corner cell)
    for row in grid:
        row[0] = _strtok(row[0], _STRTOK_COMMENT_DELIMS)

    return grid


def _mids_from_header_row(header: list[str]) -> dict[int, int]:
    n_mids: dict[int, int] = {}
    for c in range(1, len(header)):
        cell = header[c]
        num = _str2num(cell)
        if num is not None:
            n_mids[c] = int(num)
        elif cell and cell[0] in "mM" and _str2num(cell[1:]) is not None:
            n_mids[c] = int(_str2num(cell[1:]))
        else:
            raise ValueError(f"First row of column {c} is not animal numbers: {cell!r}")
    return n_mids


def _parse_leading_m_number(s: str) -> int | None:
    m = re.match(r"^m(\d+)", s)
    return int(m.group(1)) if m else None


def _clean_dataname_cell(cell: str, mid_for_col: str, expected_mid: int | None, check_mid: bool) -> str:
    if not cell:
        return cell
    if cell[0] == "s":
        cell = f"m{mid_for_col}{cell}"
    elif cell[0] == "m":
        mid_ext = _parse_leading_m_number(cell)
        if check_mid and expected_mid is not None and mid_ext != expected_mid:
            raise ValueError(f"{cell} does not match to mid({expected_mid})")
    if cell and cell[0] == "%":
        cell = "-" + cell
    return _strtok(cell, _STRTOK_COMMENT_DELIMS)


def _mids_sids_from_dnames(dnames: list[str]) -> tuple[list[int], list[list[int]]]:
    if not dnames:
        return [], []
    uk = str2unitkey5(dnames)
    mids = sorted({int(x) for x in uk[:, 0] if not np.isnan(x)})
    sids = [sorted({int(x) for x in uk[uk[:, 0] == mid, 1]}) for mid in mids]
    return mids, sids


def get_datanames(
    grid: list[list[str]] | str,
    data_tags: str | list[str] | None = None,
    exact_match: bool = False,
    check_mid: bool = True,
) -> tuple[list[str], list[int], list[list[int]]]:
    """Port of get_datanames.m, cell-array input only (no MATLAB `table`
    branch -- see CLAUDE.md). Row-oriented: tag names down column 0
    (rows 1+), animal ids across row 0 (columns 1+).
    """
    if grid == "NO_FILTER" or data_tags == "NO_FILTER":
        return [], [], []

    if isinstance(data_tags, list):
        # Real MATLAB behavior: this combine branch only computes dnames;
        # mids/sids stay at their initial empty values regardless of what
        # the individual sub-calls found. Not a bug -- replicated exactly.
        dnames: list[str] = []
        for tag in data_tags:
            sub_dnames, _, _ = get_datanames(grid, tag, exact_match=exact_match, check_mid=check_mid)
            dnames.extend(sub_dnames)
        return dnames, [], []

    if data_tags is None:
        dnames = [row[0] for row in grid[1:]]
        if exact_match:
            dnames = [f"^{d}$" for d in dnames]
        return dnames, [], []

    n_mids = _mids_from_header_row(grid[0])

    work = [row[:] for row in grid]
    for r in range(1, len(work)):
        for c in range(1, len(work[r])):
            work[r][c] = _clean_dataname_cell(work[r][c], work[0][c], n_mids.get(c), check_mid)

    matching_rows = [r for r in range(len(work)) if re.search(data_tags, work[r][0])]

    if data_tags == "all":
        rows_to_use = list(range(1, len(work)))
    elif not matching_rows:
        raise ValueError(f"cannot find the protocol name {data_tags} in the 1st column of the table.")
    else:
        rows_to_use = matching_rows

    # MATLAB's dnames(:)' flattens column-major: outer loop over columns,
    # inner loop over the (possibly tag-filtered) rows.
    n_cols = max((len(work[r]) for r in rows_to_use), default=0)
    dnames = [work[r][c] for c in range(1, n_cols) for r in rows_to_use]

    dnames = [d for d in dnames if d and d[0] != "-"]

    mids, sids = _mids_sids_from_dnames(dnames)
    return dnames, mids, sids


def get_datanames_col(
    grid: list[list[str]] | str,
    data_tags: str | list[str] | None = None,
) -> tuple[list[str], list[int], list[list[int]]]:
    """Port of get_datanames_col.m, cell-array input only (no MATLAB
    `table` branch -- see CLAUDE.md). Columnar: tag names across row 0
    (columns 1+), animal/session ids down column 0 (rows 1+). Unlike
    get_datanames, the source has no check_mid parameter -- mid
    cross-validation is always enforced here.
    """
    if grid == "NO_FILTER" or data_tags == "NO_FILTER":
        return [], [], []

    if isinstance(data_tags, list):
        dnames: list[str] = []
        for tag in data_tags:
            sub_dnames, _, _ = get_datanames_col(grid, tag)
            dnames.extend(sub_dnames)
        return dnames, [], []

    if data_tags is None:
        return list(grid[0][1:]), [], []

    n_mids: dict[int, int] = {}
    for r in range(1, len(grid)):
        num = _str2num(grid[r][0])
        if num is None:
            raise ValueError(f"First column of row {r} is not numeric id: {grid[r][0]!r}")
        n_mids[r] = int(num)

    work = [row[:] for row in grid]
    for r in range(1, len(work)):
        for c in range(1, len(work[r])):
            work[r][c] = _clean_dataname_cell(work[r][c], work[r][0], n_mids.get(r), True)

    matching_cols = [c for c in range(len(work[0])) if re.search(data_tags, work[0][c])]

    if data_tags == "all":
        cols_to_use = list(range(1, len(work[0])))
    elif not matching_cols:
        raise ValueError(f"No dataset with protocol name {data_tags}")
    else:
        cols_to_use = matching_cols

    # MATLAB's dnames(:)' flattens column-major: outer loop over the
    # (possibly tag-filtered) columns, inner loop over all id rows.
    rows_to_use = list(range(1, len(work)))
    dnames = [work[r][c] for c in cols_to_use for r in rows_to_use]

    dnames = [d for d in dnames if d and d[0] != "-"]

    mids, sids = _mids_sids_from_dnames(dnames)
    return dnames, mids, sids
