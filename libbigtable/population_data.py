# Port of libbigtable's core aPD table pipeline: LoadPopulationData5Key.m
# (the script, redesigned as a function -- see CLAUDE.md), ReadCellDataKey.m
# (internal helper), and SaveResults.m. See CLAUDE.md for what's
# intentionally not ported from this category.
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from libtimeseries.population import str2unitkey5

# ReadCellDataByKey.m's sentinel for a 'TreatAsEmpty' field ('--' tokens).
EMPTY_VAL = -987.654

_UNITKEY_MARKERS = ("FILE", "CELL")


@dataclass
class ResultSpec:
    """One registered result file/directory, replacing MATLAB's four
    parallel cell arrays (ResultsExt{i}/ResultsHeader{i}/ResultsSummary{i}/
    ResultsMultipleDelims{i}) with a single structured object.

    header: column names, in file order, including the unitkey column
        (marked 'FILE' or 'CELL') and any columns to skip (marked 'NA').
        May also be passed as a single space-separated string, matching
        MATLAB's ResultsHeader{i} flexibility.
    summary: a directory-of-per-unit-files path is NOT supported (see
        CLAUDE.md -- no real test data for that branch this round). Either
        a single shared accumulated-file path, or a list of one path per
        subject (in the same order as `mon_of_interest`), or a bare
        filename resolved as f"{analysis_root}/{mid}/{summary}" per subject.
    """

    ext: str
    header: list[str] | str
    summary: str | list[str]
    multiple_delims: bool = False


@dataclass
class PopulationData:
    """Result of load_population_data -- replaces MATLAB's aPD array +
    pcd_colname + pcd_col2res + eval()-injected per-column index variables.

    apd: [n_entity, n_col] float array. Columns 0-4 are always the
        unitkey5 (mid, sid, rid, eid, uid).
    colname: column names, length n_col (first 5 are 'MonkID'/'CellID'/
        'RunID'/'ElectID'/'UnitID').
    col: colname -> 0-based column index, replacing MATLAB's eval-injected
        1-based variables (e.g. `beh_MEAN_GROUP_1 = 5;` -> `col['beh_MEAN_GROUP_1'] == 4`).
        Deliberate 0-based deviation -- see CLAUDE.md.
    col2res: length n_col, index into the `results` list passed to
        load_population_data (-1 for the 5 key columns).
    """

    apd: np.ndarray
    colname: list[str] = field(default_factory=list)
    col: dict[str, int] = field(default_factory=dict)
    col2res: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))


def _normalize_header(header: list[str] | str) -> list[str]:
    if isinstance(header, str):
        return header.split()
    return list(header)


def read_cell_data_key(
    fpath: str | Path,
    header: list[str] | str | None,
    num_header: int = 1,
    multiple_delims: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Port of ReadCellDataKey.m (internally named ReadCellDataByKey.m).

    Reads one accumulated result file: first column is a unitkey string,
    the rest are numeric. Returns (data, nkey5, header) where data is
    [n_row, n_col-1] (excludes the unitkey column) and nkey5 is
    [n_row, 5] (mid, sid, rid, eid, uid), parsed via str2unitkey5.

    header=None (or a single-element list) triggers auto-reading the first
    line of the file as the header, matching MATLAB's
    `if numel(ResultsHeader) == 1` branch.
    """
    fpath = Path(fpath)
    lines = fpath.read_text().splitlines()

    if header is None or (not isinstance(header, str) and len(header) <= 1):
        header_line = lines[0] if lines else ""
        header = header_line.split()
    else:
        header = _normalize_header(header)

    n_col = len(header)
    delim = None if multiple_delims else "\t"

    data_lines = lines[num_header:]
    keys: list[str] = []
    rows: list[list[float]] = []
    for line in data_lines:
        if not line.strip():
            continue
        # MATLAB's CommentStyle='%': truncate the line at a literal '%'.
        if "%" in line:
            line = line[: line.index("%")]
        if not line.strip():
            continue
        tokens = line.split(delim) if delim else line.split()
        tokens = [t.strip() for t in tokens]
        keys.append(tokens[0])
        row = []
        for t in tokens[1:]:
            if t == "" or t == "--":
                row.append(EMPTY_VAL)
            else:
                row.append(float(t))
        rows.append(row)

    if not rows:
        return np.zeros((0, max(n_col - 1, 0))), np.zeros((0, 5)), header

    max_len = max(len(r) for r in rows)
    data = np.full((len(rows), max_len), np.nan)
    for i, r in enumerate(rows):
        data[i, : len(r)] = r

    if np.any(data == EMPTY_VAL):
        iR, iC = np.nonzero(data == EMPTY_VAL)
        warnings.warn(f"Empty value in {fpath} ({iR[0]}, {iC[0]})")

    if data.shape[1] != (n_col - 1):
        warnings.warn(
            f"loading {fpath}, header size excluding FILE/CELL "
            f"({n_col - 1}) and data size ({data.shape[1]}) do not match. "
            "Trim data size to header size"
        )
        data = data[:, : (n_col - 1)]

    nkey5 = str2unitkey5(keys)
    return data, nkey5, header


def _resolve_summary_paths(
    spec: ResultSpec, mon_of_interest: list[int], analysis_root: str | Path | None
) -> tuple[str, list[str] | None]:
    """Decide which of LoadPopulationData5Key.m's branches applies.

    Returns (mode, paths) where mode is 'per_subject' (paths has one entry
    per subject in mon_of_interest) or 'shared' (paths is None, spec.summary
    itself is the single shared file).
    """
    if isinstance(spec.summary, list):
        if len(spec.summary) != len(mon_of_interest):
            raise ValueError(
                f"ResultSpec {spec.ext!r}: summary list length ({len(spec.summary)}) "
                f"must match mon_of_interest length ({len(mon_of_interest)})"
            )
        return "per_subject", list(spec.summary)

    summary = spec.summary
    looks_like_existing_path = Path(summary).is_file()
    looks_like_drive_path = ":" in summary
    if not looks_like_existing_path and not looks_like_drive_path:
        if analysis_root is None:
            raise ValueError(
                f"ResultSpec {spec.ext!r}: summary {summary!r} is a relative filename "
                "but analysis_root was not given"
            )
        paths = [str(Path(analysis_root) / str(mid) / summary) for mid in mon_of_interest]
        return "per_subject", paths

    return "shared", None


def load_population_data(
    mon_of_interest: list[int],
    session_of_interest: list,
    results: list[ResultSpec],
    analysis_root: str | Path | None = None,
) -> PopulationData:
    """Port of LoadPopulationData5Key.m, redesigned as a function (see
    CLAUDE.md -- the MATLAB original is a script that eval()-injects a
    column-index variable per feature into the caller's workspace; this
    returns a PopulationData object with a `col` dict instead).

    Supports the two branches exercised by the real
    demo_population_analysis_framework.m: one accumulated file per subject
    (relative filename resolved via analysis_root, or an explicit list of
    per-subject paths) and a single shared accumulated file. The
    "directory of per-unit files" branch is NOT supported -- see CLAUDE.md.
    """
    if len(set(mon_of_interest)) != len(mon_of_interest):
        raise ValueError("mon_of_interest contains a duplicate subject id")
    if len(mon_of_interest) != len(session_of_interest):
        raise ValueError(
            f"mon_of_interest length ({len(mon_of_interest)}) must match "
            f"session_of_interest length ({len(session_of_interest)})"
        )

    colname = ["MonkID", "CellID", "RunID", "ElectID", "UnitID"]
    col: dict[str, int] = {name: i for i, name in enumerate(colname)}
    col2res: list[int] = [-1] * 5

    loaded_idx_per_res: list[list[int]] = []
    has_unitkey_per_res: list[bool] = []
    headers_per_res: list[list[str]] = []
    n_loaded_per_res: list[int] = []

    for iR, spec in enumerate(results):
        header = _normalize_header(spec.header)
        if any(" " in h for h in header if h):
            raise ValueError(f"ResultSpec {spec.ext!r}: header entries must not contain spaces")
        headers_per_res.append(header)
        has_unitkey = bool(header) and header[0] in _UNITKEY_MARKERS
        has_unitkey_per_res.append(has_unitkey)
        loaded_idx = [i for i, h in enumerate(header) if h not in ("NA",) + _UNITKEY_MARKERS]
        loaded_idx_per_res.append(loaded_idx)
        n_loaded_per_res.append(len(loaded_idx))

        for i in loaded_idx:
            varname = f"{spec.ext}{header[i]}"
            if varname in col:
                raise ValueError(f"Duplicate column name {varname!r} (from ResultSpec {spec.ext!r})")
            col[varname] = len(colname)
            colname.append(varname)
            col2res.append(iR)

    n_col = len(colname)
    n_col_accum = [5]
    for iR in range(len(results) - 1):
        n_col_accum.append(n_col_accum[-1] + n_loaded_per_res[iR])

    apd = np.full((0, n_col), np.nan)

    def _merge_row(nkey5_row: np.ndarray, values: np.ndarray, iR: int):
        nonlocal apd
        col_slice = slice(n_col_accum[iR], n_col_accum[iR] + n_loaded_per_res[iR])
        match = np.all(apd[:, :5] == nkey5_row, axis=1) if apd.shape[0] else np.zeros(0, dtype=bool)
        n_match = int(np.count_nonzero(match))
        if n_match > 1:
            raise ValueError(f"duplicate neuron key: {nkey5_row}")
        if n_match == 1:
            i_row = np.flatnonzero(match)[0]
            if np.any(~np.isnan(apd[i_row, col_slice])):
                warnings.warn(f"Data already exists for key {nkey5_row}. Overwrite it")
            apd[i_row, col_slice] = values
        else:
            new_row = np.full((1, n_col), np.nan)
            new_row[0, :5] = nkey5_row
            new_row[0, col_slice] = values
            apd = np.vstack([apd, new_row])

    for iR, spec in enumerate(results):
        if n_loaded_per_res[iR] == 0:
            continue
        header = headers_per_res[iR]
        loaded_idx = loaded_idx_per_res[iR]
        has_unitkey = has_unitkey_per_res[iR]
        data_col_idx = [i - (1 if has_unitkey else 0) for i in loaded_idx]

        mode, paths = _resolve_summary_paths(spec, mon_of_interest, analysis_root)

        if mode == "per_subject":
            for i_m, mid in enumerate(mon_of_interest):
                fpath = paths[i_m]
                if not Path(fpath).is_file():
                    warnings.warn(f"Cannot find file {fpath}")
                    continue
                data, nkey5, _ = read_cell_data_key(fpath, header, 1, spec.multiple_delims)
                bad = nkey5[:, 0] != mid
                if np.any(bad):
                    i_bad = np.flatnonzero(bad)[0]
                    raise ValueError(
                        f"{fpath}: some data have incorrect subject number "
                        f"({nkey5[i_bad, 0]} in the directory for {mid})"
                    )
                sess = np.asarray(session_of_interest[i_m])
                for i_row in range(nkey5.shape[0]):
                    if not np.isin(nkey5[i_row, 1], sess):
                        continue
                    _merge_row(nkey5[i_row], data[i_row, data_col_idx], iR)
        else:  # shared single accumulated file
            data, nkey5, file_header = read_cell_data_key(spec.summary, header, 1, spec.multiple_delims)
            for i_row in range(nkey5.shape[0]):
                mid = nkey5[i_row, 0]
                if mid not in mon_of_interest:
                    continue
                i_m = mon_of_interest.index(mid)
                sess = np.asarray(session_of_interest[i_m])
                if not np.isin(nkey5[i_row, 1], sess):
                    continue
                _merge_row(nkey5[i_row], data[i_row, data_col_idx], iR)

    order = np.lexsort([apd[:, c] for c in range(4, -1, -1)]) if apd.shape[0] else np.array([], dtype=int)
    apd = apd[order]

    return PopulationData(apd=apd, colname=colname, col=col, col2res=np.array(col2res, dtype=int))


def _write_result_row(
    fpath: Path,
    header: list[str],
    key_value: str | None,
    row: np.ndarray,
    append: bool,
) -> None:
    """Shared low-level writer for save_results/store_results: write the
    tab-delimited header (once, unless overwriting) then one data row,
    optionally prefixed with a unitkey value."""
    file_exists = fpath.is_file()
    print_header = bool(header) and (not file_exists or not append)
    mode = "a" if append else "w"

    if print_header or key_value is not None:
        with open(fpath, mode, newline="") as f:
            if print_header:
                f.write("\t".join(header) + "\r\n")
            if key_value is not None:
                f.write(f"{key_value}\t")

    with open(fpath, "a", newline="") as f:
        f.write("\t".join(f"{v:.10g}" for v in row) + "\r\n")


def save_results(
    fpath: str | Path,
    unitkey: str | list[str] | None,
    header: list[str] | None,
    data: np.ndarray,
    append: bool = False,
) -> None:
    """Port of SaveResults.m: save numeric data to a tab-delimited text
    file with a string header and a unitkey identifier column.

    unitkey may be a single string (data must be one row), a list of
    strings (one per row), or None (no unitkey column written).
    """
    data = np.atleast_2d(np.asarray(data, dtype=float))
    n_row = data.shape[0]

    if n_row > 1:
        if not isinstance(unitkey, list) or len(unitkey) != n_row:
            raise ValueError("unitkey must be a list of strings, one per row, when data has more than one row")
        for i_row in range(n_row):
            save_results(fpath, unitkey[i_row], header, data[i_row : i_row + 1, :], append=append)
            append = True
        return

    fpath = Path(fpath)
    single_key = unitkey[0] if isinstance(unitkey, list) else unitkey
    b_save_unitkey = single_key is not None

    header = list(header) if header else []
    if b_save_unitkey and (not header or header[0] not in _UNITKEY_MARKERS):
        header = ["CELL"] + header

    if header and header[0] in _UNITKEY_MARKERS:
        expected = len(header) - 1
    else:
        expected = len(header)
    if header and data.shape[1] != expected:
        raise ValueError(f"data size ({data.shape[1]}) does not match header size ({expected})")

    _write_result_row(fpath, header, single_key if b_save_unitkey else None, data[0, :], append)


def store_results(
    fdir: str | Path,
    fname: str,
    unitkey: str,
    header: list[str],
    data: np.ndarray,
    file_tag: str | None = None,
) -> None:
    """Port of StoreResults.m, ONE_FILE mode only. Appends one
    tab-delimited unitkey+data row to fdir/fname (creating fdir and
    writing the header if the file doesn't exist yet).

    StoreResults.m gates its behavior on a global gSave.type switch
    (ONE_FILE/KEY_FILES/PER_HOST); a grep across all of Z:\\km_lab found
    zero real callers anywhere that ever set gSave.type, so every real
    call site exercises the ONE_FILE default -- KEY_FILES/PER_HOST are
    not implemented (file_tag, which only matters for KEY_FILES, raises
    NotImplementedError if given non-None).
    """
    if file_tag is not None:
        raise NotImplementedError(
            "store_results only implements StoreResults.m's ONE_FILE mode "
            "(file_tag is unused there) -- KEY_FILES/PER_HOST modes are not "
            "ported since no real caller anywhere in the lab sets gSave.type "
            "to select them"
        )

    fdir = Path(fdir)
    fdir.mkdir(parents=True, exist_ok=True)
    fpath = fdir / fname

    row = np.atleast_1d(np.asarray(data, dtype=float)).ravel()
    header = list(header) if header else []
    if not header or header[0] not in _UNITKEY_MARKERS:
        header = ["CELL"] + header

    expected = len(header) - 1
    if row.shape[0] != expected:
        raise ValueError(f"data size ({row.shape[0]}) does not match header size ({expected})")

    # ONE_FILE mode always appends (fopen_option='a' unconditionally in
    # StoreResults.m); the header is only (re)written when the file is new.
    _write_result_row(fpath, header, unitkey, row, append=True)
