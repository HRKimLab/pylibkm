# Port of libbigtable's core aPD table pipeline: LoadPopulationData5Key.m
# (the script, redesigned as a function -- see CLAUDE.md), ReadCellDataKey.m
# (internal helper), and SaveResults.m. See CLAUDE.md for what's
# intentionally not ported from this category.
from __future__ import annotations

import dataclasses
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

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


def extract_unit_info(unitkey: str) -> np.ndarray:
    """Port of ExtractUnitInfo.m: the legacy TT/FP/BlackRock-quirk-aware
    unitkey parser `read_cell_data_key` actually uses (not `str2unitkey5`
    -- see that function's docstring for why this matters).

    More lenient than `str2unitkey5`: MATLAB's
    `sscanf(unitkey, 'm%ds%dr%de%du%d')` is a *partial* match -- it
    consumes literal/`%d` fields left-to-right and simply stops (keeping
    whatever it already parsed) the moment one doesn't match, rather than
    requiring the whole string to match a known pattern. E.g.
    'm110s3r1eu1' (malformed -- no digit between 'e' and 'u', confirmed
    present in real lab data) parses to 3 fields (mid/sid/rid) before
    stopping at 'e', giving `[110, 3, 1, -1, -1]` -- `str2unitkey5` fails
    to parse this at all and returns all-NaN, which is what surfaced this
    difference (a real "incorrect subject number" crash reading
    `ramping_fp_v3.dat`, confirmed against real MATLAB via the MATLAB MCP
    tool: `ExtractUnitInfo('m110s3r1eu1')` returns exactly
    `monkid=110 cellid=3 runid=1 electid=-1 unitid=-1`).

    Returns a `[5]` array (single-key only, unlike `str2unitkey5`'s
    always-`[n, 5]` convention -- matches `ExtractUnitInfo.m`'s own
    single-string-at-a-time signature).
    """
    key = unitkey
    if "TT" in key:
        for n in "23456789":
            key = key.replace(f"_{n}_0", "_0")
    key = key.replace("_FP", "e").replace("FP", "e")
    key = key.replace("_TT", "e").replace("TT", "e")
    key = key.replace("_0", "u").replace("_", "u")
    if "," in key:
        key = key[: key.index(",")]

    # sscanf(key, 'm%ds%dr%de%du%d'): partial match, stop at first failure.
    parsed: list[int] = []
    pos = 0
    for prefix in "msreu":
        if pos >= len(key) or key[pos] != prefix:
            break
        m = re.match(r"-?\d+", key[pos + 1 :])
        if not m:
            break
        parsed.append(int(m.group()))
        pos += 1 + m.end()

    if len(parsed) == 3:
        parsed += [-1, -1]
    elif len(parsed) != 5:
        warnings.warn(f"Failed to interpret unitkey {unitkey}")
        parsed = [-1, -1, -1, -1, -1]

    return np.array(parsed, dtype=float)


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
    [n_row, 5] (mid, sid, rid, eid, uid), parsed via `extract_unit_info`
    (real MATLAB's own `ReadCellDataKey.m` uses `ExtractUnitInfo`, not
    `str2unitkey5` -- an earlier round of this port used `str2unitkey5`
    here instead, on the reasoning that current real `.dat` files already
    match its format directly; a real caller with genuinely malformed
    dataname strings in a real file later proved that assumption wrong
    (`ExtractUnitInfo`'s more lenient partial-match parsing succeeds where
    `str2unitkey5` fails outright) -- see `extract_unit_info`'s docstring
    for the concrete example, confirmed against real MATLAB).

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

    nkey5 = np.array([extract_unit_info(k) for k in keys]) if keys else np.zeros((0, 5))
    return data, nkey5, header


def _resolve_summary_paths(
    spec: ResultSpec, mon_of_interest: list[int], analysis_root: str | Path | None
) -> tuple[str, list[str] | None]:
    """Decide which of LoadPopulationData5Key.m's branches applies.

    Returns (mode, paths) where mode is 'per_subject' (paths has one entry
    per subject in mon_of_interest) or 'shared' (paths is None, spec.summary
    itself is the single shared file).
    """
    # LoadPopulationData5Key.m:243-244: a summary ending in '/' or '\\' (or a list
    # whose first entry is a directory) selects the per-unit-files branch, not ported
    is_dir_branch = (isinstance(spec.summary, str) and spec.summary.endswith(("/", "\\"))) or (
        isinstance(spec.summary, list) and spec.summary and Path(spec.summary[0]).is_dir())
    if is_dir_branch:
        raise NotImplementedError(
            f"ResultSpec {spec.ext!r}: summary {spec.summary!r} is a directory; "
            "LoadPopulationData5Key's per-unit-files branch is not ported")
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

    # MATLAB writes the numbers with dlmwrite's defaults: %.5g (5 significant
    # digits), NaN/Inf spelled out, rows ending in \n (only the header line,
    # written by fprintf, ends in \r\n). Matching it keeps Python-written
    # files -- and every statistic computed from them -- identical to MATLAB's.
    with open(fpath, "a", newline="") as f:
        f.write("\t".join(_fmt_dlmwrite(v) for v in row) + "\n")


def _fmt_dlmwrite(v) -> str:
    v = float(v)
    if np.isnan(v):
        return "NaN"
    if np.isinf(v):
        return "Inf" if v > 0 else "-Inf"
    return f"{v:.5g}"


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


def transfer_beh_to_neurons(pop: PopulationData, b_beh: np.ndarray, *, verbose: bool = True) -> PopulationData:
    """Port of transfer_beh_to_neurons.m: copies every non-key column from
    each behavior row (`b_beh`, `eid==-1 and uid==-1` rows) onto every row
    (typically neuron rows) sharing the same `(mid, sid, rid)`.

    KEY_COLS is hardcoded to the first 5 columns (`[0:5]`) rather than
    taken as a parameter -- every real caller found uses `1:5` (MATLAB
    1-based, confirmed via the MATLAB MCP tool), matching this project's
    own established "first 5 columns are always the unitkey5" convention
    used everywhere else (e.g. `pop.apd[:, :5]`).

    Real MATLAB's `bBehRes = any(aPD(bBeh,:), 1)`: confirmed empirically
    via the MATLAB MCP tool (`any(NaN)`, `any([NaN NaN NaN])`,
    `any([0 NaN 0])` all return 0/false) that MATLAB's `any()` treats NaN
    as falsy, same as a plain `!= 0` check -- NOT truthy, contrary to an
    earlier version of this port's documented "known deviation" here
    (untested against a genuinely all-NaN behavior column at the time;
    caught once a dataset with many more neuron-only result columns,
    e.g. protocol_specific/DARamping/pop_DASensor_ramping.py's fr_/tp_/
    tpp_/ss_/etc., made an all-NaN behavior column common enough to
    surface real, wrong data -- an all-NaN column was being copied onto
    every matching neuron row, wiping out valid neuron-only data). Ported
    as `(beh_rows != 0) & ~isnan(beh_rows)`, NOT a plain `beh_rows != 0`
    -- NumPy's `!=` returns True for NaN vs anything (NaN is never equal
    to anything, including via `!=`), the opposite of what's needed here;
    isnan() must be excluded explicitly to match MATLAB's any(). Also:
    the printed "...to %d neurons" count includes the behavior row itself
    (it trivially matches its own mid/sid/rid) -- real MATLAB's literal
    behavior, not corrected here.
    """
    apd = pop.apd.copy()
    b_beh = np.asarray(b_beh, dtype=bool)

    beh_rows = apd[b_beh, :]
    b_beh_res = np.any((beh_rows != 0) & ~np.isnan(beh_rows), axis=0)
    b_beh_res[:5] = False

    for i_b in np.flatnonzero(b_beh):
        b_member = np.all(apd[:, :3] == apd[i_b, :3], axis=1)
        n_match = int(np.count_nonzero(b_member))
        if verbose and n_match > 0:
            print(
                f"transfer m{int(apd[i_b, 0])}s{int(apd[i_b, 1])}r{int(apd[i_b, 2])} "
                f"behavior results to {n_match} neurons"
            )
        for i_n in np.flatnonzero(b_member):
            if i_n == i_b:
                continue
            apd[i_n, b_beh_res] = apd[i_b, b_beh_res]

    return dataclasses.replace(pop, apd=apd)
