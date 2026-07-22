# Port of libbigtable's tuning-curve loading pipeline: LoadTuningCurves5Key.m
# and MatchNeuron5Key.m -- see CLAUDE.md for what's intentionally not
# ported (the text-file branch, multi-variable TCMatInfo,
# LoadTuningCurvesKey/LoadTuningCurves, and DistributeNeuronMap, a
# confirmed no-op for any config that never registers a containers.Map-
# valued TC result -- see match_neuron_5key's docstring).
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from libbigtable.population_data import PopulationData
from libtimeseries.population import str2unitkey5


@dataclass
class TuningCurveSpec:
    """One registered tuning-curve result, replacing MATLAB's three
    parallel cell arrays (TCExt{i}/TCSummary{i}/TCMatInfo{i}).

    ext: glob suffix to search for (e.g. '.mat').
    summary: directory to search, per subject -- either a bare directory
        name resolved as f"{analysis_root}/{mid}/{summary}" per subject
        (matching TCSummary{i} = 'trial_data\\'), or an explicit list of
        one directory per subject (in the same order as mon_of_interest).
    mat_info: name of the single .mat variable to load from each matching
        file. Only this (TCMatInfo{i} as a single string) is supported --
        the text-file branch (TCMatInfo{i} empty) and the multi-variable
        cell-array form are not ported; see CLAUDE.md.
    """

    ext: str
    summary: str | list[str]
    mat_info: str


@dataclass
class TuningCurveData:
    """Result of load_tuning_curves_5key -- MATLAB's cTC (cell array,
    [n_unit, n_result]) + TCunitkey ([n_unit, 5]).

    cell: cTC as a nested list, cell[i_unit][i_result]. Each entry is
        whatever scipy.io.loadmat returned for that variable (a mat_struct
        for a MATLAB struct, an ndarray for a numeric array), or None if
        that result's file/variable wasn't found for that unit. Left
        opaque/unparsed, matching MATLAB's own
        cTC{iRow,iR} = tmp.(TCMatInfo{iR}) (a plain assignment, no
        interpretation of the struct's own fields).
    unitkey: [n_unit, 5] float array (mid, sid, rid, eid, uid), sorted.
    col: spec.mat_info -> column index into `cell`, replacing MATLAB's
        eval-injected TC<name> variables (same PopulationData.col
        treatment as load_population_data).
    """

    cell: list[list[object | None]] = field(default_factory=list)
    unitkey: np.ndarray = field(default_factory=lambda: np.zeros((0, 5)))
    col: dict[str, int] = field(default_factory=dict)


def _resolve_tc_dirs(spec: TuningCurveSpec, mon_of_interest: list[int], analysis_root: str | Path | None) -> list[str]:
    if isinstance(spec.summary, list):
        if len(spec.summary) != len(mon_of_interest):
            raise ValueError(
                f"TuningCurveSpec {spec.ext!r}: summary list length ({len(spec.summary)}) "
                f"must match mon_of_interest length ({len(mon_of_interest)})"
            )
        return list(spec.summary)

    if analysis_root is None:
        raise ValueError(f"TuningCurveSpec {spec.ext!r}: summary {spec.summary!r} needs analysis_root")
    return [str(Path(analysis_root) / str(mid) / spec.summary) for mid in mon_of_interest]


def load_tuning_curves_5key(
    mon_of_interest: list[int],
    session_of_interest: list[list[int]],
    specs: list[TuningCurveSpec],
    analysis_root: str | Path | None = None,
) -> TuningCurveData:
    """Port of LoadTuningCurves5Key.m, redesigned as a function (same
    treatment as load_population_data -- the MATLAB original is a script
    that eval()-injects a TC<name> column-index variable per result into
    the caller's workspace; this returns a TuningCurveData object with a
    `col` dict instead).

    Loads per-unit .mat files (one file per unit, glob-matched as
    f"m{mid}s{sid}r*{ext}" under each subject's resolved directory) rather
    than per-subject accumulated files -- unlike load_population_data,
    there is no "shared single file" mode here; LoadTuningCurves5Key.m
    always searches a per-subject directory.

    Known deviation: real MATLAB grows `TCunitkey` unconditionally (one
    row per newly-seen unit key) but only grows `cTC` when a requested
    variable is actually found in that unit's file. Since MATLAB cell
    arrays only grow via explicit index assignment, if the row with the
    highest processing-order index never gets a successful variable match
    (e.g. its file is a per-electrode file containing only `neuron_data`,
    none of the registered TCMatInfo names), `cTC` ends up with FEWER rows
    than `TCunitkey` -- confirmed via a real MATLAB run (MonkOfInterest=27,
    sessions 10-16) crashing on the final `cTC = cTC(iSortRow,:)` reindex
    with "Index in position 1 exceeds array bounds. Index must not exceed
    19" (TCunitkey had 23 rows). This function implements the evidently
    intended behavior instead: `cell` and `unitkey` always have the same
    row count, with unmatched entries left as `None`.
    """
    if len(mon_of_interest) != len(session_of_interest):
        raise ValueError(
            f"mon_of_interest length ({len(mon_of_interest)}) must match "
            f"session_of_interest length ({len(session_of_interest)})"
        )

    col = {spec.mat_info: i for i, spec in enumerate(specs)}

    unitkeys: list[np.ndarray] = []
    cell: list[list[object | None]] = []

    def _find_or_add_row(nkey: np.ndarray) -> int:
        for i, uk in enumerate(unitkeys):
            if np.array_equal(uk, nkey):
                return i
        unitkeys.append(nkey)
        cell.append([None] * len(specs))
        return len(unitkeys) - 1

    for i_r, spec in enumerate(specs):
        dirs = _resolve_tc_dirs(spec, mon_of_interest, analysis_root)

        for i_m, monkid in enumerate(mon_of_interest):
            tuning_dir = Path(dirs[i_m])
            for cellid in session_of_interest[i_m]:
                pattern = f"m{monkid}s{cellid}r*{spec.ext}"
                flist = sorted(tuning_dir.glob(pattern))
                if not flist:
                    continue

                for fpath in flist:
                    nkey = str2unitkey5(fpath.stem)[0]
                    row = _find_or_add_row(nkey)

                    loaded = loadmat(fpath, variable_names=[spec.mat_info], squeeze_me=True, struct_as_record=False)
                    if spec.mat_info in loaded:
                        cell[row][i_r] = loaded[spec.mat_info]

    if not unitkeys:
        return TuningCurveData(cell=[], unitkey=np.zeros((0, 5)), col=col)

    unitkey = np.array(unitkeys)
    order = np.lexsort([unitkey[:, c] for c in range(4, -1, -1)])
    unitkey = unitkey[order]
    cell = [cell[i] for i in order]

    return TuningCurveData(cell=cell, unitkey=unitkey, col=col)


def match_neuron_5key(pop: PopulationData, tc: TuningCurveData) -> tuple[PopulationData, TuningCurveData]:
    """Port of MatchNeuron5Key.m: unions `PopulationData.apd`'s and
    `TuningCurveData.unitkey`'s 5-keys, producing new `apd`/`cell` arrays
    sized to the union -- rows present in only one source are NaN/`None`-
    padded on the other.

    `DistributeNeuronMap.m` (MATLAB's line immediately before this one)
    is a confirmed no-op for any `load_tuning_curves_5key` config that
    never registers a `containers.Map`-valued `TCMatInfo` result (e.g.
    `mNeuronData`/`neuron_data` -- both commented out in the one real
    caller found, `pop_DA_GCaMP_ramping.m`; every real result there
    -- `one_time_params`/`params`/`tr` (`struct`), `trial_data`
    (`double`) -- was confirmed via the MATLAB MCP tool to never be a
    `containers.Map`). Its only other effect (a stable sort of
    `TCunitkey`/`cTC` by unitkey) is already guaranteed by
    `load_tuning_curves_5key`'s own return value. So it's simply not
    called here rather than ported as a real function.
    """
    apd_keys = pop.apd[:, :5]
    tc_keys = tc.unitkey

    combined = np.vstack([apd_keys, tc_keys]) if tc_keys.size else apd_keys.copy()
    union_key = np.unique(combined, axis=0)
    n_union = union_key.shape[0]

    new_apd = np.full((n_union, pop.apd.shape[1]), np.nan)
    new_cell: list[list[object | None]] = [[None] * len(tc.col) for _ in range(n_union)]

    for i_r in range(n_union):
        key = union_key[i_r]

        match_apd = np.flatnonzero(np.all(apd_keys == key, axis=1))
        if match_apd.size > 1:
            raise ValueError(f"Multiple match key: {key}")
        if match_apd.size == 1:
            new_apd[i_r, :] = pop.apd[match_apd[0], :]

        match_tc = np.flatnonzero(np.all(tc_keys == key, axis=1)) if tc_keys.size else np.array([], dtype=int)
        if match_tc.size > 1:
            raise ValueError(f"Multiple match key: {key}")
        if match_tc.size == 1:
            new_cell[i_r] = list(tc.cell[match_tc[0]])

        if match_apd.size == 0 and match_tc.size == 0:
            raise AssertionError(f"union row {key} matched neither aPD nor TCunitkey")

    new_apd[:, :5] = union_key

    new_pop = dataclasses.replace(pop, apd=new_apd)
    new_tc = dataclasses.replace(tc, unitkey=union_key, cell=new_cell)
    return new_pop, new_tc
