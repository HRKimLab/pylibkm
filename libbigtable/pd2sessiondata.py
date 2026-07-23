# Port of libkm/libbigtable/pd2per_animal_sb_session.m (function name pd2pa
# inside the file -- filename/function-name mismatch in the MATLAB source,
# harmless there since MATLAB dispatches by filename, same pattern already
# seen in ReadCellDataKey.m/ReadCellDataByKey.m) and pd2sessiondata.m, its
# thin wrapper. First real caller in this port:
# protocol_specific/DARamping/pop_DASensor_ramping.py.
from __future__ import annotations

import warnings

import numpy as np

from libtimeseries.population import str2unitkey5


def pd2per_animal_sb_session(
    apd: np.ndarray,
    results: np.ndarray,
    eid_uid_filter=None,
    start_sid: dict[int, float] | None = None,
    *,
    key_cols: np.ndarray | None = None,
    pcd_colname: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Port of pd2per_animal_sb_session.m (pd2pa): reshape a population
    array (apd/results) into per-animal data sorted by session #, relative
    to `start_sid[mid]`. `start_sid` is a {mid: value} dict, not an array
    indexed by mid (see pd2sessiondata's docstring for why) -- missing
    mids default to 1, matching real MATLAB's `start_sid = ones(...)`
    default when the argument isn't given at all.

    `key_cols`/`pcd_colname` replace real MATLAB's `evalin('base', ...)`
    ambient-workspace lookups of `KEY_COLS`/`pcd_colname` -- pass them
    explicitly (e.g. from a PopulationData). The `pcd_colname[3] ==
    'ElectID'` branch (legacy primate-era 4-column-key eid/uid
    restriction) is real but dead for any modern 5-column unitkey5
    dataset (confirmed empirically: pcd_colname[3]=='RunID' for the real
    DASensor dataset this was ported against) -- implemented for fidelity
    but not exercised by any real caller found.

    Returns (session_ids, padata, mid_list). padata is [n_animal, n_day,
    n_result].
    """
    apd = np.asarray(apd, dtype=float)
    results = np.asarray(results, dtype=float)
    if key_cols is None:
        key_cols = np.array([1, 2, 3, 4, 5])
    key_cols = np.asarray(key_cols, dtype=int)

    if start_sid is None:
        start_sid = {}
    if eid_uid_filter is None:
        eid_uid_filter = (-1, -1)
    assert apd.shape[0] == results.shape[0]

    mid_list = np.unique(apd[~np.isnan(apd[:, 0]), 0])
    num_animal = mid_list.size
    max_session = int(np.nanmax(apd[:, 1]))
    n_results = results.shape[1]

    use_eid_filter = pcd_colname is not None and len(pcd_colname) > 2 and pcd_colname[2] == "ElectID"

    padata = np.full((num_animal, max_session, n_results), np.nan)

    for i_r in range(n_results):
        for i_a, mid in enumerate(mid_list):
            if use_eid_filter:
                eid_col = key_cols[-2] - 1
                uid_col = key_cols[-1] - 1
                b_v = (apd[:, 0] == mid) & (apd[:, eid_col] == eid_uid_filter[0]) & (apd[:, uid_col] == eid_uid_filter[1])
            else:
                b_v = apd[:, 0] == mid
            res = results[b_v, i_r]
            sid = apd[b_v, 1] - start_sid.get(int(mid), 1.0) + 1
            b_pos_sid = sid > 0
            sid_pos = sid[b_pos_sid]
            if sid_pos.size != np.unique(sid_pos[~np.isnan(sid_pos)]).size:
                redundant = np.setdiff1d(sid_pos, np.unique(sid_pos[~np.isnan(sid_pos)]))
                warnings.warn(f"m{int(mid)}s[{' '.join(str(int(s)) for s in redundant)}] is redundant. data will be overwritten.")
            valid_idx = sid_pos[~np.isnan(sid_pos)].astype(int) - 1
            res_pos = res[b_pos_sid][~np.isnan(sid_pos)]
            padata[i_a, valid_idx, i_r] = res_pos

    # remove trailing all-NaN sessions (backward scan, stop at first non-all-NaN)
    n_session = padata.shape[1]
    trim_from = n_session
    for i_s in range(n_session - 1, -1, -1):
        if np.all(np.isnan(padata[:, i_s, :])):
            trim_from = i_s
        else:
            break
    padata = padata[:, :trim_from, :]

    session_ids = np.arange(1, padata.shape[1] + 1)
    return session_ids, padata, mid_list


def pd2sessiondata(
    first_day_dnames,
    nkeys: np.ndarray,
    pd_res: np.ndarray,
    *,
    key_cols: np.ndarray | None = None,
    pcd_colname: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Port of pd2sessiondata.m: convert aPD table data to session-data
    (analogous to trial data). `first_day_dnames` are datanames marking
    each animal's day-1 session (e.g. from get_datanames(cD,'VR_DAY1'));
    `nkeys` is [n_obs, >=2] with columns [mid, sid, ...]; `pd_res` is
    [n_obs, n_feature]. Returns (apd, session_id, mid_list) -- `apd` here
    is the reshaped [n_animal, n_day, n_feature] session array (matches
    real MATLAB's own confusing reuse of the name `apd` for this
    per-session-reshaped output, not a PopulationData).
    """
    nkeys = np.asarray(nkeys, dtype=float)
    # dict keyed by mid, not a pre-sized array -- MATLAB's start_session(mid)=x
    # silently auto-grows past whatever size the array happened to start at
    # (e.g. a mid from first_day_dnames not present in this call's nkeys at
    # all, as happens when a caller pre-filters nkeys to a subset of
    # animals); NumPy has no equivalent, so this mirrors the same
    # dict-instead-of-fixed-array fix used elsewhere in this port (see
    # protocol_specific/DARamping/get_training_days.py).
    start_session: dict[int, float] = {}

    if not first_day_dnames:
        mids = np.unique(nkeys[~np.isnan(nkeys[:, 0]), 0])
        for mid in mids:
            start_session[int(mid)] = 1
    else:
        for dname in first_day_dnames:
            uk = str2unitkey5([dname])[0]
            start_session[int(uk[0])] = uk[1]

    print(f"get start session info of {len(start_session)} animals")

    session_id, apd, mid_list = pd2per_animal_sb_session(
        nkeys, pd_res, None, start_session, key_cols=key_cols, pcd_colname=pcd_colname
    )
    return apd, session_id, mid_list
