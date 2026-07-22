# Port of Z:\km_lab\km_internal\protocol_specific\DARamping\GET_TRAINING_DAYS.m.
# Protocol-specific (not general libkm library code), so it lives here
# rather than in the pylibkm package -- see CLAUDE.md.
from __future__ import annotations

import numpy as np

from libbigtable.population_data import PopulationData
from libbigtable.tabular_dataset import get_datanames
from libtimeseries.population import str2unitkey5


def get_training_days(
    pop: PopulationData,
    tb: list[list[str]],
    b_vr: np.ndarray,
    b_bm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Port of GET_TRAINING_DAYS.m: per-row training-day number counted
    from each subject's first (VR_DAY1/BM_DAY1) and last (VR_LASTDAY/
    BM_LASTDAY) registered training session.

    Returns (d_vr_tr_start, d_vr_tr_end, d_bm_tr_start, d_bm_tr_end),
    each `[n_row]` arrays (NaN where the row isn't a VR/BM row, or its
    subject has no registered start/end session).
    """
    apd = pop.apd
    n_row = apd.shape[0]
    d_vr_start = np.full(n_row, np.nan)
    d_vr_end = np.full(n_row, np.nan)
    d_bm_start = np.full(n_row, np.nan)
    d_bm_end = np.full(n_row, np.nan)

    def _nkeys(tag: str) -> np.ndarray:
        names, _mids, _sids = get_datanames(tb, tag)
        return str2unitkey5(names) if names else np.zeros((0, 5))

    vr_nkey_d1 = _nkeys("VR_DAY1")
    vr_nkey_dl = _nkeys("VR_LASTDAY")
    bm_nkey_d1 = _nkeys("BM_DAY1")
    bm_nkey_dl = _nkeys("BM_LASTDAY")

    # MATLAB's `vr_start_sid(mid) = sid` auto-grows the array if `mid`
    # exceeds its current size (real VR_nkey_D1/etc. mids can exceed
    # max(aPD(:,1)) -- e.g. GFP-control subjects registered in the full
    # tabular dataset but filtered out of aPD by VS_FILT). Plain dicts
    # (mid -> sid) replicate that without needing to know the max mid
    # up front, avoiding a numpy IndexError a fixed-size array would hit.
    vr_start_sid: dict[int, float] = {int(row[0]): row[1] for row in vr_nkey_d1}
    vr_end_sid: dict[int, float] = {int(row[0]): row[1] for row in vr_nkey_dl}
    bm_start_sid: dict[int, float] = {int(row[0]): row[1] for row in bm_nkey_d1}
    bm_end_sid: dict[int, float] = {int(row[0]): row[1] for row in bm_nkey_dl}

    for i_r in range(n_row):
        mid = int(apd[i_r, 0])
        sid = apd[i_r, 1]
        vr_start = vr_start_sid.get(mid, np.nan)
        vr_end = vr_end_sid.get(mid, np.nan)
        bm_start = bm_start_sid.get(mid, np.nan)
        bm_end = bm_end_sid.get(mid, np.nan)
        # NaN comparisons are False in both MATLAB and numpy, so a
        # subject with no registered start/end session is naturally
        # skipped without an explicit isnan guard.
        if b_vr[i_r] and vr_start <= sid:
            d_vr_start[i_r] = sid - vr_start + 1
        if b_vr[i_r] and sid <= vr_end:
            d_vr_end[i_r] = sid - vr_end
        if b_bm[i_r] and bm_start <= sid:
            d_bm_start[i_r] = sid - bm_start + 1
        if b_bm[i_r] and sid <= bm_end:
            d_bm_end[i_r] = sid - bm_end

    return d_vr_start, d_vr_end, d_bm_start, d_bm_end
