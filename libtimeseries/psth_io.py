# PSTH persistence -- port of libtimeseries/asave_psth.m (+ libutil/asave.m)
# and libtimeseries/load_psth_fpaths.m. See CLAUDE.md for the .mat-format
# decision (scipy.io, MATLAB's classic format, not '-v7.3'/HDF5) and the
# reliability considerations behind the read-modify-write save design and
# the compressed-integrity-check retry in load_psth.
import re
import warnings
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat
from scipy.io.matlab import mat_struct

from .avggrp import Psth, PsthMD
from .grouping import grp2coloridx
from .colors import get_cmap

# same 4 patterns asave_psth.m checks (MATLAB regexp is an unanchored
# search, not a full match -- mirrored here with re.search, no ^/$)
_UNITNAME_PATTERNS = [
    re.compile(r"m[0-9].*s[0-9].*r[0-9].*"),
    re.compile(r"m[0-9].*s[0-9].*r[0-9].*e[0-9].*u[0-9].*"),
    re.compile(r"m[0-9].*c[0-9].*r[0-9]"),
    re.compile(r"m[0-9].*c[0-9].*"),
]


def _validate_unitname(name: str) -> None:
    if not any(p.search(name) for p in _UNITNAME_PATTERNS):
        raise ValueError(f"unitname is not right: {name}")


def _none_to_empty(x):
    return np.array([]) if x is None else np.asarray(x)


def _empty_to_none(x):
    if x is None:
        return None
    arr = np.asarray(x)
    return None if arr.size == 0 else arr


def _safe_ginfo(v):
    """ginfo is never populated by this port's compute functions (table-based
    grp support is out of scope), so on save there's nothing to write. On
    load, a foreign MATLAB file's ginfo may be a nested struct/table scipy
    can't parse cleanly -- not load-bearing for Psth/PsthMD's numeric core,
    so failures here are downgraded to a warning instead of aborting the load.
    """
    try:
        if v is None:
            return None
        if isinstance(v, np.ndarray) and v.size == 0:
            return None
        return v
    except Exception as e:  # pragma: no cover - defensive, ginfo shape varies
        warnings.warn(f"Could not parse ginfo field, dropping it: {e}")
        return None


def _safe_event(v):
    """psth.event (per-group median event timing, added for the
    plot_mpsths/population round) is a dict of {name: array} when computed
    by this port, but on a *foreign* MATLAB file it's a genuine MCOS
    `table` object -- confirmed empirically (scipy.io.loadmat returns a
    `MatlabOpaque`, not real data; unlike `ginfo`, which loads as a plain
    struct). There is no way to read a MATLAB table via scipy.io at all,
    so this downgrades to a warning + None rather than crashing the load.
    """
    if v is None:
        return None
    if isinstance(v, dict):
        if not v:
            return None
        try:
            return {k: np.atleast_1d(np.asarray(val, dtype=float)) for k, val in v.items()}
        except Exception as e:
            warnings.warn(f"Could not parse event field, dropping it: {e}")
            return None
    warnings.warn(
        "psth.event is a MATLAB table (or otherwise unparseable) and cannot "
        "be read via scipy.io -- leaving Psth.event as None. See CLAUDE.md's "
        "note on MCOS table opacity."
    )
    return None


def psth_to_dict(psth) -> dict:
    """Port of the struct-flattening half of asave_psth.m. Works for both
    Psth and PsthMD (field names match; only PsthMD lacks `p2`, handled via
    getattr). cmap/n_color are Python-only convenience fields not present in
    MATLAB's actual struct (confirmed by re-reading compute_avggrp.m's
    field-assignment block) -- intentionally excluded so saved files match
    what MATLAB itself would produce; dict_to_psth*/reconstructs them from
    gname on load instead of trusting a stored copy.
    """
    return {
        "x": np.asarray(psth.x),
        "mean": np.asarray(psth.mean),
        "sem": np.asarray(psth.sem),
        "std": np.asarray(psth.std),
        "numel": np.asarray(psth.numel),
        "gname": np.asarray(psth.gname),
        "gnumel": np.asarray(psth.gnumel),
        "n_grp": np.asarray(psth.n_grp),
        "rate_rsp": np.asarray(psth.rate_rsp),
        "grp": np.asarray(psth.grp),
        "grpid": np.asarray(psth.grpid),
        "idx_sorted_by_num": np.asarray(psth.idx_sorted_by_num),
        "resample_bin": psth.resample_bin,
        "array_rsp": _none_to_empty(psth.array_rsp),
        "pDiff": _none_to_empty(psth.pDiff),
        "pBaseDiff": _none_to_empty(psth.pBaseDiff),
        "roc": _none_to_empty(psth.roc),
        "p2": _none_to_empty(getattr(psth, "p2", None)),
        "win_len": psth.win_len,
        "event": getattr(psth, "event", None) or {},
    }


def _grpid_or_derive(d: dict) -> np.ndarray:
    """psth.grpid was only added to compute_avggrp.m on 2019-11-03 (per its
    own comment) -- real files saved before that (confirmed against
    Z:\\km_lab\\libkm\\libtimeseries\\GCaMP_TrialOn.mat) have `grp` but not
    `grpid`. Derive it the same way compute_avggrp.m itself does when
    missing, rather than requiring every legacy file to be re-saved.
    """
    if "grpid" in d and d["grpid"] is not None and np.asarray(d["grpid"]).size:
        return np.atleast_1d(d["grpid"]).astype(float)
    return grp2coloridx(np.atleast_1d(d["grp"]).astype(float)).grp_idx


def _row_if_squeezed(v, x):
    """MATLAB's roc is [n_grp, n_time]; loadmat(squeeze_me=True) turns a
    one-group roc into 1-D, which psth_ops would read as a column. Restore
    the row."""
    if v is None:
        return None
    v = np.asarray(v)
    if v.ndim == 1 and v.size == np.size(x) and v.size > 1:
        return v.reshape(1, -1)
    return v


def dict_to_psth(d: dict) -> Psth:
    """Reverse of psth_to_dict, for the non-MD (single-channel) pipeline."""
    n_color = int(np.atleast_1d(d["gname"]).size)
    return Psth(
        x=np.atleast_1d(d["x"]).astype(float),
        mean=np.atleast_2d(d["mean"]).astype(float),
        sem=np.atleast_2d(d["sem"]).astype(float),
        std=np.atleast_2d(d["std"]).astype(float),
        numel=np.atleast_2d(d["numel"]).astype(float),
        gname=np.atleast_1d(d["gname"]),
        gnumel=np.atleast_1d(d["gnumel"]).astype(float),
        n_grp=np.atleast_1d(d["n_grp"]).astype(float),
        rate_rsp=np.atleast_2d(d["rate_rsp"]).astype(float),
        grp=np.atleast_1d(d["grp"]).astype(float),
        grpid=_grpid_or_derive(d),
        cmap=get_cmap(n_color),
        n_color=n_color,
        idx_sorted_by_num=np.atleast_1d(d["idx_sorted_by_num"]).astype(int),
        resample_bin=int(d.get("resample_bin", 10)),
        array_rsp=_empty_to_none(d.get("array_rsp")),
        pDiff=_empty_to_none(d.get("pDiff")),
        pBaseDiff=_empty_to_none(d.get("pBaseDiff")),
        roc=_row_if_squeezed(_empty_to_none(d.get("roc")), d["x"]),
        p2=_empty_to_none(d.get("p2")),
        win_len=float(d.get("win_len", float("nan"))),
        ginfo=_safe_ginfo(d.get("ginfo")),
        event=_safe_event(d.get("event")),
    )


def dict_to_psth_md(d: dict) -> PsthMD:
    """Reverse of psth_to_dict, for the MD (multi-neuron) pipeline."""
    n_color = int(np.atleast_1d(d["gname"]).size)
    return PsthMD(
        x=np.asarray(d["x"], dtype=float).ravel(),
        mean=np.asarray(d["mean"], dtype=float),
        sem=np.asarray(d["sem"], dtype=float),
        std=np.asarray(d["std"], dtype=float),
        numel=np.asarray(d["numel"], dtype=float),
        gname=np.atleast_1d(d["gname"]),
        gnumel=np.atleast_1d(d["gnumel"]).astype(float),
        n_grp=np.atleast_1d(d["n_grp"]).astype(float),
        rate_rsp=np.asarray(d["rate_rsp"], dtype=float),
        grp=np.asarray(d["grp"], dtype=float),
        grpid=_grpid_or_derive(d),
        cmap=get_cmap(n_color),
        n_color=n_color,
        idx_sorted_by_num=np.atleast_1d(d["idx_sorted_by_num"]).astype(int),
        resample_bin=int(d.get("resample_bin", 10)),
        array_rsp=_empty_to_none(d.get("array_rsp")),
        ginfo=_safe_ginfo(d.get("ginfo")),
        win_len=float(d.get("win_len", float("nan"))),
        pDiff=_empty_to_none(d.get("pDiff")),
        pBaseDiff=_empty_to_none(d.get("pBaseDiff")),
        roc=_empty_to_none(d.get("roc")),
    )


def _mat_struct_to_dict(obj):
    """Recursively unwrap scipy's mat_struct (loaded with struct_as_record=False)
    back into plain dicts/arrays that savemat can re-serialize -- mat_struct
    objects themselves aren't accepted by savemat, so a read-modify-write
    save must convert whatever it loaded before merging and writing it back.
    """
    if isinstance(obj, mat_struct):
        return {f: _mat_struct_to_dict(getattr(obj, f)) for f in obj._fieldnames}
    if isinstance(obj, np.ndarray) and obj.dtype == object:
        return np.array([_mat_struct_to_dict(x) for x in obj.ravel()], dtype=object).reshape(obj.shape)
    return obj


def _loadmat_defensive(fpath: str) -> dict:
    """loadmat with a fallback retry for scipy's strict compressed-length
    (zlib CRC) check, which can reject real-world MATLAB files that MATLAB's
    own more lenient reader still opens -- notably files that have been
    repeatedly patched via save(...,'-append'). Only retries when the
    failure looks like that specific check; anything else (e.g. file not
    found) raises immediately.
    """
    try:
        return loadmat(fpath, struct_as_record=False, squeeze_me=True)
    except Exception as e:
        if "compress" not in str(e).lower():
            raise
        try:
            raw = loadmat(fpath, struct_as_record=False, squeeze_me=True, verify_compressed_data_integrity=False)
        except Exception:
            raise e from None
        warnings.warn(
            f"{fpath}: strict-mode load failed ({e}); recovered with "
            "verify_compressed_data_integrity=False. This file may be "
            "showing early corruption symptoms from repeated in-place "
            "saves -- consider re-saving it fresh."
        )
        return raw


def load_psth(fpath) -> dict:
    """Python equivalent of MATLAB's plain `d = load(fpath)` as used by
    load_psth_fpaths.m: returns every top-level variable in the .mat file
    that looks like a psth (has both 'x' and 'mean' fields, matching
    load_psth_fpaths.m's litmus test `isfield(x,'x') && isfield(x,'mean')`),
    as {name: dict-of-fields}. Convert with dict_to_psth/dict_to_psth_md.
    """
    raw = _loadmat_defensive(str(fpath))
    out = {}
    for key, value in raw.items():
        if key.startswith("__"):
            continue
        d = _mat_struct_to_dict(value)
        if isinstance(d, dict) and "x" in d and "mean" in d:
            out[key] = d
    return out


def load_psth_fpaths(fpaths) -> dict:
    """Port of load_psth_fpaths.m: load and combine psths from a list of
    file paths. Filter/verbose machinery is dropped -- filtering depends on
    filter_psth.m, not yet ported."""
    combined = {}
    for fpath in fpaths:
        if not Path(fpath).exists():
            continue
        for name, d in load_psth(fpath).items():
            if name in combined:
                warnings.warn(f"Redundant psth found ({name}). psth will be overwritten")
            combined[name] = d
    return combined


def load_psth_files(filename: str, mids, analysis_root, *filters, verbose: bool = True):
    """Port of load_psth_files.m: load `<analysis_root>/<mid>/<filename>` for
    each subject, apply psth filters per file (filter_psth), and combine.

    `analysis_root` is required (MATLAB's global ANALYSIS_ROOT fallback is
    lab-network config, not ported). Root and subject id are joined with a
    path separator, so a root without a trailing backslash works (MATLAB's
    doesn't; open item 3). Returns (comb, mid_list, c_missing, c_inv_psth);
    mid_list/c_inv_psth are always empty as in MATLAB; c_missing lists
    dataname filters that matched nothing.
    """
    from .psth_ops import combine_psths

    comb, _m, _c, _inv = combine_psths(filename, mids, analysis_root, *filters)
    dnames = [f for f in filters if isinstance(f, (list, tuple)) and all(isinstance(s, str) for s in f)]
    fn = Path(filename).stem
    n_mid = len(np.atleast_1d(mids))
    c_missing = []
    if dnames:
        c_missing = sorted(set(dnames[-1]) - set(comb))
        if verbose:
            print(f"combined psths ({fn}) from {n_mid} Subjects, filters ({len(dnames[-1])}), total {len(comb)} psths")
            if c_missing:
                print("missing psths: " + " ".join(c_missing))
    elif verbose:
        print(f"combined psths ({fn}) from {n_mid} Subjects, total {len(comb)} psths")
    return comb, [], c_missing, []


def load_all_psths(datanames, fname: str, repo_roots: dict[str, str]) -> dict:
    """Port of load_all_psths.m: load specific psths referred to by
    'repo_dataname' strings (e.g. 'HyungGoo2_m213s47r1'), for datasets
    that span multiple lab repos. Unlike load_psth_fpaths/load_psth_files,
    `datanames` are NOT filters -- each entry pins down exactly which
    file+pattern to search, since a single analysis can combine sessions
    from physically different repo roots.

    `repo_roots` replaces real MATLAB's ambient `EXP_ROOT` containers.Map
    lookup (lab-network path-resolution infrastructure, not portable --
    same category as EXP_ROOT/VirMEn_Def elsewhere in this port): pass
    the repo name -> analysis-root-directory mapping explicitly, e.g.
    {'HyungGoo2': r'Z:\...\HyungGoo2\Analysis\', 'Aleeza': r'Z:\...\Aleeza\Analysis\'}.

    Matches real MATLAB's per-name regex membership test (`regexp(cF,
    dname)`, an unanchored *search*, not a full match) rather than exact
    string equality, and its "load only if the file path differs from
    the previous load" caching (real files can hold many datanames, so
    consecutive same-file entries in `datanames` avoid redundant reads).
    """
    out: dict = {}
    prev_fpath = None
    prev_loaded: dict = {}
    for repo_dname in datanames:
        if "_" not in repo_dname:
            warnings.warn(f"Cannot process repo_dname {repo_dname}")
            continue
        repo, dname = repo_dname.split("_", 1)
        if not repo or not dname:
            warnings.warn(f"Cannot process repo_dname {repo_dname}")
            continue
        if repo not in repo_roots:
            raise ValueError(f"{repo} is not a valid repo id (not in repo_roots)")

        from .population import str2unitkey5

        mid = int(str2unitkey5([dname])[0, 0])
        fpath = str(Path(repo_roots[repo]) / str(mid) / fname)

        if fpath != prev_fpath:
            if not Path(fpath).exists():
                continue
            prev_loaded = load_psth(fpath)
            prev_fpath = fpath

        matched = [name for name in prev_loaded if re.search(dname, name)]
        for name in matched:
            if name in out:
                raise ValueError(f"{name} already exists in the combined psths")
            out[name] = prev_loaded[name]
    return out


def save_psth(fpath, psth, name: str, *, save_raw: bool = False) -> None:
    """Port of asave_psth.m. Saves `psth` (Psth or PsthMD) under variable
    name `name` into `fpath`, preserving any other psths already saved
    there (asave_psth.m's -append semantics) via a full read-modify-write
    rather than MATLAB's in-place patch -- see CLAUDE.md's reliability
    notes on why that's the safer choice, not just a scipy limitation
    (scipy.io.savemat has no append-a-variable capability at all: its
    `appendmat` parameter only controls whether the .mat extension gets
    appended to the filename, unrelated to MATLAB's `-append`).
    """
    _validate_unitname(name)

    d = psth_to_dict(psth)
    d["name"] = name
    # array_rsp is always dropped ("will be deprecated" per asave_psth.m);
    # rate_rsp (trial-to-trial data) only kept if save_raw.
    d["array_rsp"] = np.array([])
    if not save_raw:
        d["rate_rsp"] = np.array([])

    fpath = Path(fpath)
    existing = {}
    if fpath.exists():
        raw = _loadmat_defensive(str(fpath))
        existing = {k: _mat_struct_to_dict(v) for k, v in raw.items() if not k.startswith("__")}

    existing[name] = d
    # MATLAB's default save() compresses (confirmed empirically: re-saving
    # a real lab .mat file uncompressed nearly doubled its size vs. the
    # original). Without this, every read-modify-write save would silently
    # bloat the file over repeated appends -- reproducing, via a different
    # mechanism, exactly the kind of file growth this design exists to avoid.
    savemat(str(fpath), existing, do_compression=True)


def append_psth(*args, **kwargs):
    """Port stub of append_psth.m. WON'T PORT (HRK, 2026-12-14): wrapper of the
    legacy key-based save_psth.m. Always raises NotImplementedError; use save_psth."""
    raise NotImplementedError("append_psth: legacy save format not implemented -- HRK decided not to "
                              "port it (2026-12-14). Use psth_io.save_psth instead.")
