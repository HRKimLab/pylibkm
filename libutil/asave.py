# Port of libkm/libutil/asave.m: save one or more named values into a
# .mat file, appending to (not overwriting) anything already saved
# there. Real MATLAB's asave(fpath, 'var1', 'var2', ...) captures each
# named variable straight out of the CALLER's workspace via
# evalin('caller', ...) -- Python has no clean, idiomatic equivalent of
# that (no stable way to look up a caller-frame local by name string), so
# this port takes the values directly as keyword arguments instead:
# `asave(fpath, var1=var1, var2=var2)` rather than MATLAB's
# `asave(fpath, 'var1', 'var2')`.
#
# Same read-modify-write approach as libtimeseries/psth_io.py's
# save_psth (which already reimplements this exact -append semantics for
# one specific case, psth structs) -- see that module's own docstring for
# why read-modify-write, not scipy.io.savemat's unrelated `appendmat` flag
# (that only controls whether '.mat' gets appended to the filename).
from __future__ import annotations

from pathlib import Path

from scipy.io import loadmat, savemat


def asave(fpath, **named_values) -> None:
    """Port of asave.m. Writes/appends `named_values` into the .mat file
    at `fpath`, preserving any other variables already saved there.

    asave(fpath, dt_loc_on=dt_loc_on) -- matches a literally-ported
    MATLAB call site's `asave(fpath, 'dt_loc_on')`, just passing the
    value directly instead of its name as a string (see module
    docstring).
    """
    if not named_values:
        raise ValueError("asave: no named values given to save")

    fpath = Path(fpath)
    fpath.parent.mkdir(parents=True, exist_ok=True)

    existing = {}
    if fpath.exists():
        existing = {k: v for k, v in loadmat(str(fpath)).items() if not k.startswith("__")}

    existing.update(named_values)
    # MATLAB's default save() compresses -- see save_psth's own note on
    # this same point (uncompressed re-saves silently balloon file size
    # over repeated appends).
    savemat(str(fpath), existing, do_compression=True)
