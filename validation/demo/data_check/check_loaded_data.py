"""Compare the variables each Python demo LOADS with what the MATLAB demo loads.

MATLAB side: validation/demo/matlab_scripts/export_loaded_data.m runs each
demo's own loading lines and saves the variables to data_check/matlab_exports/
(not in git: ~90 MB, regenerate with that script). Python side: the demo
scripts' own loader functions. Writes data_check/<prefix>.json, one row per
variable, which build_pages.py renders on each demo page.

Criteria:
  exact      -- same shape, every element equal (NaN counts as equal to NaN).
  same list  -- same strings in the same order.
  same set   -- same strings, order ignored (stated where the order differs
                only because MATLAB keeps file order and Python sorts).
Run: python validation/demo/data_check/check_loaded_data.py
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from scipy.io import loadmat
from scipy.io.matlab import mat_struct

HERE = Path(__file__).parent
ROOT = HERE.parents[2]
EXPORTS = HERE / "matlab_exports"
sys.path.insert(0, str(ROOT / "demo"))
sys.path.insert(0, str(ROOT))


def _mload(prefix):
    return loadmat(EXPORTS / f"matlab_{prefix}.mat", squeeze_me=True, struct_as_record=False)


def _shape(a):
    if isinstance(a, (list, tuple)):
        return f"{len(a)}"
    a = np.asarray(a)
    return "x".join(str(s) for s in a.shape) if a.shape else "scalar"


def _num(a):
    return np.atleast_1d(np.asarray(a, dtype=float))


def _cmp_exact(m, p):
    """(ok, max_abs_diff, n_diff, note) -- MATLAB row/column vectors and squeezed
    1-element arrays are compared as flat vectors."""
    m, p = _num(m), _num(p)
    if m.shape != p.shape:
        if m.size == p.size and (m.ndim <= 1 or p.ndim <= 1 or 1 in m.shape or 1 in p.shape):
            m, p = m.ravel(), p.ravel()
        else:
            return False, None, None, f"shape differs ({_shape(m)} vs {_shape(p)})"
    nan_m, nan_p = np.isnan(m), np.isnan(p)
    same = (m == p) | (nan_m & nan_p)
    d = np.abs(np.where(nan_m | nan_p, 0, m - p))
    n_diff = int(np.sum(~same))
    return n_diff == 0, float(d.max()) if d.size else 0.0, n_diff, ""


def _strs(v):
    return [str(s) for s in np.atleast_1d(v).ravel()]


class Report:
    def __init__(self, prefix, title):
        self.prefix, self.title, self.rows, self.notes = prefix, title, [], []

    def exact(self, var, m, p, source=""):
        ok, dmax, n_diff, note = _cmp_exact(m, p)
        self.rows.append(dict(var=var, source=source, matlab=_shape(m), python=_shape(p), criterion="exact",
                              max_abs_diff=dmax, n_diff=n_diff, ok=ok, note=note))

    def strings(self, var, m, p, source="", ordered=True):
        m, p = list(m), list(p)
        ok = (m == p) if ordered else (sorted(m) == sorted(p))
        note = "" if ok else f"MATLAB-only {sorted(set(m) - set(p))[:5]}, Python-only {sorted(set(p) - set(m))[:5]}"
        if ok is False and sorted(m) == sorted(p):
            note = "same strings, different order"
        self.rows.append(dict(var=var, source=source, matlab=str(len(m)), python=str(len(p)),
                              criterion="same list" if ordered else "same set (order ignored)",
                              max_abs_diff=None, n_diff=None, ok=bool(ok), note=note))

    def psth_family(self, var, m_struct, p_dict, source="", fields=("x", "mean", "sem", "numel", "gname", "gnumel")):
        """One row for the psth names, then one row per field pooled over psths."""
        m_names = _strs(m_struct.names__)
        self.strings(f"{var}: psth names", m_names, list(p_dict), source, ordered=False)
        common = [n for n in m_names if n in p_dict]
        for f in list(fields) + ["event"]:
            oks, dmax, n_diff, n_cmp, notes, n_missing = [], 0.0, 0, 0, [], 0
            for n in common:
                mp, pp = getattr(m_struct, n), p_dict[n]
                if f == "event":
                    if not hasattr(mp, "event"):
                        continue
                    if pp.event is None:
                        n_missing += 1
                        continue
                    m_names_ev = _strs(mp.event_names)
                    pev = pp.event or {}
                    if list(pev) != m_names_ev:
                        oks.append(False); notes.append(f"{n}: event columns differ"); continue
                    pv = np.column_stack([pev[c] for c in m_names_ev])
                    mv = np.asarray(mp.event, dtype=float).reshape(pv.shape) if np.size(mp.event) == pv.size else mp.event
                    ok, d, nd, note = _cmp_exact(mv, pv)
                else:
                    if not hasattr(mp, f):
                        continue
                    ok, d, nd, note = _cmp_exact(getattr(mp, f), getattr(pp, f))
                n_cmp += 1
                oks.append(ok)
                if d is not None:
                    dmax = max(dmax, d); n_diff += nd
                if note:
                    notes.append(f"{n}: {note}")
            if f == "event" and n_cmp == 0 and not notes and n_missing:
                self.rows.append(dict(var=f"{var}: .event", source=source, matlab=f"{n_missing} psths",
                                      python="not loaded", criterion="--", max_abs_diff=None, n_diff=None, ok=None,
                                      note="MATLAB table, unreadable by scipy, and this demo has no sidecar export; "
                                           "the demo does not use events"))
                continue
            if n_cmp == 0 and not notes:
                continue
            self.rows.append(dict(var=f"{var}: .{f}", source=source, matlab=f"{n_cmp} psths", python=f"{n_cmp} psths",
                                  criterion="exact, every psth", max_abs_diff=dmax, n_diff=n_diff, ok=all(oks),
                                  note="; ".join(notes[:3])))

    def save(self):
        out = dict(prefix=self.prefix, title=self.title, rows=self.rows, notes=self.notes,
                   n_ok=sum(r["ok"] is True for r in self.rows), n=sum(r["ok"] is not None for r in self.rows),
                   n_skipped=sum(r["ok"] is None for r in self.rows))
        (HERE / f"{self.prefix}.json").write_text(json.dumps(out, indent=1))
        print(f"{self.prefix}: {out['n_ok']}/{out['n']} variables match, {out['n_skipped']} not loaded")
        for r in self.rows:
            if r["ok"] is False:
                print("   MISMATCH", r["var"], r["note"])


def _quiet(fn, *a, **k):
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        return fn(*a, **k)


def check_bt():
    import demo_population_analysis_framework as demo
    from libbigtable.population_data import transfer_beh_to_neurons

    m = _mload("bt")
    r = Report("bt", "demo_population_analysis_framework")
    pop = _quiet(demo.main_load_population_data)
    src = "exp_params.dat, beh.dat, fr_norm.dat (10 mice)"
    r.exact("aPD after LoadPopulationData5Key", m["aPD_load"], pop.apd, src)
    r.strings("pcd_colname (column names)", _strs(m["pcd_colname"]), list(pop.colname), src)
    # MATLAB demo lines 96-107: drop all-NaN rows, then transfer_beh_to_neurons
    keep = ~np.all(np.isnan(pop.apd[:, 5:]), axis=1)
    import dataclasses
    pop2 = dataclasses.replace(pop, apd=pop.apd[keep])
    r.exact("aPD after dropping all-NaN rows (lines 96-99)", m["aPD_elim"], pop2.apd, "Python: same step applied here")
    b_beh = (pop2.apd[:, 3] == -1) & (pop2.apd[:, 4] == -1)
    pop3 = _quiet(transfer_beh_to_neurons, pop2, b_beh)
    r.exact("aPD after transfer_beh_to_neurons (line 107)", m["aPD_transfer"], pop3.apd, "Python: same step applied here")
    r.save()


def check_tc():
    import demo_timecourse_data_analysis as demo
    from libbigtable.tabular_dataset import get_datanames, load_tabular_dataset_info

    m = _mload("tc")
    r = Report("tc", "demo_timecourse_data_analysis")
    ms_time, lick, speed, da, expcond, position, event = demo.load_session()
    src = "sample_session.mat"
    for name, v in (("ms_time", ms_time), ("lick", lick), ("speed", speed), ("DAsensor", da),
                    ("expcond", expcond), ("position", position)):
        r.exact(name, m[f"ss_{name}"], v, src)
    names = _strs(m["ss_event_names"])
    r.strings("event: column names", names, list(event), src + " (event table; Python reads the sidecar export)")
    r.exact("event: values", m["ss_event"], np.column_stack([event[c] for c in names]), src + " (sidecar)")

    gc = _quiet(demo.load_gcamp_population)
    r.psth_family("GCaMP_TrialOn", m["gcamp"], gc, "GCaMP_TrialOn.mat (+ event sidecar)")

    grid = _quiet(load_tabular_dataset_info, demo.DATASET_TSV)
    mc = m["tab_cD"]
    def _cell(x):  # MATLAB empty cell -> ''
        return "" if isinstance(x, np.ndarray) and x.size == 0 else str(x)

    m_grid = [[_cell(x) for x in row] for row in np.atleast_2d(mc)]
    p_grid = [[str(x) for x in row] for row in grid]
    r.strings("tabular dataset cells (cD, row by row)", ["\t".join(x) for x in m_grid], ["\t".join(x) for x in p_grid],
              "example_dataset_table2 - sheet1.tsv")
    for tag in ("VR_LASTDAY", "VR_ONE_TP2", "VR_SPD2"):
        r.strings(f"get_datanames '{tag}'", _strs(m[f"dn_{tag}"]), list(_quiet(get_datanames, grid, tag)[0]),
                  "tabular dataset")

    lo = _quiet(demo.load_pop_neuron_loconv)
    r.psth_family("pop_neuron_LocOnV", m["loconv"], lo, "pop_neuron_LocOnV.mat (+ event sidecar)")
    _probe(r, m, demo.PROBE_RECORDING)
    r.save()


def _probe(r, m, fpath):
    dp = loadmat(str(fpath), squeeze_me=True)
    src = "probe_recording_sample.mat"
    c_spikes = [np.atleast_1d(np.asarray(c, dtype=float)).ravel() for c in dp["cSpikes"]]
    m_sp = [np.atleast_1d(np.asarray(c, dtype=float)).ravel() for c in np.atleast_1d(m["pr_cSpikes"])]
    ok = len(m_sp) == len(c_spikes) and all(_cmp_exact(a, b)[0] for a, b in zip(m_sp, c_spikes))
    r.rows.append(dict(var="cSpikes (spike times per unit)", source=src, matlab=f"{len(m_sp)} units",
                       python=f"{len(c_spikes)} units", criterion="exact, every unit", max_abs_diff=0.0 if ok else None,
                       n_diff=0 if ok else None, ok=bool(ok), note=""))
    r.exact("trial_start", m["pr_trial_start"], np.asarray(dp["trial_start"], dtype=float), src)
    r.exact("rew_on", m["pr_rew_on"], np.asarray(dp["rew_on"], dtype=float), src)


def check_ss():
    import demo_analyse_state_space as demo

    m = _mload("ss")
    r = Report("ss", "demo_analyse_state_space")
    cpsth = _quiet(demo.main_load_data)
    for (mp, ph) in [(0, 0), (0, 180), (2, 0), (2, 180)]:
        r.psth_family(f"MP{mp} phase{ph}", m[f"mp{mp}_ph{ph}"], cpsth[(mp, ph)],
                      f"MotionParallaxFix_t{mp}_psth_phase{ph}_w80.mat (2 subjects, after the n_grp/unq_grp filter)",
                      fields=("x", "mean", "sem", "numel", "gname"))
    _probe(r, m, demo.PROBE_RECORDING_FPATH)
    r.save()


def check_ff():
    import demo_photometry_preprocessing as demo

    m = _mload("ff")
    r = Report("ff", "demo_photometry_preprocessing")
    d = loadmat(demo.EX)
    for k in ("rawG", "rawR"):
        r.exact(k, m[k], d[k], "example_photometry_signal.mat")
    r.save()


def check_pf():
    import demo_population_functions as demo

    m = _mload("pf")
    r = Report("pf", "demo_population_functions")
    d = loadmat(demo.FIXTURE, squeeze_me=True)
    r.notes.append("The MATLAB demo draws unseeded random data; both sides use the same seeded (rng(0)) inputs saved "
                   "by MATLAB in tests/fixtures/ref_population_synthetic_input.mat, so this check is a formality.")
    for k in sorted(x for x in m if not x.startswith("__")):
        r.exact(k, m[k], d[k], "ref_population_synthetic_input.mat")
    r.save()


if __name__ == "__main__":
    which = sys.argv[1:] or ["bt", "tc", "ss", "ff", "pf"]
    for w in which:
        globals()[f"check_{w}"]()
