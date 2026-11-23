"""MATLAB-parity tests for ts2trials, ts2feature, stream2cell, stream2rate_md.

`ref_rate_round4.mat` was made in real MATLAB (Z:\\km_lab\\libkm, read-only):

    rng(11); ev = sort(rand(200,1)*100000);
    st = (0:9)'*10000 + 500; fn = st + 4000; st(3) = NaN; fn(3) = NaN;
    [tsA,nA] = ts2trials(ev, st, fn, true, 3);  [tsB,nB] = ts2trials(ev, st, fn, true, -2);
    [tsE,nE] = ts2trials([], st, fn, true, 2);
    trig = st + 1000; trig(3) = 5000; stv = trig - 500; env = trig + 1500;
    fLat = ts2feature(ev, trig, -500, 1500, 'latency');
    fNb  = ts2feature(ev, trig, stv, env, 'latency_nb');
    stream = randn(5000,1); on = [10;100;NaN;4990;1200]; off = [20;150;30;5010;1203];
    c2 = stream2cell(stream, on, off, @(x) {sum(x)}); cf = cell2mat(c2);
    S = randn(3000,4); S(5,2) = NaN;
    onm = [0.5;100;NaN;1490;333.25;2]; offm = [10;250.25;50;1510;600;2.24];
    rMD = stream2rateMD(S, onm, offm, [], 2000);
    rMDmed = stream2rateMD(S, onm, offm, @median, 2000);

stream2cell's *default* func (`@mat2cell` with one argument) errors in
current MATLAB ("Not enough input arguments"), so only a custom func has a
reference; the Python default returns the segment itself (the evident intent).
"""
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from libtimeseries.rate import stream2cell, stream2rate_md, ts2feature, ts2trials

FIX = Path(__file__).parent.parent / "fixtures" / "ref_rate_round4.mat"


@pytest.fixture(scope="module")
def m():
    return loadmat(FIX)


def _eq(a, b):
    np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float), rtol=1e-12, equal_nan=True)


@pytest.mark.parametrize("sn,ts_key,n_key", [(3, "tsA", "nA"), (-2, "tsB", "nB")])
def test_ts2trials(m, sn, ts_key, n_key):
    ts, n = ts2trials(m["ev"], m["st"], m["fn"], True, sn)
    _eq(ts, m[ts_key])
    _eq(n, m[n_key].ravel())


def test_ts2trials_empty(m):
    ts, n = ts2trials([], m["st"], m["fn"], True, 2)
    _eq(ts, m["tsE"])
    _eq(n, m["nE"])


def test_ts2feature_latency(m):
    _eq(ts2feature(m["ev"], m["trig"], -500, 1500, "latency"), m["fLat"].ravel())


def test_ts2feature_latency_nb(m):
    _eq(ts2feature(m["ev"], m["trig"], m["stv"], m["env"], "latency_nb"), m["fNb"].ravel())


def test_stream2cell(m):
    out = stream2cell(m["stream"], m["on"], m["off"], func=np.sum)
    _eq(out, m["cf"].ravel())
    seg = stream2cell(m["stream"], m["on"], m["off"])
    assert seg[0].size == 11 and np.isnan(seg[2]) and np.isnan(seg[3])


@pytest.mark.parametrize("func,key", [(None, "rMD"), (np.median, "rMDmed")])
def test_stream2rate_md(m, func, key):
    out = stream2rate_md(m["S"], m["onm"], m["offm"], func=func, sampling_rate=2000)
    assert out.shape == m[key].shape
    _eq(out, m[key])
