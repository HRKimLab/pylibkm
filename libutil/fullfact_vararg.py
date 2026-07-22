# Port of libkm/libutil/fullfact_vararg.m -- the one real, newly-surfaced
# caller from the DARamping population script (protocol_specific/DARamping/
# pop_DA_GCaMP_ramping.py). See CLAUDE.md's libutil scope note: the rest of
# libutil was surveyed and needed no new module, but this function now has
# a genuine real caller.
from __future__ import annotations

import itertools

import numpy as np


def fullfact_vararg(*args) -> np.ndarray:
    """Port of fullfact_vararg.m: full factorial (Cartesian product) of the
    given 1D arrays, one output column per argument.

    MATLAB's `fullfact` varies the *first* argument fastest (confirmed
    empirically via the MATLAB MCP tool: fullfact_vararg([10 20],[1 2 3])
    gives rows [10 1;20 1;10 2;20 2;10 3;20 3]) -- the opposite of
    itertools.product's default (which varies the *last* argument
    fastest), so the args are reversed going in and the columns reversed
    coming back out.
    """
    cols = [np.atleast_1d(np.asarray(a, dtype=float)) for a in args]
    combos = list(itertools.product(*reversed(cols)))
    return np.array(combos)[:, ::-1]
