"""Ports of libtimeseries/fit_psth.m and km_internal libfit/compute_gof.m."""
import warnings

import numpy as np


def compute_gof(y, pred_y, n_param=np.nan, rsquare_ratio_crit=0.2):
    """Port of compute_gof.m: goodness of fit of predictions to data.

    y : [n]; pred_y : [n] or [n, n_model]. Returns a dict (or a list of
    dicts, one per model) with MATLAB's field names: n, n_valid, n_param,
    dfe, sse, ssr, sst, rsquare (1 - sse/sst), rsquare2 (ssr/sst),
    rsquare_ratio, adjrsquare, mse, rmse, AIC, BIC, p_rsquare,
    shuffled_rsquares, ss_ratio (= rsquare2), ss_ratio2 (= rsquare),
    misc1, misc2. NaN pairs are ignored in the sums (MATLAB nansum).
    With the default n_param=NaN, dfe/adjrsquare/mse/rmse/AIC/BIC are NaN,
    as in MATLAB.
    """
    y = np.asarray(y, dtype=float).ravel()
    pred = np.asarray(pred_y, dtype=float)
    if pred.ndim == 2 and pred.shape[1] > 1:
        return [compute_gof(y, pred[:, i], n_param, rsquare_ratio_crit) for i in range(pred.shape[1])]
    pred = pred.ravel()
    if pred.size != y.size:
        raise ValueError("Y and pred_Y should have same # of rows")
    g = {"n": y.size, "n_valid": int(np.sum(~np.isnan(y) & ~np.isnan(pred))), "n_param": n_param}
    g["dfe"] = g["n"] - n_param
    my = np.nanmean(y)
    g["sse"] = np.nansum((y - pred) ** 2)
    g["ssr"] = np.nansum((pred - my) ** 2)
    g["sst"] = np.nansum((y - my) ** 2)
    g["rsquare"] = 1 - g["sse"] / g["sst"]
    g["rsquare2"] = g["ssr"] / g["sst"]
    g["rsquare_ratio"] = (g["sse"] + g["ssr"]) / g["sst"]
    if abs(g["rsquare_ratio"] - 1) > rsquare_ratio_crit:
        warnings.warn(f"R^2 ratio is {g['rsquare_ratio']:.2f}, sse ({g['sse']:.2f}) + ssr ({g['ssr']:.2f}) "
                      f"~= sst ({g['sst']:.2f})")
    g["adjrsquare"] = 1 - (g["sse"] * (g["n"] - 1)) / (g["sst"] * g["dfe"])
    g["mse"] = g["sse"] / g["dfe"]
    g["rmse"] = np.sqrt(g["mse"])
    g["AIC"] = g["n"] * np.log(g["sse"] / g["n"]) + 2 * n_param
    g["BIC"] = g["n"] * np.log(g["sse"] / g["n"]) + n_param * np.log(g["n"])
    g["p_rsquare"] = np.nan
    g["shuffled_rsquares"] = []
    g["ss_ratio"] = g["rsquare2"]
    g["ss_ratio2"] = g["rsquare"]
    g["misc1"] = g["misc2"] = np.nan
    return g


def fit_psth(y_psth, x_psths: dict, method=("regress",), borders=None, n_input_disp=20, rng=None, plot=True):
    """Port of fit_psth.m: fit y_psth.mean as offset + weighted sum of the
    x_psths' means.

    method : list of 'lsqlin_positive' (offset free, weights >= 0, via
        scipy lsq_linear; MATLAB lsqlin) and/or 'regress' (ordinary least
        squares). 'lasso' raises NotImplementedError: MATLAB itself errors
        right after computing it ('need to be fixed').
    Returns (b [1 + n_x, n_method], gof list from compute_gof).

    With plot=True it draws MATLAB's 3 panels (sample inputs, data vs
    predictions, betas via plot_barpair). The sample of inputs uses numpy's
    RNG, so which inputs are shown differs from MATLAB.
    """
    from scipy.optimize import lsq_linear

    if isinstance(method, str):
        method = [method]
    sizes = {np.size(p.mean) for p in x_psths.values()}
    if len(sizes) != 1:
        raise ValueError("x_psths must all have the same size")
    X = np.vstack([np.asarray(p.mean, dtype=float).ravel() for p in x_psths.values()]).T
    Y = np.asarray(y_psth.mean, dtype=float).ravel()
    A = np.column_stack([np.ones_like(Y), X])

    b = np.zeros((A.shape[1], len(method)))
    for i, m in enumerate(method):
        if m == "lsqlin_positive":
            lb = np.r_[-np.inf, np.zeros(X.shape[1])]
            b[:, i] = lsq_linear(A, Y, bounds=(lb, np.inf), method="bvls", tol=1e-12).x
        elif m == "regress":
            b[:, i] = np.linalg.lstsq(A, Y, rcond=None)[0]
        elif m == "lasso":
            raise NotImplementedError("fit_psth 'lasso' errors in MATLAB too ('need to be fixed')")
        else:
            raise ValueError(f"Unknown fitting method: {m}")
    pred = A @ b
    gof = compute_gof(Y, pred)
    if isinstance(gof, dict):
        gof = [gof]

    if plot:
        import matplotlib.pyplot as plt

        from libpopulation.plotting import plot_barpair

        from .psth_ops import find_closest

        x = np.asarray(y_psth.x).ravel()
        fig, axs = plt.subplots(4, 1, figsize=(6, 9))
        fig.suptitle("Fit psth using psths", fontsize=9)
        Xp, Yp, Pp = X.copy(), Y.copy(), pred.copy()
        if borders is not None and np.size(borders):
            ib, ok = find_closest(borders, x)
            ib = ib[ok].astype(int)
            Xp[ib], Yp[ib], Pp[ib] = np.nan, np.nan, np.nan
        n_disp = min(n_input_disp, X.shape[1])
        pick = np.random.default_rng(rng).choice(X.shape[1], n_disp, replace=False)
        axs[0].plot(x, Xp[:, pick])
        axs[0].set_title(f"X: {n_disp} samples / {X.shape[1]} psths, ndata = {X.shape[0]} (exc. const)", fontsize=8)
        axs[1].plot(x, Yp, label="Data")
        for i, m in enumerate(method):
            axs[1].plot(x, Pp[:, i], label=m)
        axs[1].legend(fontsize=7)
        axs[1].set_title("R^2 = " + " ".join(f"{g['ss_ratio2']:.2f}" for g in gof), fontsize=8)
        for a in axs[:2]:
            a.axvline(0, color="k", linestyle=":", linewidth=0.5)
            for bx in np.atleast_1d(borders if borders is not None else []):
                a.axvline(bx, color="k", linestyle=":", linewidth=0.5)
        bt = b.T.copy()
        bt[:, 0] = np.nan
        plot_barpair(bt, ax=axs[2], show_mc=0)
        axs[2].set_xlabel("Input #")
        axs[2].set_ylabel(r"$\beta$")
        axs[3].axis("off")
    return b, gof
