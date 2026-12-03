## ADAPTED FROM https://github.com/ZachHoppinen/uavsar-coherence/
"""
Temporal coherence decay model, gamma(t) = gamma_inf + (gamma_0 - gamma_inf) * exp(-t / tau), fit per pixel, and snow
versions of it that multiply by a snow decorrelation factor. Two snow models are available (``SNOW_MODELS``):

    'julia'  factor(swe, theta; k, s0, p)       swe = change in SWE of the pair (mm), theta = local incidence (deg)
    'zach'   factor(std_swe, mean_swe, std_theta, mean_theta)    no free parameters; SWE in mm, angles in degrees

SWE is always in mm and angles are always passed in DEGREES; the models convert to radians themselves. Pairs where a
SWE input is negative (net melt) are not used in the fit.

Changes from the original: gamma_0 is tunable (fixed at 1 by default; pass ``gamma_0=None`` to fit it), gamma_inf is
fit by default (pass a number to fix it), the bounds of gamma_inf and tau are separate, a pixel is fit on its valid
(non-NaN) pairs only, and the goodness of fit (NSE, KGE and Pearson r) is returned (the parameter errors are
optional, see ``METRICS``).
"""
import numpy as np
from scipy.optimize import curve_fit

# Starting values for the parameters that are fit (tau's starting value is a function argument).
GAMMA_0_GUESS = 0.9
GAMMA_INF_GUESS = 0.3

# Parameters of the 'julia' snow model: the value used when fixed (and the start value when fit; same as the
# decorrelation_snow_model_julia defaults), and the bounds used when fit. k and s0 divide swe so they must stay > 0;
# their units follow the units of swe (mm).
SNOW_DEFAULTS = {'k': 100, 's0': 5, 'p': 5}
SNOW_BOUNDS = {'k': (1, 1e3), 's0': (0.1, 50), 'p': (0, 20)}

# NISAR L-band wavelength in mm (~24 cm), so that the 'zach' phase term is in the same units as swe.
WAVELENGTH_MM = 240.0


def decorrelation_temporal_model(t, gamma_0, gamma_inf, tau):
    """Coherence after a time difference ``t`` (same units as ``tau``), decaying from ``gamma_0`` to ``gamma_inf``."""
    return gamma_inf + (gamma_0 - gamma_inf) * np.exp(-t / tau)


def decorrelation_snow_model_julia(swe, theta, k=100, s0=5, p=5):
    """
    Snow factor in [0, 1]: exp(-swe / k) * cos(theta / 2) ** (p * (1 - exp(-swe / s0))).

    swe : change in snow water equivalent of the pair, mm (must be >= 0; a negative value gives a factor above 1)
    theta : local incidence angle, DEGREES
    """
    a = np.cos(np.deg2rad(theta) / 2.0)
    w = 1.0 - np.exp(-swe / s0)
    s = np.exp(-swe / k)  # exponential
    return s * (a ** (p * w))


def decorrelation_snow_model_zach(std_swe, mean_swe, std_theta, mean_theta):
    """
    Snow factor in [0, 1] from the sub-pixel variability of the snow and of the incidence angle (no free parameters).

    std_swe, mean_swe : std and mean of the change in SWE of the pair within the pixel, mm
    std_theta, mean_theta : std and mean of the local incidence angle within the pixel, DEGREES (converted to radians
        here, because the (1.59 + theta ** 2.5) term needs radians)
    """
    theta = np.deg2rad(mean_theta)
    f = (1.59 + theta ** (5 / 2)) ** 2  # only this bracket is squared
    k_phase = 2 * np.pi / WAVELENGTH_MM
    s1 = np.exp(-0.5 * k_phase * std_swe * f)
    s2 = np.exp(-0.5 * k_phase * np.deg2rad(std_theta) * mean_swe * f)
    return s1 * s2


# Registry of the snow models. ``covariates`` maps each input of ``func`` to 'pair' (one value per pair and pixel,
# shape (n_pairs, ny, nx)) or 'static' (one value per pixel, shape (ny, nx)); ``params`` are the fittable parameters
# (keys of SNOW_DEFAULTS); ``nonneg`` are the inputs where a negative value means the pair is left out of the fit.
SNOW_MODELS = {
    'julia': {'func': decorrelation_snow_model_julia, 'covariates': {'swe': 'pair', 'theta': 'static'},
              'params': ('k', 's0', 'p'), 'nonneg': ('swe',)},
    'zach': {'func': decorrelation_snow_model_zach,
             'covariates': {'std_swe': 'pair', 'mean_swe': 'pair', 'std_theta': 'static', 'mean_theta': 'static'},
             'params': (), 'nonneg': ('std_swe', 'mean_swe', 'std_theta')},
}
MODELS = ('temporal', *SNOW_MODELS)


def _spec(model):
    """The ``SNOW_MODELS`` entry of ``model``, with a readable error for an unknown name."""
    if model not in SNOW_MODELS:
        raise ValueError(f'unknown snow model {model!r}; choose from {tuple(SNOW_MODELS)}')
    return SNOW_MODELS[model]


def decorrelation_temporal_model_snow(t, covariates, gamma_0, gamma_inf, tau, model='julia', **snow_params):
    """
    The decay model times the snow factor of ``model``.

    covariates : {name: value} with exactly the inputs the model needs (``SNOW_MODELS[model]['covariates']``),
        e.g. {'swe': .., 'theta': ..} for 'julia'
    snow_params : the model's parameters (``k``, ``s0``, ``p`` for 'julia'; none for 'zach')
    """
    spec = _spec(model)
    missing = set(spec['covariates']) - set(covariates)
    if missing:
        raise ValueError(f"model {model!r} needs covariates {sorted(spec['covariates'])}; missing {sorted(missing)}")
    snow = spec['func'](**{n: covariates[n] for n in spec['covariates']}, **snow_params)
    return decorrelation_temporal_model(t, gamma_0, gamma_inf, tau) * snow


# ---------------------------------------------------------------------------------------------------------------
# Goodness of fit. ``y`` is the observation and ``y_hat`` the model; all return a float, NaN if undefined.
# ---------------------------------------------------------------------------------------------------------------

def nse(y, y_hat):
    """Nash-Sutcliffe efficiency, 1 - SS_res / SS_tot (1 = perfect, 0 = no better than the mean of ``y``).
    NaN if ``y`` is constant (SS_tot is 0)."""
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    if ss_tot == 0:
        return np.nan
    return float(1 - np.sum((y - y_hat) ** 2) / ss_tot)


def pearson_r(y, y_hat):
    """Pearson correlation between ``y`` and ``y_hat``. NaN if either is constant."""
    dy, dh = y - np.mean(y), y_hat - np.mean(y_hat)
    denom = np.sqrt(np.sum(dy ** 2) * np.sum(dh ** 2))
    if denom == 0:
        return np.nan
    return float(np.sum(dy * dh) / denom)


def kge(y, y_hat):
    """
    Kling-Gupta efficiency (Gupta et al., 2009), 1 - sqrt((r - 1)^2 + (alpha - 1)^2 + (beta - 1)^2), with r the
    Pearson correlation, alpha = std(y_hat) / std(y) and beta = mean(y_hat) / mean(y). 1 is perfect.
    NaN if ``y`` is constant or has a zero mean, or ``y_hat`` is constant (r is undefined).
    """
    r = pearson_r(y, y_hat)
    mean_y, std_y = np.mean(y), np.std(y)
    if np.isnan(r) or std_y == 0 or mean_y == 0:
        return np.nan
    alpha = np.std(y_hat) / std_y
    beta = np.mean(y_hat) / mean_y
    return float(1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))


def fit_metrics(y, y_hat):
    """``{'nse', 'kge', 'pearson_r'}`` of a fit."""
    return {'nse': nse(y, y_hat), 'kge': kge(y, y_hat), 'pearson_r': pearson_r(y, y_hat)}


# ---------------------------------------------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------------------------------------------

def _fit(model, t, y, fixed, guesses, bounds, xtol, ftol):
    """
    Fit ``model(t, **params)`` to ``y`` with ``curve_fit``, varying only the parameters named in ``guesses``.

    model : function (t, **params), for example a partial of the decay model with swe and inc already bound
    fixed : {name: value} of parameters held constant
    guesses : {name: start value} of the parameters to fit (order = order of the fit)
    bounds : {name: (lo, hi)} for every fitted parameter

    Returns ``(values, errors, y_hat)``: dicts over all parameters (fixed ones have NaN error), and the fitted curve.
    Raises (RuntimeError, ValueError) if the fit fails, as curve_fit does.
    """
    free = list(guesses)

    def f(t, *p):
        return model(t, **fixed, **dict(zip(free, p)))

    popt, pcov = curve_fit(f, t, y, p0=[guesses[k] for k in free],
                           bounds=([bounds[k][0] for k in free], [bounds[k][1] for k in free]),
                           ftol=ftol, xtol=xtol)
    perr = np.sqrt(np.diag(pcov))
    values = {**{k: float(v) for k, v in fixed.items()}, **dict(zip(free, map(float, popt)))}
    errors = {**{k: np.nan for k in fixed}, **dict(zip(free, map(float, perr)))}
    return values, errors, f(t, *popt)


def _free_and_fixed(gamma_0, gamma_inf, tau_guess, tau_bounds, snow_params=None, snow_bounds=None):
    """
    Split the parameters into fitted (value None) and fixed (a number); tau is always fitted.

    snow_params : {'k': .., 's0': .., 'p': ..} to include the snow parameters, else None (decay model only)
    snow_bounds : {name: (lo, hi)} used for the snow parameters that are fitted
    Returns ``(fixed, guesses, bounds)``. A fitted snow parameter starts at its ``SNOW_DEFAULTS`` value.
    """
    specs = [('gamma_0', gamma_0, GAMMA_0_GUESS, (0, 1)), ('gamma_inf', gamma_inf, GAMMA_INF_GUESS, (0, 1))]
    for name, value in (snow_params or {}).items():
        specs.append((name, value, SNOW_DEFAULTS[name], tuple(snow_bounds[name])))
    guesses, bounds, fixed = {}, {}, {}
    for name, value, guess, bound in specs:
        if value is None:
            guesses[name], bounds[name] = guess, bound
        else:
            fixed[name] = float(value)
    guesses['tau'], bounds['tau'] = tau_guess, tuple(tau_bounds)
    return fixed, guesses, bounds


def _result(values, errors, y, y_hat):
    """Flat dict: the parameters, the goodness of fit and ``<param>_err`` for every parameter."""
    return {**values, **fit_metrics(y, y_hat), **{f'{k}_err': v for k, v in errors.items()}}


def fit_coh_decay_model(cohs, days, tau_guess=6, tau_bounds=(0, 100), xtol=1e-6, ftol=1e-6, gamma_0=1.0,
                        gamma_inf=None):
    """
    Fit the decay model to one pixel's coherence time series.

    cohs : 1D array of coherence values
    days : 1D array of time differences, same length as ``cohs``
    tau_guess : starting value of tau
    tau_bounds : (lower, upper) bounds of tau, in the units of ``days``
    xtol, ftol : curve_fit tolerances
    gamma_0 : coherence at zero time difference; held fixed at this value (default 1), or fit if None
    gamma_inf : asymptotic coherence; held fixed if given, fit if None. A fitted gamma_0 / gamma_inf is bounded to [0, 1]

    Returns a dict with ``gamma_0``, ``gamma_inf``, ``tau`` (fitted or fixed), the goodness of the whole fit
    (``nse``, ``kge``, ``pearson_r``) and the 1-sigma errors ``gamma_0_err``, ``gamma_inf_err``, ``tau_err``
    (NaN for a fixed parameter).
    Raises (RuntimeError, ValueError) if the fit fails, as curve_fit does.
    """
    fixed, guesses, bounds = _free_and_fixed(gamma_0, gamma_inf, tau_guess, tau_bounds)
    values, errors, y_hat = _fit(decorrelation_temporal_model, days, cohs, fixed, guesses, bounds, xtol, ftol)
    return _result(values, errors, cohs, y_hat)


def _snow_args(model, snow_params, snow_bounds):
    """The snow parameters and bounds of ``model`` only, filled in from SNOW_DEFAULTS / SNOW_BOUNDS where not given."""
    names = _spec(model)['params']
    given, given_bounds = dict(snow_params or {}), dict(snow_bounds or {})
    unknown = (set(given) | set(given_bounds)) - set(names)
    if unknown:
        raise ValueError(f"{sorted(unknown)} are not parameters of model {model!r} (its parameters: {names})")
    return ({n: given.get(n, SNOW_DEFAULTS[n]) for n in names}, {n: given_bounds.get(n, SNOW_BOUNDS[n]) for n in names})


def fit_coh_decay_model_snow(cohs, days, covariates, model='julia', tau_guess=6, tau_bounds=(0, 100), xtol=1e-6,
                             ftol=1e-6, gamma_0=1.0, gamma_inf=None, snow_params=None, snow_bounds=None):
    """
    Fit a snow decay model to one pixel's coherence time series; arguments as ``fit_coh_decay_model`` plus

    covariates : {name: value} the model's inputs for this pixel, 1D like ``cohs`` for the per-pair ones and a number
        for the static ones (see ``SNOW_MODELS``); angles in degrees, SWE in mm
    model : 'julia' or 'zach'
    snow_params : {name: value} for the model's parameters; a number holds it fixed, None fits it. Parameters left out
        are fixed at their ``SNOW_DEFAULTS`` value. 'zach' has none.
    snow_bounds : {name: (lower, upper)} for the parameters that are fit (default ``SNOW_BOUNDS``)

    The result also has the model's parameters and their ``_err`` (NaN for a fixed parameter).
    """
    params, bounds_ = _snow_args(model, snow_params, snow_bounds)
    fixed, guesses, bounds = _free_and_fixed(gamma_0, gamma_inf, tau_guess, tau_bounds, params, bounds_)

    def f_model(t, **p):
        return decorrelation_temporal_model_snow(t, covariates, model=model, **p)

    values, errors, y_hat = _fit(f_model, days, cohs, fixed, guesses, bounds, xtol, ftol)
    return _result(values, errors, cohs, y_hat)


# Optional per-pixel maps, requested by name (the parameter 1-sigma errors). The snow ones need a snow model that has
# that parameter.
SNOW_MAPS = tuple(SNOW_DEFAULTS)
SNOW_METRICS = tuple(f'{n}_err' for n in SNOW_MAPS)
METRICS = ('tau_err', 'gamma_inf_err', 'gamma_0_err', *SNOW_METRICS)

# Maps that are always returned (the parameters of the snow model, if it has any, are added).
BASE_MAPS = ('tau', 'gamma_inf', 'gamma_0', 'nse', 'kge', 'pearson_r')


def model_maps(model):
    """The parameter maps returned in addition to ``BASE_MAPS`` for ``model`` ('temporal' has none)."""
    return () if model == 'temporal' else _spec(model)['params']


def get_taus_spatial(coh_arr, days, tau_guess=6, tau_bounds=(0, 100), xtol=1e-6, ftol=1e-6, gamma_0=1.0,
                     gamma_inf=None, min_pairs=10, metrics=(), model='temporal', covariates=None,
                     snow_params=None, snow_bounds=None):
    """
    Fit a decay model at every pixel of a block.

    coh_arr : 3D array (n_pairs, ny, nx)
    days : 1D array (n_pairs,) of time differences
    gamma_0, gamma_inf : fixed if a number, fit per pixel if None (see ``fit_coh_decay_model``)
    min_pairs : a pixel with fewer valid pairs than this is not fit (it is raised to the number of fitted
        parameters + 1, the least that determines them)
    metrics : extra maps to return, any of ``METRICS``; none by default
    model : 'temporal' (decay only), or a snow model of ``SNOW_MODELS`` ('julia', 'zach')
    covariates : snow models only, {name: array} with exactly the model's inputs: the per-pair ones are
        (n_pairs, ny, nx) and the static ones (ny, nx); SWE in mm, angles in degrees. A pair is used only where
        coherence and all covariates are finite and the model's SWE inputs are not negative (melt).
    snow_params, snow_bounds : {name: number or None (fit)} and {name: (lo, hi)}, see ``fit_coh_decay_model_snow``

    Returns a dict of (ny, nx) arrays: ``tau``, ``gamma_inf``, ``gamma_0``, ``nse``, ``kge``, ``pearson_r``, the
    snow model's parameters ('julia': ``k``, ``s0``, ``p``) and any requested metrics (float32, NaN where not fit;
    fixed parameters are filled in where a pixel was fit), ``n_pairs`` (int16, valid pairs per pixel) and
    ``success`` (bool).
    """
    snow = model != 'temporal'
    spec = _spec(model) if snow else None
    covariates = dict(covariates or {})
    expected = set(spec['covariates']) if snow else set()
    if set(covariates) != expected:
        raise ValueError(f'model {model!r} needs covariates {sorted(expected)}, got {sorted(covariates)}')
    unknown = set(metrics) - set(METRICS)
    if unknown:
        raise ValueError(f'unknown metrics {sorted(unknown)}; choose from {METRICS}')
    bad = {m for m in metrics if m in SNOW_METRICS and m[:-len('_err')] not in model_maps(model)}
    if bad:
        raise ValueError(f'metrics {sorted(bad)} are not parameters of model {model!r} (parameters: {model_maps(model)})')
    days = np.asarray(days, dtype='float64')
    n, ny, nx = coh_arr.shape
    if days.shape != (n,):
        raise ValueError(f'days has shape {days.shape} but coh_arr has {n} pairs')

    valid = np.isfinite(coh_arr)
    for name, kind in (spec['covariates'].items() if snow else ()):
        arr = covariates[name] = np.asarray(covariates[name], dtype='float64')
        want = (n, ny, nx) if kind == 'pair' else (ny, nx)
        if arr.shape != want:
            raise ValueError(f'covariate {name!r} has shape {arr.shape} but needs {want} ({kind})')
        ok_arr = np.isfinite(arr)
        if name in spec['nonneg']:
            ok_arr &= arr >= 0  # a negative SWE (melt) leaves the pair out
        valid &= ok_arr if kind == 'pair' else ok_arr[None]

    params, bounds_ = _snow_args(model, snow_params, snow_bounds) if snow else ({}, {})
    n_free = 1 + (gamma_0 is None) + (gamma_inf is None) + sum(v is None for v in params.values())
    min_pairs = max(min_pairs, n_free + 1)

    maps = (*BASE_MAPS, *model_maps(model))
    out = {name: np.full((ny, nx), np.nan, dtype='float32') for name in (*maps, *metrics)}
    out['n_pairs'] = valid.sum(axis=0).astype('int16')
    out['success'] = np.zeros((ny, nx), dtype=bool)

    for iy in range(ny):
        for ix in range(nx):
            ok = valid[:, iy, ix]
            if out['n_pairs'][iy, ix] < min_pairs:
                continue
            try:
                if snow:
                    cov_pixel = {name: covariates[name][ok, iy, ix] if kind == 'pair' else covariates[name][iy, ix]
                                 for name, kind in spec['covariates'].items()}
                    res = fit_coh_decay_model_snow(
                        coh_arr[ok, iy, ix], days[ok], cov_pixel, model, tau_guess=tau_guess, tau_bounds=tau_bounds,
                        xtol=xtol, ftol=ftol, gamma_0=gamma_0, gamma_inf=gamma_inf, snow_params=params,
                        snow_bounds=bounds_)
                else:
                    res = fit_coh_decay_model(coh_arr[ok, iy, ix], days[ok], tau_guess, tau_bounds, xtol, ftol,
                                              gamma_0, gamma_inf)
            except (RuntimeError, ValueError):  # no convergence, or bad input for this pixel: leave it as not fit
                continue
            for name in (*maps, *metrics):
                out[name][iy, ix] = res[name]
            out['success'][iy, ix] = True
    return out
