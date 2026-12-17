"""Standalone weighted fit. Run in a fresh directory with the original input files.

The experiment-specific model and settings are at the end of the exported script.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import least_squares


def columns(path, *names, delimiter=","):
    """Read named numeric columns, using the local basename for offline replay."""
    path = Path(path)
    if not path.exists():
        path = Path(path.name)
    with path.open(encoding="utf-8-sig") as stream:
        header = [item.strip() for item in next(stream, "").split(delimiter)]
        if not names or any(header.count(name) != 1 for name in names):
            raise ValueError(f"Expected each requested column once. Found {header}")
        data = np.loadtxt(stream, delimiter=delimiter, ndmin=2, comments=None)
    if not len(data) or data.shape[1] != len(header) or not np.isfinite(data).all():
        raise ValueError("Check header, row widths and finite data before fitting")
    return tuple(data[:, header.index(name)] for name in names)


@dataclass
class Fit:
    values: dict
    errors: dict | None
    covariance: np.ndarray | None
    reduced_chi2: float
    y: np.ndarray
    prediction: np.ndarray
    sigma: np.ndarray
    summary: dict


def fit(y, sigma, predict, start, bounds=(-np.inf, np.inf)):
    """Fit predict(*parameters) in start order, using fixed absolute Gaussian errors.

    For a joint fit, supply all observations and predictions in the same order.
    Use one parameter per shared quantity. Fixed values stay inside predict.
    """
    if np.iscomplexobj(y) or np.iscomplexobj(sigma):
        raise ValueError("This Gaussian fit requires real observations and errors")
    y = np.asarray(y, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    if y.ndim != 1 or not start or len(y) <= len(start) or not np.isfinite(y).all():
        raise ValueError("Need a finite vector with more observations than free parameters")
    if sigma.shape != y.shape or not np.isfinite(sigma).all() or np.any(sigma <= 0):
        raise ValueError("Supply one finite positive standard deviation per observation")

    def residual(parameters):
        model = np.asarray(predict(*parameters))
        if model.shape != y.shape or not np.isrealobj(model) or not np.isfinite(model).all():
            raise ValueError("Model must return one finite real prediction per observation")
        return (y - model) / sigma

    result = least_squares(residual, list(start.values()), bounds=bounds, x_scale="jac", jac="3-point")
    if not result.success:
        raise RuntimeError(result.message)
    values = dict(zip(start, result.x.tolist()))
    active = [name for name, flag in zip(start, result.active_mask) if flag]
    # Check rank after column scaling so changing physical units does not change the test.
    scale = np.linalg.norm(result.jac, axis=0)
    scale[scale == 0] = 1
    _, singular, vt = np.linalg.svd(result.jac / scale, full_matrices=False)
    weak = singular[-1] <= np.sqrt(np.finfo(float).eps) * singular[0]
    covariance = errors = None
    if not active and not weak:
        inverse = (vt.T / singular) / scale[:, None]
        covariance = inverse @ inverse.T
        errors = dict(zip(start, np.sqrt(np.diag(covariance)).tolist()))

    chi2 = float(result.fun @ result.fun)
    dof = len(y) - len(start)
    summary = {
        "n": len(y),
        "dof_nominal": dof,
        "chi2": chi2,
        "reduced_chi2": chi2 / dof,
        "weights": "absolute standard deviations",
        "values": values,
        "unscaled_errors": errors,
        "active_bounds": active,
        "weak_jacobian": bool(weak),
        "solver_status": result.message,
    }
    if errors is None:
        summary["warning"] = "At a bound or poorly identified. Do not quote local standard errors."
    # Recover the predictions evaluated at the solution without another model call.
    delta = result.fun * sigma
    return Fit(values, errors, covariance, chi2 / dof, y, y - delta, sigma, summary)


def save(result, x, *, xlabel, ylabel, groups=None, extra=None):
    """Write the fit, marginal standardized residuals and numerical evidence."""
    import matplotlib
    from matplotlib.figure import Figure

    if Path("fit.json").exists() or Path("fit.png").exists():
        raise FileExistsError("Use a fresh directory and call save once")
    x = np.asarray(x, dtype=float)
    if x.shape != result.y.shape or not np.isfinite(x).all():
        raise ValueError("Supply one finite x coordinate per observation")
    group = np.zeros(len(x)) if groups is None else np.asarray(groups)
    if group.shape != x.shape:
        raise ValueError("Supply one group label per observation")

    z = (result.y - result.prediction) / result.sigma
    large = np.flatnonzero(abs(z) > 2)
    report = {
        **result.summary,
        "axes": [xlabel, ylabel],
        "marginal_z": {
            "mean": float(z.mean()),
            "rms": float(np.sqrt(np.mean(z**2))),
            "min": float(z.min()),
            "max": float(z.max()),
            "max_abs": float(abs(z).max()),
            "count_abs_gt_2": len(large),
            "first_10_abs_gt_2": [
                {"row_zero_based": int(i), "x": float(x[i]), "z": float(z[i])} for i in large[:10]
            ],
        },
        "extra": extra,
        "versions": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "parameter_order": list(result.values),
        "parameter_covariance": None if result.covariance is None else result.covariance.tolist(),
    }
    Path("fit.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")

    fig = Figure(figsize=(8, 6), layout="constrained")
    top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=(2, 1))
    single = groups is None
    for label in np.unique(group):
        idx = np.flatnonzero(group == label)
        idx = idx[np.argsort(x[idx])]
        (line,) = top.plot(
            x[idx],
            result.prediction[idx],
            color="tab:orange" if single else None,
            label="Fit" if single else str(label),
            zorder=3,
        )
        color = "tab:blue" if single else line.get_color()
        top.errorbar(
            x[idx],
            result.y[idx],
            yerr=result.sigma[idx],
            fmt="o",
            ms=3.5,
            mfc="white",
            color=color,
            elinewidth=0.8,
            label="Data ± σ" if single else None,
        )
        bottom.plot(x[idx], z[idx], ".", color=color)
    top.legend(title=None if groups is None else "Points ± σ, lines fitted")
    top.set(ylabel=ylabel, title=f"Fit   ·   nominal reduced χ² = {result.reduced_chi2:.4g}")
    bottom.axhline(0, color="0.4", lw=1, zorder=0)
    for level in (-2, 2):
        bottom.axhline(level, color="0.65", lw=0.8, ls="--", zorder=0)
    bottom.set(xlabel=xlabel, ylabel="(data − fit) / marginal σ")
    fig.savefig("fit.png", dpi=140)


def fit_curves(paths, model, start, lower, upper):
    """Fit one curve, or several Guinier curves sharing one radius."""
    if len({Path(p).name for p in paths}) < len(paths) and not all(Path(p).is_file() for p in paths):
        raise ValueError("Specify distinct local paths for joint inputs with identical filenames")
    data = [columns(path, "q", "I", "sigma") for path in paths]
    q, y, sigma = (np.concatenate(parts) for parts in zip(*data, strict=True))
    if np.any(q <= 0):
        raise ValueError("These recipes require positive q")
    group = np.repeat(np.arange(len(data)), [len(x[0]) for x in data])
    if model == "guinier":
        names = ["I0"] if len(paths) == 1 else [f"I0_{i + 1}" for i in range(len(paths))]
        names.append("Rg")

        def predict(*parameters):
            return np.array(parameters[:-1])[group] * np.exp(-((q * parameters[-1]) ** 2) / 3) + 0.2

    elif model == "sphere" and len(paths) == 1:
        names = ["I0", "R", "cv", "B"]

        def predict(I0, R, cv, B):
            z = np.linspace(-4, 4, 41)
            r = R * (1 + cv * z)
            w = np.exp(-(z**2) / 2) * r**6
            x = q[:, None] * r
            # Avoid cancellation in the small-q limit of the sphere amplitude.
            f = np.where(x < 1e-3, 1 - x**2 / 10, 3 * (np.sin(x) - x * np.cos(x)) / x**3)
            return I0 * ((f**2) @ w) / w.sum() + B

    else:
        raise ValueError("Only Guinier supports shared Rg")

    for values in (start, lower, upper):
        if len(values) != len(names) or not all(type(v) in (float, int) and np.isfinite(v) for v in values):
            raise ValueError(f"Expected finite numbers in order {names}")
    if not all(lo < v < hi for lo, v, hi in zip(lower, start, upper, strict=True)):
        raise ValueError("Each start must be inside the specified bounds")
    if model == "sphere" and not 0 <= lower[2] < upper[2] < 0.25:
        raise ValueError("This sphere recipe requires 0 <= cv < 0.25 throughout the bounds")
    if lower[names.index("Rg" if model == "guinier" else "R")] <= 0:
        raise ValueError("This recipe requires a positive radius lower bound")
    result = fit(y, sigma, predict, dict(zip(names, start, strict=True)), (lower, upper))
    units = {name: "Å" if name in ("R", "Rg") else "1" if name == "cv" else "1/cm" for name in names}
    result.summary["units"] = units
    labels = [f"Curve {i + 1}" for i in group] if len(paths) > 1 else None
    save(
        result,
        q,
        xlabel="q (1/Å)",
        ylabel="I (1/cm)",
        groups=labels,
        extra={
            "inputs": paths,
            "model": model,
            "start": start,
            "lower": lower,
            "upper": upper,
        },
    )
