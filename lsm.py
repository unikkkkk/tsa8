import numpy as np


def fit_polynomial(y: np.ndarray, degree: int) -> tuple[np.ndarray, np.ndarray]:
    tau = np.linspace(-1.0, 1.0, len(y))
    F = np.vander(tau, degree + 1, increasing=True)
    coeffs = np.linalg.inv(F.T @ F) @ F.T @ y
    return coeffs, F @ coeffs


def linear_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    F = np.column_stack([np.ones_like(x, dtype=float), x])
    intercept, slope = np.linalg.inv(F.T @ F) @ F.T @ y
    fitted = intercept + slope * x
    return float(intercept), float(slope), r_squared(y, fitted), fitted


def r_squared(y: np.ndarray, fitted: np.ndarray) -> float:
    return 1.0 - float(np.sum((y - fitted) ** 2) / np.sum((y - np.mean(y)) ** 2))


def bic(y: np.ndarray, fitted: np.ndarray, degree: int) -> float:
    n = len(y)
    rss = float(np.sum((y - fitted) ** 2))
    return n * np.log(rss / n) + (degree + 1) * np.log(n)


def describe(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    mean = float(np.mean(x))
    var = float(np.mean((x - mean) ** 2))
    return {"mean": round(mean, 4), "var": round(var, 4), "std": round(float(np.sqrt(var)), 4),
            "min": round(float(x.min()), 4), "max": round(float(x.max()), 4)}


def select_degree(y: np.ndarray, degrees: tuple[int, ...]) -> tuple[dict, np.ndarray]:
    fits = {degree: fit_polynomial(y, degree) for degree in degrees}
    scores = {degree: bic(y, fitted, degree) for degree, (_, fitted) in fits.items()}
    best = min(scores, key=scores.get)
    coeffs, fitted = fits[best]
    model = {
        "n":         len(y),
        "bic":       {str(k): round(v, 2) for k, v in scores.items()},
        "degree":    best,
        "coeffs":    [round(float(c), 4) for c in coeffs],
        "r2":        round(r_squared(y, fitted), 4),
        "levels":    describe(y),
        "residuals": describe(y - fitted),
    }
    return model, fitted


def verify_lsm(y: np.ndarray, degree: int, true_coeffs: tuple[float, ...], sigma: float,
               rng: np.random.Generator) -> dict:
    tau = np.linspace(-1.0, 1.0, len(y))
    own, _ = fit_polynomial(y, degree)
    reference = np.polynomial.polynomial.polyfit(tau, y, degree)
    sample = np.polynomial.polynomial.polyval(tau, true_coeffs) + rng.normal(0.0, sigma, len(y))
    estimated, fitted = fit_polynomial(sample, len(true_coeffs) - 1)
    rel_error = np.abs(estimated - true_coeffs) / np.abs(true_coeffs) * 100
    return {
        "polyfit_max_abs_diff": float(f"{np.max(np.abs(own - reference)):.3e}"),
        "synthetic": {
            "true_coeffs":      list(true_coeffs),
            "noise_sigma":      sigma,
            "estimated_coeffs": [round(float(c), 3) for c in estimated],
            "rel_error_pct":    [round(float(e), 3) for e in rel_error],
            "residual_std":     round(float(np.std(sample - fitted)), 3),
        },
    }
