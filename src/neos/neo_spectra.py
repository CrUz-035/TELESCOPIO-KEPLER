"""Basic continuum normalization and slope measurements for small-body spectra."""

import numpy as np


def analyze_reflectance_spectrum(
    wavelength_um,
    reflectance,
    reference_wavelength_um=0.55,
    slope_band_um=(0.45, 0.85),
):
    """Normalize a reflectance spectrum and measure its linear visible slope.

    Wavelengths are in micrometers; reflectance must already be corrected to
    relative reflectance (for example, solar-divided). The slope is reported in
    percent per 1000 nm. This measurement alone does not determine a taxonomic
    class.
    """
    wavelength = np.asarray(wavelength_um, dtype=float)
    values = np.asarray(reflectance, dtype=float)
    if wavelength.ndim != 1 or values.ndim != 1 or wavelength.size != values.size:
        raise ValueError("Longitud de onda y reflectancia deben ser arreglos 1D del mismo tamaño.")
    if not np.isfinite(reference_wavelength_um) or reference_wavelength_um <= 0:
        raise ValueError("La longitud de onda de referencia debe ser positiva y finita.")
    if len(slope_band_um) != 2:
        raise ValueError("slope_band_um debe contener los límites inferior y superior.")
    lower, upper = (float(bound) for bound in slope_band_um)
    if not np.isfinite(lower) or not np.isfinite(upper) or lower <= 0 or lower >= upper:
        raise ValueError("La banda espectral debe tener límites positivos, finitos y crecientes.")

    valid = np.isfinite(wavelength) & np.isfinite(values)
    wavelength, values = wavelength[valid], values[valid]
    if wavelength.size < 3:
        raise ValueError("Se requieren al menos tres mediciones espectrales válidas.")
    if np.any(wavelength <= 0) or np.any(values <= 0):
        raise ValueError("Longitudes de onda y reflectancias deben ser positivas.")

    order = np.argsort(wavelength)
    wavelength, values = wavelength[order], values[order]
    if np.any(np.diff(wavelength) <= 0):
        raise ValueError("Las longitudes de onda deben ser únicas.")
    if reference_wavelength_um < wavelength[0] or reference_wavelength_um > wavelength[-1]:
        raise ValueError("La longitud de onda de referencia queda fuera del espectro.")

    reference_value = float(np.interp(reference_wavelength_um, wavelength, values))
    normalized = values / reference_value
    in_band = (wavelength >= lower) & (wavelength <= upper)
    if np.count_nonzero(in_band) < 3:
        raise ValueError("La banda elegida debe contener al menos tres puntos espectrales.")

    fit_wavelength = wavelength[in_band]
    fit_values = normalized[in_band]
    design = np.column_stack((np.ones_like(fit_wavelength), fit_wavelength))
    coefficients, _, _, _ = np.linalg.lstsq(design, fit_values, rcond=None)
    fitted = design @ coefficients
    residual_sum = float(np.sum((fit_values - fitted) ** 2))
    total_sum = float(np.sum((fit_values - np.mean(fit_values)) ** 2))
    r_squared = 1.0 - residual_sum / total_sum if total_sum > 0 else float("nan")

    return {
        "wavelength_um": wavelength,
        "reflectance_normalized": normalized,
        "reference_wavelength_um": float(reference_wavelength_um),
        "slope_band_um": (lower, upper),
        "spectral_slope_percent_per_1000nm": float(100.0 * coefficients[1]),
        "fit_r_squared": r_squared,
    }
