import astropy.units as u
import lightkurve as lk
import numpy as np
import pandas as pd


def _arr(x):
    """Convierte cantidades de astropy/lightkurve o listas a arreglo float limpio."""
    return np.asarray(getattr(x, "value", x), dtype=float)


def _val(x):
    """Extrae un escalar float de un objeto con unidades o valor numérico."""
    return float(getattr(x, "value", x))


def search_neo_lightcurves(target, mission=None):
    """
    Busca en MAST las curvas de luz disponibles para un asteroide o NEO.
    Si se indica 'mission' (por ejemplo 'K2' o 'TESS'), filtra por esa misión.
    """
    # Revisamos que el nombre o designación no venga vacío
    if not target or not str(target).strip():
        raise ValueError("El nombre o designación del objeto no puede estar vacío.")

    query = str(target).strip()
    if mission:
        return lk.search_lightcurve(query, mission=mission)
    return lk.search_lightcurve(query)


def download_neo_lightcurve(target, mission=None):
    """
    Busca y descarga la primera curva de luz disponible para un NEO.

    Regresa un objeto LightCurve de lightkurve listo para analizar o graficar.
    """
    results = search_neo_lightcurves(target, mission=mission)
    if len(results) == 0:
        raise LookupError(
            f"No se encontraron curvas de luz para el objeto '{str(target).strip()}'."
        )

    light_curve = results.download()
    if light_curve is None:
        raise RuntimeError(
            f"No se pudo descargar la curva de luz para '{str(target).strip()}'."
        )
    if not isinstance(light_curve, lk.LightCurve):
        raise TypeError("El producto descargado no es un objeto LightCurve.")

    return light_curve


def prepare_neo_lightcurve(lc):
    """
    Limpia valores nulos o no finitos de una curva de luz y ordena en tiempo.
    Regresa arreglos listos para analizar: tiempo (t), flujo (f) y error (ferr).
    """
    # Quitamos NaNs antes de sacar arreglos numéricos
    clean = lc.remove_nans()
    t = _arr(clean.time.value)
    f = _arr(clean.flux)
    if t.ndim != 1 or f.ndim != 1 or t.size != f.size:
        raise ValueError("El tiempo y el flujo deben ser arreglos unidimensionales del mismo tamaño.")

    # Si la curva no trae columna de error, rellenamos con NaN para mantener la forma
    if getattr(clean, "flux_err", None) is not None:
        ferr = _arr(clean.flux_err)
        if ferr.ndim != 1 or ferr.size != f.size:
            raise ValueError("Los errores de flujo deben tener el mismo tamaño que el flujo.")
    else:
        ferr = np.full_like(f, np.nan)

    # Nos quedamos solo con puntos finitos tanto en tiempo como en flujo
    mask = np.isfinite(t) & np.isfinite(f)
    t, f, ferr = t[mask], f[mask], ferr[mask]

    if len(t) < 10:
        raise RuntimeError("Hay muy pocos puntos válidos en la curva de luz para analizar.")

    # Ordenamos cronológicamente por si vienen desordenados al unir piezas
    order = np.argsort(t)
    return t[order], f[order], ferr[order]


def compute_rotational_periodogram(time_days, flux, flux_err=None,
                                   min_period_h=0.5, max_period_d=15.0,
                                   samples_per_peak=10):
    """
    Calcula un periodograma de Lomb-Scargle para buscar periodos rotacionales.
    A diferencia de BLS (pensado para tránsitos tipo caja), Lomb-Scargle va mejor
    con modulaciones rotacionales suaves/cuasi-sinusoidales de cuerpos irregulares.
    """
    t = np.asarray(time_days, dtype=float)
    f = np.asarray(flux, dtype=float)
    if t.ndim != 1 or f.ndim != 1 or t.size != f.size:
        raise ValueError("El tiempo y el flujo deben ser arreglos unidimensionales del mismo tamaño.")
    if not np.isfinite(min_period_h) or min_period_h <= 0:
        raise ValueError("min_period_h debe ser positivo y finito.")
    if not np.isfinite(max_period_d) or max_period_d <= 0:
        raise ValueError("max_period_d debe ser positivo y finito.")
    if (
        not np.isfinite(samples_per_peak)
        or int(samples_per_peak) != samples_per_peak
        or samples_per_peak < 1
    ):
        raise ValueError("samples_per_peak debe ser un entero positivo.")
    if flux_err is not None:
        ferr = np.asarray(flux_err, dtype=float)
        if ferr.ndim != 1 or ferr.size != f.size:
            raise ValueError("flux_err debe tener el mismo tamaño que el flujo.")
    else:
        ferr = None

    valid = np.isfinite(t) & np.isfinite(f)
    if np.count_nonzero(valid) < 10:
        raise RuntimeError("Hay muy pocos puntos válidos en la curva de luz para analizar.")
    t, f = t[valid], f[valid]
    if ferr is not None:
        ferr = ferr[valid]
    order = np.argsort(t)
    t, f = t[order], f[order]
    if ferr is not None:
        ferr = ferr[order]

    # Cadencia mediana en días y ventana total observada
    unique_time = np.unique(t)
    if unique_time.size < 2:
        raise ValueError("Se necesitan al menos dos tiempos de observación distintos.")
    dt_med = float(np.median(np.diff(unique_time)))
    total_span = float(t.max() - t.min())

    # Acotamos periodos mínimos y máximos según el muestreo y la duración total
    min_p = max(min_period_h / 24.0, 2.0 * dt_med)
    max_p = min(max_period_d, max(min_p * 2.0, total_span / 2.0))
    if max_p <= min_p:
        raise ValueError("El intervalo de periodos no es válido para la cadencia y duración de los datos.")

    # Construimos la malla de frecuencias con muestreo suficiente por pico
    min_freq = 1.0 / max_p
    max_freq = 1.0 / min_p
    df = 1.0 / (samples_per_peak * max(total_span, 1e-6))
    freqs = np.arange(min_freq, max_freq, df)

    if len(freqs) < 10:
        freqs = np.linspace(min_freq, max_freq, 500)

    # Armamos una LightCurve temporal para usar el método lombscargle de lightkurve
    if ferr is not None and np.any(np.isfinite(ferr)):
        valid_err = np.isfinite(ferr) & (ferr > 0)
        fallback_err = np.median(ferr[valid_err]) if np.any(valid_err) else 1e-3
        err_clean = np.where(valid_err, ferr, fallback_err)
        lc_tmp = lk.LightCurve(time=t, flux=f, flux_err=err_clean)
    else:
        lc_tmp = lk.LightCurve(time=t, flux=f)

    pg = lc_tmp.to_periodogram(method="lombscargle", frequency=freqs * (1.0 / u.d))

    best_period_d = _val(pg.period_at_max_power)
    best_power = _val(pg.max_power)

    # Guardamos un resumen rápido del resultado y de los datos
    summary = {
        "best_period_d": best_period_d,
        "best_period_h": best_period_d * 24.0,
        "best_power": best_power,
        "cadence_min": dt_med * 24.0 * 60.0,
        "span_d": total_span,
        "n_points": int(len(t)),
    }
    return pg, summary


def fold_rotational_curve(time_days, flux, period_days, t0=None):
    """
    Pliega la curva de luz en fase rotacional (valores entre -0.5 y 0.5 ciclos)
    y calcula una estimación sencilla de amplitud (rango entre percentiles 5 y 95)
    para evitar que algún punto atípico dispare la amplitud.
    """
    if period_days <= 0 or not np.isfinite(period_days):
        raise ValueError("El periodo debe ser un número positivo y finito.")

    t = np.asarray(time_days, dtype=float)
    f = np.asarray(flux, dtype=float)
    if t.ndim != 1 or f.ndim != 1 or t.size != f.size:
        raise ValueError("El tiempo y el flujo deben ser arreglos unidimensionales del mismo tamaño.")
    valid = np.isfinite(t) & np.isfinite(f)
    t, f = t[valid], f[valid]
    if t.size < 2:
        raise ValueError("Se necesitan al menos dos mediciones válidas para plegar la curva.")

    # Si no pasamos época de referencia, tomamos el primer tiempo
    epoch = float(t[0]) if t0 is None else float(t0)
    if not np.isfinite(epoch):
        raise ValueError("t0 debe ser finito.")

    # Fase centrada en [-0.5, 0.5)
    phase = ((t - epoch + 0.5 * period_days) % period_days) / period_days - 0.5

    # Ordenamos por fase para que graficar o agrupar sea directo
    order = np.argsort(phase)
    phase_sorted = phase[order]
    flux_sorted = f[order]

    # Amplitud robusta usando percentiles 5% y 95%
    q05, q95 = np.nanpercentile(flux_sorted, [5.0, 95.0])
    robust_amp = float(q95 - q05)

    return phase_sorted, flux_sorted, robust_amp


def fit_harmonic_model(time_days, flux, period_days, n_harmonics=2):
    """
    Ajusta una serie armónica truncada (tipo Fourier) por mínimos cuadrados:
        y(t) = c0 + sum_{k=1}^{n_harmonics} [ a_k cos(2*pi*k*t/P) + b_k sin(2*pi*k*t/P) ]
    Nos sirve para modelar curvas rotacionales asimétricas o de doble pico y medir
    qué tan bien explica la variabilidad (R^2 y amplitud pico-valle del modelo).
    """
    if period_days <= 0 or not np.isfinite(period_days):
        raise ValueError("El periodo debe ser un número positivo y finito.")

    if not np.isfinite(n_harmonics) or int(n_harmonics) != n_harmonics or n_harmonics < 0:
        raise ValueError("n_harmonics debe ser un entero no negativo.")

    t = np.asarray(time_days, dtype=float)
    f = np.asarray(flux, dtype=float)
    if t.ndim != 1 or f.ndim != 1 or t.size != f.size:
        raise ValueError("El tiempo y el flujo deben ser arreglos unidimensionales del mismo tamaño.")

    # Filtramos solo datos válidos por seguridad
    ok = np.isfinite(t) & np.isfinite(f)
    t, f = t[ok], f[ok]
    if t.size < 3:
        raise ValueError("Se necesitan al menos tres mediciones válidas para ajustar el modelo.")

    # Construimos la matriz de diseño con término constante + senos y cosenos
    omega = 2.0 * np.pi / float(period_days)
    cols = [np.ones_like(t)]
    for k in range(1, n_harmonics + 1):
        cols.append(np.cos(k * omega * t))
        cols.append(np.sin(k * omega * t))
    design_matrix = np.column_stack(cols)

    # Resolvemos por mínimos cuadrados lineales
    coeffs, _, _, _ = np.linalg.lstsq(design_matrix, f, rcond=None)
    model_flux = design_matrix @ coeffs

    # Evaluamos la curva modelo en una fase densa [0, 1) para sacar su amplitud limpia
    dense_phase = np.linspace(0.0, 1.0, 500)
    dense_t = dense_phase * float(period_days)
    dense_cols = [np.ones_like(dense_t)]
    for k in range(1, n_harmonics + 1):
        dense_cols.append(np.cos(k * omega * dense_t))
        dense_cols.append(np.sin(k * omega * dense_t))
    dense_model = np.column_stack(dense_cols) @ coeffs

    # Bondad de ajuste (R^2) y dispersión residual
    ss_res = float(np.sum((f - model_flux) ** 2))
    ss_tot = float(np.sum((f - np.mean(f)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else np.nan
    rms_resid = float(np.sqrt(np.mean((f - model_flux) ** 2)))
    model_amp = float(np.max(dense_model) - np.min(dense_model))

    return {
        "period_d": float(period_days),
        "period_h": float(period_days * 24.0),
        "n_harmonics": int(n_harmonics),
        "coeffs": coeffs,
        "model_flux": model_flux,
        "dense_phase": dense_phase,
        "dense_model": dense_model,
        "model_amp": model_amp,
        "rms_resid": rms_resid,
        "r2": r2,
    }


def evaluate_period_harmonics(time_days, flux, periodogram, base_period_d=None,
                              n_harmonics=2):
    """
    Revisa el periodo base (por defecto el de máxima potencia del periodograma)
    junto con sus armónicos/submúltiplos P/2 y 2P, ajustando el modelo armónico
    a cada uno para comparar su R^2, amplitud y potencia espectral cercana.
    """
    t = np.asarray(time_days, dtype=float)
    f = np.asarray(flux, dtype=float)

    p_base = _val(periodogram.period_at_max_power) if base_period_d is None else float(base_period_d)
    pg_periods = _arr(periodogram.period.value)
    pg_power = _arr(periodogram.power)
    if pg_periods.size == 0 or pg_periods.size != pg_power.size:
        raise ValueError("El periodograma debe contener periodos y potencias válidos.")
    if not np.isfinite(p_base) or p_base <= 0:
        raise ValueError("El periodo base debe ser positivo y finito.")

    candidates = [
        ("P/2 (armónico)", 0.5 * p_base),
        ("P (pico base)", p_base),
        ("2P (submúltiplo)", 2.0 * p_base),
    ]

    rows = []
    for label, p_cand in candidates:
        # Buscamos la potencia más cercana en el periodograma si cae dentro del rango
        if p_cand >= pg_periods.min() and p_cand <= pg_periods.max():
            idx_nearest = int(np.argmin(np.abs(pg_periods - p_cand)))
            pg_pow_near = float(pg_power[idx_nearest])
        else:
            pg_pow_near = np.nan

        fit = fit_harmonic_model(t, f, p_cand, n_harmonics=n_harmonics)
        _, _, amp_p5_95 = fold_rotational_curve(t, f, p_cand)

        rows.append({
            "candidato": label,
            "periodo_d": p_cand,
            "periodo_h": p_cand * 24.0,
            "potencia_ls": pg_pow_near,
            "amplitud_modelo": fit["model_amp"],
            "amplitud_p5_p95": amp_p5_95,
            "rms_residuo": fit["rms_resid"],
            "r2": fit["r2"],
        })

    return pd.DataFrame(rows)


def build_neo_summary(target, mission, time_days, flux, flux_err=None,
                      periodogram=None, n_harmonics=2):
    """
    Arma un resumen estructurado (DataFrame + dict) con los resultados principales
    del análisis rotacional del objeto para registrarlo o mostrarlo fácilmente.
    """
    t = np.asarray(time_days, dtype=float)
    f = np.asarray(flux, dtype=float)
    if t.ndim != 1 or f.ndim != 1 or t.size != f.size:
        raise ValueError("El tiempo y el flujo deben ser arreglos unidimensionales del mismo tamaño.")
    valid = np.isfinite(t) & np.isfinite(f)
    t, f = t[valid], f[valid]
    if t.size < 10:
        raise RuntimeError("Hay muy pocos puntos válidos en la curva de luz para analizar.")
    order = np.argsort(t)
    t, f = t[order], f[order]
    if flux_err is not None:
        flux_err = np.asarray(flux_err, dtype=float)
        if flux_err.ndim != 1 or flux_err.size != valid.size:
            raise ValueError("flux_err debe tener el mismo tamaño que el flujo.")
        flux_err = flux_err[valid][order]

    # Si no nos pasan el periodograma ya calculado, lo generamos aquí
    if periodogram is None:
        periodogram, _ = compute_rotational_periodogram(t, f, flux_err=flux_err)

    best_p_d = _val(periodogram.period_at_max_power)
    best_pow = _val(periodogram.max_power)
    harmonics_df = evaluate_period_harmonics(t, f, periodogram,
                                             base_period_d=best_p_d,
                                             n_harmonics=n_harmonics)

    # Tomamos el ajuste armónico sobre el periodo base
    best_fit = fit_harmonic_model(t, f, best_p_d, n_harmonics=n_harmonics)
    _, _, amp_p5_95 = fold_rotational_curve(t, f, best_p_d)

    unique_time = np.unique(t)
    if unique_time.size < 2:
        raise ValueError("Se necesitan al menos dos tiempos de observación distintos.")
    dt_med = float(np.median(np.diff(unique_time)))
    span_d = float(t.max() - t.min())

    summary_dict = {
        "objeto": str(target).strip(),
        "mision": mission if mission else "No especificada",
        "n_puntos": int(len(t)),
        "lapso_d": round(span_d, 4),
        "cadencia_min": round(dt_med * 24.0 * 60.0, 2),
        "periodo_base_d": best_p_d,
        "periodo_base_h": best_p_d * 24.0,
        "potencia_ls_max": best_pow,
        "amplitud_modelo": best_fit["model_amp"],
        "amplitud_p5_p95": amp_p5_95,
        "rms_residuo": best_fit["rms_resid"],
        "r2_armonico": best_fit["r2"],
        "n_armonicos": int(n_harmonics),
        "candidatos_armonicos": harmonics_df,
    }

    summary_df = pd.DataFrame([{
        k: v for k, v in summary_dict.items() if k != "candidatos_armonicos"
    }])

    return summary_df, summary_dict
