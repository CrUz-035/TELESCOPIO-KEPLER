import matplotlib.pyplot as plt
import numpy as np


def plot_rotational_periodogram(periodogram, target_name="", ax=None):
    """
    Grafica el periodograma de Lomb-Scargle en función del periodo (en días)
    y marca el pico de máxima potencia detectado.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))

    periods = np.asarray(periodogram.period.value, dtype=float)
    power = np.asarray(periodogram.power, dtype=float)

    ax.plot(periods, power, color="black", lw=1.0, label="Lomb-Scargle")

    # Marcamos el periodo dominante si hay valores finitos
    ok = np.isfinite(periods) & np.isfinite(power)
    if np.any(ok):
        idx_max = int(np.nanargmax(np.where(ok, power, -np.inf)))
        p_best = periods[idx_max]
        pow_best = power[idx_max]
        ax.axvline(p_best, color="tab:red", ls="--", lw=1.2,
                   label=f"Mejor P = {p_best:.5f} d ({p_best * 24:.2f} h)")
        ax.scatter([p_best], [pow_best], color="tab:red", zorder=5)

    ax.set_xlabel("Periodo (días)")
    ax.set_ylabel("Potencia Lomb-Scargle")
    ax.set_title(f"Periodograma rotacional — {target_name}".strip(" —"))
    ax.grid(True, alpha=0.3)
    ax.legend()
    return ax


def plot_folded_rotation(phase_sorted, flux_sorted, harmonic_fit=None,
                         period_days=None, target_name="", ax=None):
    """
    Grafica la curva de luz rotacional plegada en fase [-0.5, 0.5]
    y, si se pasa un ajuste armónico, superpone la curva modelo.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.2))

    # Puntos plegados en fase
    ax.scatter(phase_sorted, flux_sorted, s=6, alpha=0.5,
               color="0.45", label="Datos plegados")

    # Si tenemos ajuste armónico, lo centramos también en [-0.5, 0.5] para graficarlo encima
    if harmonic_fit is not None and "dense_phase" in harmonic_fit and "dense_model" in harmonic_fit:
        p_dens = np.asarray(harmonic_fit["dense_phase"], dtype=float)
        m_dens = np.asarray(harmonic_fit["dense_model"], dtype=float)

        # Convertimos fase [0, 1) a [-0.5, 0.5) y ordenamos
        p_centered = ((p_dens + 0.5) % 1.0) - 0.5
        order = np.argsort(p_centered)
        ax.plot(p_centered[order], m_dens[order], color="tab:red", lw=2.0,
                label=f"Ajuste armónico (R² = {harmonic_fit.get('r2', np.nan):.3f})")

    titulo = f"Curva plegada — {target_name}".strip(" —")
    if period_days is not None and np.isfinite(period_days):
        titulo += f" (P = {period_days:.5f} d)"

    ax.set_xlabel("Fase rotacional")
    ax.set_ylabel("Flujo")
    ax.set_title(titulo)
    ax.grid(True, alpha=0.3)
    ax.legend()
    return ax


def plot_harmonics_comparison(harmonics_df, target_name="", ax=None):
    """
    Grafica una comparación rápida de R^2 y amplitud del modelo para P/2, P y 2P
    a partir del DataFrame devuelto por evaluate_period_harmonics.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 3.8))

    labels = harmonics_df["candidato"].astype(str).tolist()
    r2_vals = harmonics_df["r2"].to_numpy(dtype=float)

    x = np.arange(len(labels))
    ax.bar(x, r2_vals, color="tab:blue", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("R² del ajuste armónico")
    ax.set_title(f"Comparación de candidatos (P/2, P, 2P) — {target_name}".strip(" —"))
    ax.grid(True, axis="y", alpha=0.3)
    return ax
