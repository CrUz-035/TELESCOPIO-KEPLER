import matplotlib.pyplot as plt
from src.neos.neo_analysis import (
    search_neo_lightcurves,
    prepare_neo_lightcurve,
    compute_rotational_periodogram,
    evaluate_period_harmonics,
    build_neo_summary,
)

# 1. Cambia el nombre/designación por un asteroide o NEO que quieras probar
TARGET = "1831 Nicholson"
MISSION = None  # Puedes poner "K2" o "TESS", o dejar None para buscar

# 2. Buscamos curvas de luz en MAST
search = search_neo_lightcurves(TARGET, mission=MISSION)
print("Resultados encontrados:", len(search))
print(search)

if len(search) > 0:
    # Descargamos la primera curva disponible como prueba rápida
    lc = search[0].download()

    # 3. Limpiamos y ordenamos los datos
    t, f, ferr = prepare_neo_lightcurve(lc)

    # 4. Calculamos el periodograma rotacional (Lomb-Scargle)
    pg, pg_summary = compute_rotational_periodogram(t, f, flux_err=ferr)
    print("\nResumen del periodograma:")
    for k, v in pg_summary.items():
        print(f"  {k}: {v}")

    # 5. Revisamos armónicos P/2, P y 2P + ajuste armónico
    harmonics_df = evaluate_period_harmonics(t, f, pg, n_harmonics=2)
    print("\nComparación de armónicos (P/2, P, 2P):")
    print(harmonics_df.to_string(index=False))

    # 6. Construimos el resumen general
    summary_df, _ = build_neo_summary(TARGET, MISSION, t, f, flux_err=ferr, periodogram=pg)
    print("\nResumen estructurado:")
    print(summary_df.T)

    # 7. Graficamos rápido para ver si hace sentido
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    pg.plot(ax=axes[0], view="period")
    axes[0].set_title(f"Lomb-Scargle: {TARGET}")

    best_p = pg_summary["best_period_d"]
    folded_lc = lc.remove_nans().fold(period=best_p)
    folded_lc.scatter(ax=axes[1], s=4, alpha=0.6)
    axes[1].set_title(f"Plegada a P = {best_p:.5f} d")

    plt.tight_layout()
    plt.show()
