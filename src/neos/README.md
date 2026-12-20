# Segunda parte: objetos cercanos a la Tierra (NEOs)

Este paquete amplía el trabajo fotométrico del primer reporte con herramientas
para caracterizar NEOs: búsqueda de curvas de luz en MAST, estimación de periodos
de rotación, inspección de desplazamientos sobre el detector y consulta de
elementos orbitales y del indicador PHA en la base SBDB de NASA/JPL.

## Alcance e interpretación

- `neo_analysis.py` limpia curvas de luz y estima periodos rotacionales con
  Lomb–Scargle. La inspección de armónicos ayuda a reconocer ambigüedades entre
  el periodo de rotación y la mitad/doble de ese periodo.
- `neo_spectra.py` normaliza reflectancias relativas provistas por el usuario y
  mide la pendiente lineal en una banda visible. Se debe partir de espectros
  corregidos por el espectro solar; la pendiente no asigna por sí sola una clase
  taxonómica.
- `neo_tpf.py` permite consultar Target Pixel Files (TPFs), extraer una curva de
  luz por apertura y medir el desplazamiento del centroide en píxeles. Ese
  desplazamiento describe el movimiento aparente en el detector; **no** es una
  órbita ni reemplaza observaciones astrométricas.
- `neo_orbits.py` consulta NASA/JPL Small-Body Database (SBDB), devuelve los
  elementos orbitales publicados y clasifica la órbita como Atira, Aten, Apollo
  o Amor. El indicador PHA es el del catálogo cuando está disponible; si falta,
  solo se calcula cuando SBDB proporciona tanto H como MOID, usando H ≤ 22 y
  MOID ≤ 0.05 au.

La etiqueta PHA sirve como filtro de seguimiento de defensa planetaria, no como
probabilidad de impacto ni pronóstico de colisión. Para estimar riesgo de
impacto se requieren soluciones orbitales y análisis de incertidumbre
especializados. Las curvas de luz proporcionan información fotométrica. El
paquete no descarga espectros de archivo ni asigna clases taxonómicas; sí
caracteriza reflectancias relativas que se le entregan directamente mediante
`neo_spectra.py`.

## Ejemplo

Ejecuta desde la raíz del repositorio:

```python
from src.neos.neo_analysis import (
    download_neo_lightcurve,
    prepare_neo_lightcurve,
    compute_rotational_periodogram,
    build_neo_summary,
)
from src.neos.neo_orbits import fetch_neo_orbit

target = "2007 TU24"
orbit = fetch_neo_orbit(target)
print(orbit)

light_curve = download_neo_lightcurve(target, mission="TESS")
light_curve.plot()

time, flux, flux_err = prepare_neo_lightcurve(light_curve)
periodogram, period_summary = compute_rotational_periodogram(
    time, flux, flux_err=flux_err
)
summary, details = build_neo_summary(
    target, "TESS", time, flux, flux_err=flux_err, periodogram=periodogram
)
```

Las búsquedas en MAST y SBDB requieren conexión a Internet; los cálculos sobre
datos ya disponibles y las pruebas unitarias no consultan esos servicios.
Ejecuta las pruebas desde la raíz del repositorio con:

```text
python -m unittest src.neos.test_neo
```

Para comprobar la consulta orbital en vivo (requiere Internet):

```text
python -m src.neos.probando
```
