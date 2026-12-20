import lightkurve as lk
import numpy as np


def _arr(x):
    """Convierte cantidades de astropy/lightkurve a arreglo float limpio."""
    return np.asarray(getattr(x, "value", x), dtype=float)


def search_neo_tpfs(target, mission=None):
    """
    Busca Target Pixel Files (TPFs) en MAST para un asteroide o NEO.
    Sirve cuando no hay curva de luz pre-extraída o quieres ver el cuadro de píxeles.
    """
    # Validamos que el nombre o designación no esté vacío
    if not target or not str(target).strip():
        raise ValueError("El nombre o designación del objeto no puede estar vacío.")

    query = str(target).strip()
    if mission:
        return lk.search_targetpixelfile(query, mission=mission)
    return lk.search_targetpixelfile(query)


def inspect_tpf_motion(tpf):
    """
    Calcula el centroide fotométrico cuadro a cuadro para ver si el objeto
    se desplaza en el detector a lo largo del tiempo (movimiento propio aparente).
    """
    # Extraemos centroides en columnas y filas (en píxeles)
    col = _arr(tpf.centroid_col)
    row = _arr(tpf.centroid_row)
    time = _arr(tpf.time.value)
    if time.ndim != 1 or col.ndim != 1 or row.ndim != 1:
        raise ValueError("El tiempo y los centroides deben ser arreglos unidimensionales.")
    if time.size != col.size or time.size != row.size:
        raise ValueError("El tiempo y los centroides deben tener el mismo tamaño.")

    # Filtramos posiciones válidas para no arrastrar cuadros corruptos
    ok = np.isfinite(time) & np.isfinite(col) & np.isfinite(row)
    time, col, row = time[ok], col[ok], row[ok]

    if len(col) < 2:
        return {
            "n_frames_validos": int(len(col)),
            "desplazamiento_col_px": np.nan,
            "desplazamiento_row_px": np.nan,
            "trayectoria_total_px": np.nan,
        }

    order = np.argsort(time)
    col, row = col[order], row[order]

    # Desplazamiento en el detector; no sustituye una determinación orbital.
    d_col = float(col[-1] - col[0])
    d_row = float(row[-1] - row[0])
    step_dist = np.sqrt(np.diff(col) ** 2 + np.diff(row) ** 2)
    total_path = float(np.sum(step_dist))

    return {
        "n_frames_validos": int(len(col)),
        "desplazamiento_col_px": d_col,
        "desplazamiento_row_px": d_row,
        "trayectoria_total_px": total_path,
    }


def extract_aperture_lightcurve(tpf, aperture_mask=None, normalize=True):
    """
    Extrae una curva de luz simple por fotometría de apertura desde un TPF.
    Si no se pasa máscara, usa una máscara por umbral (threshold_mask) del TPF.
    """
    # Si no nos dan máscara, intentamos armar una básica sobre el cuadro
    if aperture_mask is None:
        aperture_mask = tpf.create_threshold_mask(threshold=3.0, reference_pixel="center")

    lc = tpf.to_lightcurve(aperture_mask=aperture_mask).remove_nans()
    if normalize:
        lc = lc.normalize()
    return lc
