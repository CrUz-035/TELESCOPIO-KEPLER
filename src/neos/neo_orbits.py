"""Orbital classification and catalog-based hazard screening for near-Earth objects."""

import json
import math
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen


SBDB_API_URL = "https://ssd-api.jpl.nasa.gov/sbdb.api"
EARTH_PERIHELION_AU = 0.983
EARTH_APHELION_AU = 1.017
NEO_PERIHELION_LIMIT_AU = 1.3
PHA_MOID_LIMIT_AU = 0.05
PHA_ABSOLUTE_MAGNITUDE_LIMIT = 22.0


def _number(value, field_name):
    """Convert optional SBDB values to finite floats, rejecting malformed data."""
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"El valor de {field_name} no es numérico: {value!r}.") from exc
    if not math.isfinite(number):
        raise ValueError(f"El valor de {field_name} debe ser finito.")
    return number


def classify_neo_orbit(semimajor_axis_au, eccentricity):
    """Classify an elliptical orbit using the standard Atira/Aten/Apollo/Amor limits."""
    a = _number(semimajor_axis_au, "a")
    e = _number(eccentricity, "e")
    if a is None or a <= 0:
        raise ValueError("El semieje mayor debe ser positivo.")
    if e is None or e < 0 or e >= 1:
        raise ValueError("La excentricidad debe estar en el intervalo [0, 1).")

    perihelion = a * (1.0 - e)
    aphelion = a * (1.0 + e)
    if a < 1.0:
        return "Atira" if aphelion < EARTH_PERIHELION_AU else "Aten"
    if perihelion <= EARTH_APHELION_AU:
        return "Apollo"
    if perihelion < NEO_PERIHELION_LIMIT_AU:
        return "Amor"
    return "Fuera de las clases NEO"


def summarize_sbdb_response(response):
    """Extract orbital elements and JPL's PHA screen from an SBDB API response."""
    if not isinstance(response, dict):
        raise ValueError("La respuesta de SBDB debe ser un objeto JSON.")
    if response.get("error"):
        raise RuntimeError(f"SBDB devolvió un error: {response['error']}")

    obj = response.get("object")
    orbit = response.get("orbit")
    if not isinstance(obj, dict) or not isinstance(orbit, dict):
        raise ValueError("La respuesta de SBDB no contiene los datos de objeto y órbita.")

    raw_elements = orbit.get("elements")
    if not isinstance(raw_elements, list):
        raise ValueError("La respuesta de SBDB no contiene una lista de elementos orbitales.")
    elements = {
        item.get("name"): item.get("value")
        for item in raw_elements
        if isinstance(item, dict) and item.get("name")
    }
    a = _number(elements.get("a"), "a")
    e = _number(elements.get("e"), "e")
    inclination = _number(elements.get("i"), "i")
    orbital_period = _number(elements.get("per"), "per")
    if a is None or e is None:
        raise ValueError("SBDB no proporcionó los elementos orbitales a y e.")

    q = a * (1.0 - e)
    big_q = a * (1.0 + e)
    moid = _number(orbit.get("moid"), "MOID")
    h_magnitude = None
    physical_parameters = response.get("phys_par") or []
    if not isinstance(physical_parameters, list):
        raise ValueError("La respuesta de SBDB contiene parámetros físicos no válidos.")
    for parameter in physical_parameters:
        if isinstance(parameter, dict) and parameter.get("name") == "H":
            h_magnitude = _number(parameter.get("value"), "H")
            break

    raw_pha = obj.get("pha", response.get("pha"))
    if isinstance(raw_pha, bool):
        pha = raw_pha
        pha_source = "JPL SBDB"
    elif isinstance(raw_pha, str) and raw_pha.strip().lower() in ("y", "yes", "true"):
        pha = True
        pha_source = "JPL SBDB"
    elif isinstance(raw_pha, str) and raw_pha.strip().lower() in ("n", "no", "false"):
        pha = False
        pha_source = "JPL SBDB"
    elif moid is not None and h_magnitude is not None:
        pha = moid <= PHA_MOID_LIMIT_AU and h_magnitude <= PHA_ABSOLUTE_MAGNITUDE_LIMIT
        pha_source = "Criterio MOID/H de JPL"
    else:
        pha = None
        pha_source = "No disponible"

    orbit_class = orbit.get("class") or obj.get("orbit_class")
    if isinstance(orbit_class, dict):
        orbit_class = orbit_class.get("name")
    if isinstance(orbit_class, str):
        orbit_class = orbit_class.strip()
    computed_class = classify_neo_orbit(a, e)

    return {
        "target": obj.get("fullname") or obj.get("des") or obj.get("name"),
        "spkid": obj.get("spkid"),
        "orbital_class_jpl": orbit_class,
        "neo_group": computed_class,
        "semimajor_axis_au": a,
        "eccentricity": e,
        "inclination_deg": inclination,
        "orbital_period_d": orbital_period,
        "perihelion_au": q,
        "aphelion_au": big_q,
        "moid_au": moid,
        "absolute_magnitude_h": h_magnitude,
        "potentially_hazardous": pha,
        "hazard_flag_source": pha_source,
        "hazard_note": (
            "La clasificación PHA es un filtro de seguimiento, no una probabilidad "
            "de impacto ni una predicción de colisión."
        ),
    }


def fetch_neo_orbit(target, timeout=20):
    """Fetch orbital data from NASA/JPL SBDB and return a normalized summary."""
    if not isinstance(target, str) or not target.strip():
        raise ValueError("El nombre o designación del objeto no puede estar vacío.")
    if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout debe ser un número positivo y finito.")

    query = urlencode({
        "sstr": target.strip(),
        "alt-des": "true",
        "full-prec": "true",
        "phys-par": "true",
    })
    try:
        with urlopen(f"{SBDB_API_URL}?{query}", timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        raise RuntimeError(f"SBDB respondió con HTTP {exc.code}.") from exc
    except URLError as exc:
        raise RuntimeError(f"No se pudo consultar NASA/JPL SBDB: {exc.reason}.") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("SBDB devolvió una respuesta que no es JSON válido.") from exc

    return summarize_sbdb_response(data)
