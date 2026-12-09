"""Check systems/j2000.json against the JPL SSD pages it was taken from.

    python -I tools/inputs/check_jpl_tables.py PAGES_DIR src/tropoi/inputs/systems/j2000.json

PAGES_DIR holds, saved as HTML:
  approx.html  https://ssd.jpl.nasa.gov/planets/approx_pos.html (Table 1)
  selem.html   https://ssd.jpl.nasa.gov/sats/elem/
Every element must be equal to the published digits. Last run 2026-12-09:
the 8 planets and 8 moons, all equal. The Laplace poles and the mean
radii (planets/phys_par.html, sats/phys_par/) were also compared that day
and are equal.
"""

import html
import json
import re
import sys
from pathlib import Path

PLANETS = {"mercury": "Mercury", "venus": "Venus", "earth": "EM Bary", "mars": "Mars",
           "jupiter": "Jupiter", "saturn": "Saturn", "uranus": "Uranus", "neptune": "Neptune"}
PLANET_FIELDS = ("semimajor_axis_au", "eccentricity", "inclination_deg", "mean_longitude_deg",
                 "perihelion_longitude_deg", "ascending_node_deg")
MOONS = {"moon": "Moon", "io": "Io", "europa": "Europa", "ganymede": "Ganymede",
         "callisto": "Callisto", "titan": "Titan", "titania": "Titania", "triton": "Triton"}
MOON_FIELDS = ("semimajor_axis_km", "eccentricity", "periapsis_argument_deg", "mean_anomaly_deg",
               "inclination_deg", "ascending_node_deg", "sidereal_period_days")
NUMBER = r"\s+([-\d.]+)"


def page_text(path: Path) -> str:
    raw = path.read_text(encoding="utf-8", errors="replace")
    return html.unescape(re.sub(r"<[^>]+>", " ", raw))


def compare(name: str, fields, published, catalogue) -> list[str]:
    return [f"{name}.{field}" for field, value in zip(fields, published)
            if value != catalogue[field]]


def main(pages: Path, catalogue_path: Path) -> int:
    bodies = json.loads(catalogue_path.read_text())["bodies"]
    problems: list[str] = []
    table = page_text(pages / "approx.html")
    table = table[table.index("Table 1"):]
    for key, row in PLANETS.items():
        match = re.search(re.escape(row) + NUMBER * len(PLANET_FIELDS), table)
        if match is None:
            problems.append(f"{key}: no row")
            continue
        problems += compare(key, PLANET_FIELDS, [float(x) for x in match.groups()], bodies[key])
    table = page_text(pages / "selem.html")
    for key, row in MOONS.items():
        match = re.search(r"\b" + row + r"\s+\d+\s+(\S+)\s+\S+\s+2000-01-01\.5"
                          + NUMBER * len(MOON_FIELDS), table)
        if match is None:
            problems.append(f"{key}: no row")
            continue
        if match.group(1) != bodies[key]["ephemeris"]:
            problems.append(f"{key}.ephemeris")
        problems += compare(key, MOON_FIELDS, [float(x) for x in match.groups()[1:]], bodies[key])
    checked = len(PLANETS) + len(MOONS)
    print(f"{checked} bodies checked; differing fields: {', '.join(problems) or 'none'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
