"""Run C's global-mean diagnostics over the last ten orbits, beside THAI Ben 2.

    python thai_scalars.py [SERIES_JSON] [OUT_JSON]

Defaults: ../capsule/series.json and ../thai-comparison.json. NumPy-free;
only the run's own daily series (the fluxes the integration used) is read.

Window: the 61 daily entries with 915 < day <= 976, the last ten orbits of
6.1 days, as in THAI (Turbet et al. 2022 §II.1: "10 orbits (i.e., 61 Earth
days)"). The energy residuals have one entry fewer than ``day`` (they are
differences between days) and are aligned to the day they end on.

Bond albedo: 1 - absorbed / incident. Two incidents are given: the nominal
S/4 = 225 W m^-2 for S = 900 W m^-2, and 224.823 W m^-2, the model's Gauss
quadrature of the same illumination on this grid (recomputed from the
snapshots in the replay's evidence, ../../dev-thai-ben2-ck-layer-linear-sand-
T21L40-replay-915-976d-720s-70d991b-t4/).

THAI values: Turbet et al. (2022), PSJ 3, 211, Table 4 (Ben 2 rows, verbatim
from arXiv:2109.11457v2 HTML, checked 2026-12-18). The table states no
averaging window.
"""
import json
import pathlib
import sys

here = pathlib.Path(__file__).resolve().parent
series_path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else here.parent / "capsule/series.json"
out_path = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else here.parent / "thai-comparison.json"

S = json.loads(series_path.read_text())
day = S["day"]
idx = [i for i, d in enumerate(day) if 915 < d <= 976]
assert len(idx) == 61, len(idx)


def mean(key):
    values = S[key]
    off = len(day) - len(values)
    picked = [values[i - off] for i in idx]
    return sum(picked) / len(picked), min(picked), max(picked)


NOMINAL_INCIDENT = 225.0
QUADRATURE_INCIDENT = 224.823
ts, olr, asr, net = (mean(k)[0] for k in
                     ("mean_surface_temperature", "olr", "absorbed_stellar", "toa_net_down"))
residual = mean("system_energy_residual")
THAI = {  # Ts (K), OLR (W m^-2), planetary (Bond) albedo
    "ExoCAM": (245, 179, 0.21), "LMD-G": (242, 174, 0.22),
    "ROCKE-3D": (242, 184, 0.18), "UM": (239, 182, 0.19)}

result = {
    "window": {"days": [day[idx[0]], day[idx[-1]]], "entries": len(idx),
               "source": "series.json daily global means: the fluxes the integration used"},
    "palintropos_run_c": {
        "surface_temperature_k": ts, "olr_w_m2": olr, "absorbed_stellar_w_m2": asr,
        "toa_net_down_w_m2": net,
        "bond_albedo_nominal_incident": 1 - asr / NOMINAL_INCIDENT,
        "bond_albedo_quadrature_incident": 1 - asr / QUADRATURE_INCIDENT,
        "system_energy_residual_w_m2": {"mean": residual[0], "min": residual[1],
                                        "max": residual[2]}},
    "incident_w_m2": {"nominal": NOMINAL_INCIDENT, "quadrature": QUADRATURE_INCIDENT},
    "thai_table4_ben2": {k: {"surface_temperature_k": v[0], "olr_w_m2": v[1],
                             "albedo": v[2]} for k, v in THAI.items()},
    "thai_reference": "Turbet et al. (2022), Planet. Sci. J. 3, 211, Table 4; "
                      "doi:10.3847/PSJ/ac6cf0; arXiv:2109.11457",
}
out_path.write_text(json.dumps(result, indent=1) + "\n")
print(json.dumps(result["palintropos_run_c"], indent=1))
