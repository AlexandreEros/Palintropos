"""Does the explicit invocation resolve to exactly what the executed one ran?

    PYTHONPATH=src python docs/radiation/evidence/<this capsule>/invocation/check.py

CPU only; no CUDA, no integration. Resolves

* the executed invocation: the named definition dev-thai-ben2-ck-layer-linear-sand
  with the 70 overrides of argv-executed.json (--continue-from and --out set aside:
  they choose where the run starts and writes, not what it computes), and
* the explicit one: radiative.toml (schema and model only) with the 73 overrides of
  sets-explicit.json (the three code defaults stated explicitly),
  where the named composition thai_ben2 and cp_temperature_k are replaced by the
  gas constant and c_p they resolve to,

and compares the resolved configuration, config_sha256 and execution
fingerprint (which names the run directory).
"""
import json, pathlib
from tropoi.run.experiment.catalog import resolve

here = pathlib.Path(__file__).resolve().parent
argv = json.loads((here / "argv-executed.json").read_text())
executed = [argv[i + 1] for i, a in enumerate(argv) if a == "--set"]
explicit = json.loads((here / "sets-explicit.json").read_text())
_, a = resolve(argv[1], executed)
_, b = resolve(str(here / "radiative.toml"), explicit)
same = {"config": a.config_dict() == b.config_dict(),
        "config_sha256": a.config_sha256() == b.config_sha256(),
        "execution_fingerprint": a.execution_fingerprint() == b.execution_fingerprint()}
print(json.dumps({"executed": {"definition": argv[1], "overrides": len(executed),
                               "config_sha256": a.config_sha256(), "run_directory": a.run_directory().name},
                  "explicit": {"document": "radiative.toml", "overrides": len(explicit),
                               "config_sha256": b.config_sha256(), "run_directory": b.run_directory().name},
                  "identical": same}, indent=1))
raise SystemExit(0 if all(same.values()) else 1)
