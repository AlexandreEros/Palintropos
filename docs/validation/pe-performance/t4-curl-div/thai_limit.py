"""How far the THAI profiling case runs before its radiation refuses a layer
outside the k-table, in the checkout this is run from.

    python thai_limit.py OUT.json [MAX_STEPS]

Writes the step at which the case stopped, the message, and the hash of the
state every 50 steps and at the end.
"""
import hashlib
import importlib.util
import json
import pathlib
import subprocess
import sys
import tempfile

sys.path[:0] = ["src", "."]
spec = importlib.util.spec_from_file_location("pp", "tools/colab/pe_profile.py")
pp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pp)

out, most = pathlib.Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 760
doc = {"head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True).stdout.strip(), "stopped_at_step": None, "states": {}}
with tempfile.TemporaryDirectory() as tmp:
    run, _ = pp.build("thai-ck-t21", pathlib.Path(tmp) / "run")

    def digest():
        return hashlib.sha256(run.stepper.state.get().tobytes()).hexdigest()
    for i in range(1, most + 1):
        try:
            run.stepper.step()
        except ValueError as exc:
            doc["stopped_at_step"], doc["message"] = i, str(exc)
            doc["states"][f"before {i}"] = digest()
            break
        if i % 50 == 0:
            doc["states"][str(i)] = digest()
out.write_text(json.dumps(doc, indent=1))
print(json.dumps(doc, indent=1))
