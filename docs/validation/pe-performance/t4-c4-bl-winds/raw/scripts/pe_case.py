"""Scratch shim (not in the repository): runs tools/colab/pe_profile.py
unchanged, adding Mars boundary-layer cases. Run from a checkout's root:
    PYTHONPATH=src:. python pe_case.py OUT MODE CASE
"""
import importlib.util, sys
sys.path[:0] = ["src", "."]
spec = importlib.util.spec_from_file_location("pe_profile", "tools/colab/pe_profile.py")
pp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pp)
_build = pp.build
pp.STEPS["mars"] = 36

def build(case, run_dir):
    if case.startswith("mars-bl-"):
        from tropoi.run.radiative.experiment import RadiativeRun
        from tropoi.run.radiative.config import PRESETS
        res = case.split("-")[-1]
        cfg = PRESETS["dev-mars-gray-flat-bl"]()
        if res != "t21":
            cfg = cfg.with_(experiment_id=f"{cfg.experiment_id}-{res}", **pp.rp.RESOLUTIONS[res])
        return RadiativeRun(cfg, run_dir, allow_dirty=True, log=lambda s: None), "mars"
    return _build(case, run_dir)

pp.build = build
if __name__ == "__main__":
    sys.exit(pp.main(sys.argv[1:]))
