"""Capture the exact arguments of ``Radiation.fluxes`` from an atmospheric state.

The native radiative transfer is gated against its Python reference on
*recorded* inputs, so the solve is isolated from the runner. A capture holds
what ``ColumnPhysics.compute`` passes to ``Radiation.fluxes``: the column
(pressure interfaces, layer temperatures, gravity, cp, latitude), the lower
boundary, and the stellar flux and zenith cosine, plus the configuration they
belong to.

    PYTHONPATH=src python tools/radiation/native/capture_inputs.py \
        --config RUN/config.json --checkpoint RUN/checkpoints/X.npz OUT.npz
    PYTHONPATH=src python tools/radiation/native/capture_inputs.py \
        --preset dev-thai-ben2-ck --steps 0 OUT.npz

With ``--checkpoint`` the archived spectral state is loaded into a model built
by THIS code from the archived configuration (no stepping), and the columns
are synthesized exactly as ``ColumnPhysicsCoupling.columns`` does. The
archive's own commit is recorded; it need not equal this one, because only
the radiation inputs are taken from it. With ``--preset`` the preset's initial
state is stepped ``--steps`` times.

THAI configurations need their k-tables on TROPOI_OPACITY_PATH.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile


def _sha(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--config", help="an archived run's config.json")
    src.add_argument("--preset")
    ap.add_argument("--checkpoint", help="checkpoint whose state is loaded")
    ap.add_argument("--set", default="{}", help="JSON of configuration fields overriding "
                    "the preset (to rebuild an archived run whose configuration this "
                    "code no longer accepts, for example a renamed insolation kind)")
    ap.add_argument("--steps", type=int, default=0, help="steps from the preset's start")
    a = ap.parse_args(argv)

    import cupy as cp
    import numpy as np
    from tropoi.physics.radiation.scheme import LowerBoundary
    from tropoi.run.radiative.config import PRESETS, RadiativeConfig
    from tropoi.run.radiative.experiment import RadiativeRun
    from tropoi.run.held_suarez.checkpoint import read_checkpoint as rc

    meta_src = {}
    if a.config:
        doc = json.loads(pathlib.Path(a.config).read_text())
        cfg = RadiativeConfig.from_dict(doc["config"])
        meta_src = {"config_file": str(a.config), "config_file_sha256": _sha(a.config),
                    "archived_config_sha256": doc.get("config_sha256"),
                    "archived_code": doc.get("code")}
    else:
        cfg = PRESETS[a.preset]()
        overrides = json.loads(a.set)
        if overrides:
            cfg = cfg.with_(**overrides)
        meta_src = {"preset": a.preset, "overrides": overrides}

    with tempfile.TemporaryDirectory() as tmp:
        run = RadiativeRun(cfg, pathlib.Path(tmp) / "run", allow_dirty=True,
                           log=lambda s: None)
        t = 0.0
        if a.checkpoint:
            arrays, meta = rc(pathlib.Path(a.checkpoint))
            x = cp.asarray(arrays["x_curr"])
            st = meta["stepper"]
            t = float(st["t"])
            run.coupling.surface_temperature = cp.asarray(arrays["surface_temperature"])
            meta_src.update(checkpoint=str(a.checkpoint), checkpoint_sha256=_sha(a.checkpoint),
                            checkpoint_step=st.get("step_count"), checkpoint_t=t,
                            checkpoint_config_sha256=meta.get("config_sha256"))
        else:
            for _ in range(a.steps):
                run.stepper.step()
            x = run.stepper.state_dict()["x_curr"]
            t = float(run.stepper.state_dict()["t"])
            meta_src.update(steps=a.steps, t=t)
        coupling = run.coupling
        phys = coupling.physics
        p_int, temperature = coupling.columns(x)
        toa = mu0 = None
        if phys.insolation is not None:
            toa, mu0 = phys.insolation(coupling.latitude, coupling.longitude, t)
        ts = coupling.surface_temperature
        boundary = ("closed" if phys.surface is None else "surface")
        out = {"pressure_interfaces": p_int, "temperature": temperature,
               "latitude": coupling.latitude, "surface_temperature": ts,
               "toa_flux": toa, "mu0": mu0}
        arrays = {k: cp.asnumpy(cp.asarray(v)) for k, v in out.items() if v is not None}
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "src"],
                                    capture_output=True, text=True).stdout.strip())
        info = {"schema": "palintropos.radiation-capture/1", "capture_commit": head,
                "capture_src_dirty": dirty, "config": cfg.to_dict(),
                "config_sha256": cfg.sha256(), "boundary": boundary,
                "gravity": phys.gravity, "cp": phys.cp,
                "emissivity": None if phys.surface is None else phys.surface.emissivity,
                "albedo": None if phys.surface is None else phys.surface.albedo,
                "cupy": cp.__version__,
                "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), **meta_src}
        np.savez(a.out, info=json.dumps(info, sort_keys=True), **arrays)
        LowerBoundary  # imported to document the contract the capture follows
        print(json.dumps({k: (v if not isinstance(v, dict) else "...") for k, v in info.items()},
                         indent=1))
        for k, v in arrays.items():
            print(k, v.shape, float(v.min()), float(v.max()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
