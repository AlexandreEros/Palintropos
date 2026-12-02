"""The existing difference between the two production paths: Radiation.fluxes
on NumPy against Radiation.fluxes on CuPy, same captured inputs.

    PYTHONPATH=src:tools/radiation_native python tools/radiation_native/probes/reference_cpu_vs_gpu.py CAPTURE OUT.json
"""
import json
import sys

import cupy as cp

import gate
from tropoi.physics.radiation.scheme import Column, LowerBoundary

info, cfg, rad, column, boundary, toa, mu0 = gate.load(sys.argv[1])
gpu = rad.fluxes(column, boundary, toa_flux=toa, mu0=mu0)
hcol = Column(cp.asnumpy(column.pressure_interfaces), cp.asnumpy(column.temperature),
              column.gravity, column.cp, latitude=cp.asnumpy(column.latitude))
hb = LowerBoundary("surface", temperature=cp.asnumpy(boundary.temperature),
                   emissivity=boundary.emissivity, albedo=boundary.albedo)
cpu = rad.fluxes(hcol, hb, toa_flux=cp.asnumpy(toa), mu0=cp.asnumpy(mu0))
res = {"capture": sys.argv[1], "source": rad.source, "provenance": gate.provenance(),
       "numpy_reference_vs_cupy_reference": {
           k: gate.compare(getattr(cpu, k), cp.asnumpy(getattr(gpu, k)), scale_axis=0)
           for k in ("lw_up", "lw_down", "sw_up", "sw_down", "heating")}}
print(json.dumps(res, indent=1))
open(sys.argv[2], "w").write(json.dumps(res, indent=1))
