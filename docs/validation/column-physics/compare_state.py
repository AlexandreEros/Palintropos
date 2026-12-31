# Old and new column physics on the real day-900 Mars state: the boundary layer's tendency and the convective target.
import importlib.util, pathlib, sys, tempfile, time
sys.path[:0] = ["src", "."]
import cupy as cp, numpy as np
s = importlib.util.spec_from_file_location("ps", "tools/mars_precision/profile_step.py"); ps = importlib.util.module_from_spec(s); s.loader.exec_module(ps)
OLD = "/home/user/Projects/Palintropos-marsprec/src/tropoi/"
def old(path, name):
    s = importlib.util.spec_from_file_location(name, OLD + path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
obl = old("temporal/tendencies/boundary_layer.py", "obl"); ocv = old("physics/convection.py", "ocv")
import tropoi.temporal.tendencies.boundary_layer as nbl, tropoi.physics.convection as ncv
rec = {}
def tap(mod, cls, meth, oldf, key):
    new = getattr(cls, meth)
    def f(self, *a, **k):
        if key not in rec:
            b = {n: (v.copy() if isinstance(v, cp.ndarray) else v) for n, v in self.__dict__.items()}
            o = oldf(self, *a, **k); self.__dict__.update(b); r = new(self, *a, **k); rec[key] = (o, r); return r
        return new(self, *a, **k)
    setattr(cls, meth, f)
for n in ("__call__", "tendency"):
    if n in nbl.BoundaryLayerDiffusion.__dict__: tap(nbl, nbl.BoundaryLayerDiffusion, n, getattr(obl.BoundaryLayerDiffusion, n), "bl." + n)
tap(ncv, ncv.DryConvectiveAdjustment, "adjust", ocv.DryConvectiveAdjustment.adjust, "conv")
with tempfile.TemporaryDirectory() as d:
    r = ps.build(pathlib.Path(sys.argv[1]), d, "double", None); st = r.stepper
    for _ in range(2): st.step()
def flat(x): return [x] if isinstance(x, cp.ndarray) else [y for z in x for y in flat(z)] if isinstance(x, (tuple, list)) else []
for k, (o, n) in rec.items():
    for a, b in zip(flat(o), flat(n)):
        a, b = a.get(), b.get(); K = a.shape[0] // 3 if a.dtype.kind == "c" else a.shape[0]
        print(k, a.shape, a.dtype, "max|old| %.3e  max|new-old| %.3e  by block" % (abs(a).max(), abs(a - b).max()), ["%.1e/%.1e" % (abs(a[i:i+K]-b[i:i+K]).max(), abs(a[i:i+K]).max()) for i in range(0, a.shape[0], K)])
