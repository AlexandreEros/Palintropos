"""Scratch (not in the repository): numerical evidence for the batched
boundary-layer wind synthesis on production grids. Run from the branch
checkout: PYTHONPATH=src:. python /content/wind_evidence.py OUT"""
import importlib.util, json, os, pathlib, sys, time, warnings
sys.path[:0] = ["src", ".", "tests", "/content"]
import numpy as np, cupy as cp
spec = importlib.util.spec_from_file_location("pe_case", "/content/pe_case.py"); pc = importlib.util.module_from_spec(spec); spec.loader.exec_module(pc)
spec = importlib.util.spec_from_file_location("tw", "tests/test_boundary_layer_winds.py"); tw = importlib.util.module_from_spec(spec); spec.loader.exec_module(tw)
out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)

def compare(run, coeffs):
    bl, m = run.boundary_layer, run.model
    sh = m._ps.sh; K = m.nlev
    n = sh.l_max + 1; nb = n * (n + 1) // 2
    g_syn, g3 = tw._gamma(2 * nb + 2), tw._gamma(3); absorb = 1.0 + tw._gamma(nb + 1)
    coslat = m._ps.coslat.reshape(1, -1)
    u_b, v_b = bl._winds(coeffs); u_r, v_r = bl._winds_reference(coeffs)
    psi_lam, psi_snt = m._stack_derivs(m._inv_laplacian(coeffs[0:K]))
    chi_lam, chi_snt = m._stack_derivs(m._inv_laplacian(coeffs[K:2 * K]))
    A = {k: tw._abs_synthesis(sh, c) * absorb for k, c in (("psi_lam", psi_lam), ("psi_snt", psi_snt), ("chi_lam", chi_lam), ("chi_snt", chi_snt))}
    E = {k: 6.0 * g_syn * a for k, a in A.items()}; grow = 1.0 + 3.0 * g_syn
    bu = ((E["psi_snt"] / m.R + E["chi_lam"]) + 2 * g3 * grow * (A["psi_snt"] / m.R + A["chi_lam"])) / coslat
    bv = ((E["psi_lam"] + E["chi_snt"] / m.R) + 2 * g3 * grow * (A["psi_lam"] + A["chi_snt"] / m.R)) / coslat
    du, dv = cp.abs(u_b - u_r), cp.abs(v_b - v_r)
    # whole boundary-layer tendency, batched winds against reference winds
    st = bl.state_dict(); w = 2.0 * run.cfg.dt
    t_b = bl(coeffs, 0.0, w); bl.load_state_dict(st)
    orig = bl._winds; bl._winds = bl._winds_reference
    try:
        t_r = bl(coeffs, 0.0, w)
    finally:
        bl._winds = orig; bl.load_state_dict(st)
    dt_ = cp.abs(t_b - t_r)
    return {"bitwise_equal_u": bool((u_b == u_r).all()), "bitwise_equal_v": bool((v_b == v_r).all()),
            "max_abs_du": float(du.max()), "max_abs_dv": float(dv.max()),
            "max_ratio_du_to_bound": float((du / bu).max()), "max_ratio_dv_to_bound": float((dv / bv).max()),
            "all_within_bound": bool((du <= bu).all() and (dv <= bv).all()),
            "max_abs_u": float(cp.abs(u_r).max()), "max_abs_v": float(cp.abs(v_r).max()),
            "max_bound_u": float(bu.max()), "max_bound_v": float(bv.max()),
            "gamma_2nb_plus_2": g_syn, "n_basis": nb, "levels": K, "points": int(coslat.size),
            "tendency_bitwise_equal": bool((t_b == t_r).all()),
            "tendency_max_abs_difference": float(dt_.max()), "tendency_max_abs": float(cp.abs(t_r).max()),
            "tendency_max_relative_difference": float(dt_.max() / cp.abs(t_r).max())}

doc = {"commit": os.popen("git rev-parse HEAD").read().strip(), "cupy": cp.__version__, "device": pc.pp.rp.device(), "cases": {}}
for case, evaluator in (("mars-bl-t21", "separable"), ("mars-bl-t42", "separable"), ("thai-ck-t21", "separable"), ("mars-bl-t21", "dense")):
    os.environ["TROPOI_SH_BACKEND"] = evaluator
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        run, kind = pc.build(case, out / "scratch" / f"{case}-{evaluator}-{int(time.time())}")
    sh = run.model._ps.sh
    rec = {"evaluator": evaluator, "product_sh": type(sh).__name__, "config_sha256": run.cfg.sha256(),
           "l_max": sh.l_max}
    for seed in (0, 1):
        rec[f"random_red_spectrum_seed{seed}"] = compare(run, tw._state(run, seed))
    spd = run.cfg.steps_per_day
    t = time.time()
    for _ in range(spd):
        run.stepper.step()
    cp.cuda.Device().synchronize()
    rec["spun_up"] = {"steps": spd, "seconds": time.time() - t, **compare(run, run.stepper.state.copy())}
    doc["cases"][f"{case}-{evaluator}"] = rec
    print(case, evaluator, json.dumps({k: (v if not isinstance(v, dict) else {kk: v[kk] for kk in ("bitwise_equal_u","max_ratio_du_to_bound","max_ratio_dv_to_bound","all_within_bound","tendency_max_relative_difference")}) for k, v in rec.items()}), flush=True)
    del run; cp.get_default_memory_pool().free_all_blocks()
(out / "wind-evidence.json").write_text(json.dumps(doc, indent=1, sort_keys=True))
print("EVIDENCE_DONE")
