"""An explicit equivalent of a radiative capsule's recorded invocation.

    PYTHONPATH=<checkout of the capsule's commit>/src \\
        python tools/evidence/explicit_invocation.py CAPSULE [--write DIR]

CPU only: it resolves configurations and runs nothing. Run it against a
checkout of the commit that produced the capsule (its ``invocations.jsonl``
records it); the script refuses another commit, because what a definition
resolves to belongs to its commit.

It reads the invocation that created the run (the first line of
``invocations.jsonl``: a named definition and its ``--set`` overrides) and
builds an explicit equivalent:

* the named definition is replaced by a two-line document holding only the
  schema and ``model = "radiative"`` (``radiative.toml``), because
  ``tropoi run`` cannot select a model without one; that document holds no
  scientific or numerical value;
* every value of the merged document becomes a ``--set`` override, and the
  experiment id, which a named definition takes from its name, is stated
  as ``id``;
* a named gas mixture (``atmosphere.composition`` with
  ``cp_temperature_k``) is replaced by the gas constant and c_p it resolves
  to;
* every configuration field left to a code default is stated, where the
  document can state it: ``physics.convection = false``,
  ``physics.drag = false``, ``output.statistics_window``, and the
  substrate's ``surface.newton_max_iterations``.

Both invocations are resolved. The script compares the resolved
configuration, ``config_sha256`` and the execution fingerprint (which names
the run directory) with each other and with the capsule's recorded
``config_sha256``. It exits 0 only if all agree and no code default is left.

With ``--write DIR`` it writes ``radiative.toml``, ``sets-explicit.json``,
``command-explicit.txt`` and ``equivalence.json`` to DIR. The capsule's own
records of the executed command are never modified.

This is the owner's temporary accommodation for historical capsules
(18 Dec 2026), not an amendment to docs/REPRODUCIBILITY.md.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import platform
import shlex
import sys

BLANK = 'schema = "palintropos.experiment/1"\nmodel = "radiative"\n'
SKIP = ("schema", "model", "description", "extends")


def _toml(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k} = {_toml(v)}" for k, v in value.items()) + "}"
    raise TypeError(f"cannot write {value!r} as TOML")


def _leaves(value, prefix=""):
    """Every leaf of a document as (dotted key, TOML value); lists whole."""
    if isinstance(value, dict) and value:
        for key, item in value.items():
            yield from _leaves(item, f"{prefix}.{key}" if prefix else key)
    else:
        yield prefix, _toml(value)


def _resolve_spying(catalog_resolve, target, overrides):
    """Resolve, recording which RadiativeConfig fields were passed (the rest
    come from code defaults)."""
    import tropoi.run.radiative.config as rc
    original, passed = rc.RadiativeConfig, set()

    class Spy(original):
        def __init__(self, **kw):
            passed.update(kw)
            super().__init__(**kw)

    rc.RadiativeConfig = Spy
    try:
        document, resolved = catalog_resolve(target, overrides)
    finally:
        rc.RadiativeConfig = original
    import dataclasses
    defaulted = [f.name for f in dataclasses.fields(original) if f.name not in passed]
    return document, resolved, defaulted


#: How a defaulted configuration field is stated in a document.
def _off(key):
    return lambda v: (key, "false") if v is None else None


def _plain(key):
    return lambda v: None if v is None else (key, _toml(v))


_DEFAULT_SPELLINGS = {
    "convection": _off("physics.convection"),
    "drag": _off("physics.drag"),
    "sponge": _off("physics.sponge"),
    "mean_last_days": lambda v: ("output.statistics_window", f'"{int(v)} d"'),
    "t_ref": _plain("integration.t_ref"),
    "raw_nu": _plain("integration.raw_nu"),
    "raw_alpha": _plain("integration.raw_alpha"),
    "damping_scheme": _plain("integration.damping_scheme"),
    "hyperdiffusion_order": _plain("integration.hyperdiffusion_order"),
    "hyperdiffusion_efold_days":
        lambda v: None if v is None else ("integration.hyperdiffusion_efold", f'"{v!r} d"'),
    "internal_heat_flux": _plain("physics.internal_heat_flux_w_m2"),
    "perturbation_wind": _plain("initial.perturbation_wind_m_s"),
    "perturbation_lmax": _plain("initial.perturbation_lmax"),
    "seed": _plain("initial.seed"),
    "keep_checkpoints": _plain("output.keep_checkpoints"),
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("capsule", type=pathlib.Path)
    ap.add_argument("--write", type=pathlib.Path, default=None)
    args = ap.parse_args(argv)

    from tropoi.run.experiment.catalog import resolve
    from tropoi.run.held_suarez.experiment import code_identity

    capsule = args.capsule.resolve()
    record = json.loads((capsule / "invocations.jsonl").read_text().splitlines()[0])
    recorded_sha = json.loads((capsule / "config.json").read_text())["config_sha256"]
    exp_file = capsule / "experiment.json"
    recorded_exec = (json.loads(exp_file.read_text()).get("execution_sha256")
                     if exp_file.is_file() else None)
    code = code_identity()
    if code.get("git_commit") != record["code"]["git_commit"] or code.get("git_dirty"):
        print(f"REFUSED: this checkout is {code}; the capsule was produced by "
              f"{record['code']}. Check out that commit (clean) and point PYTHONPATH at it.")
        return 2

    executed = list(record["overrides"])
    document, a, a_defaulted = _resolve_spying(resolve, record["definition"], executed)
    cfg = a.config

    # a named definition takes its experiment id from its name; state it
    sets = [] if "id" in document.content else [f"id={_toml(cfg.experiment_id)}"]
    for key, value in _leaves({k: v for k, v in document.content.items() if k not in SKIP}):
        if key in ("atmosphere.composition", "atmosphere.cp_temperature_k"):
            continue
        sets.append(f"{key}={value}")
    replaced = {}
    if "composition" in (document.content.get("atmosphere") or {}):
        replaced = {"atmosphere.composition": document.content["atmosphere"]["composition"],
                    "atmosphere.cp_temperature_k":
                        document.content["atmosphere"].get("cp_temperature_k")}
        sets.append(f"atmosphere.gas_constant_j_kg_k={cfg.gas_constant!r}")
        sets.append(f"atmosphere.cp_j_kg_k={cfg.cp!r}")
    stated, unstated = {}, []
    for name in a_defaulted:
        spell = _DEFAULT_SPELLINGS.get(name)
        pair = spell(getattr(cfg, name)) if spell else None
        if pair is None:
            unstated.append(name)
            continue
        sets.append(f"{pair[0]}={pair[1]}")
        stated[name] = f"{pair[0]}={pair[1]}"
    surface = (document.content.get("surface") or {})
    if surface.get("kind") == "conductive" and "newton_max_iterations" not in surface:
        n = int(cfg.surface["max_iterations"])
        sets.append(f"surface.newton_max_iterations={n}")
        stated["surface.max_iterations"] = f"surface.newton_max_iterations={n}"

    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        blank = pathlib.Path(tmp) / "radiative.toml"
        blank.write_text(BLANK)
        _, b, b_defaulted = _resolve_spying(resolve, str(blank), sets)

    ca, cb = a.config_dict(), b.config_dict()
    differing = sorted(k for k in set(ca) | set(cb) if ca.get(k) != cb.get(k))
    same = {"config": ca == cb,
            "config_sha256": a.config_sha256() == b.config_sha256(),
            "execution_fingerprint": a.execution_fingerprint() == b.execution_fingerprint(),
            "executed_matches_capsule": a.config_sha256() == recorded_sha
                                        and recorded_exec in (None, a.execution_fingerprint()),
            "no_code_default_left": not b_defaulted}
    result = {
        "capsule": capsule.name,
        "checked_at": {"git_commit": code["git_commit"], "python": platform.python_version()},
        "recorded": {"definition": record["definition"], "overrides": executed,
                     "config_sha256": recorded_sha, "execution_sha256": recorded_exec},
        "executed": {"config_sha256": a.config_sha256(),
                     "execution_fingerprint": a.execution_fingerprint(),
                     "run_directory": a.run_directory().name,
                     "code_defaults": a_defaulted},
        "explicit": {"document": "radiative.toml", "overrides": len(sets),
                     "config_sha256": b.config_sha256(),
                     "execution_fingerprint": b.execution_fingerprint(),
                     "run_directory": b.run_directory().name,
                     "code_defaults": b_defaulted,
                     "replaced_preset": replaced, "stated_defaults": stated,
                     "defaults_not_expressible": unstated},
        "identical": same,
        "differing_fields": differing,
    }
    print(json.dumps(result, indent=1))
    if args.write:
        out = args.write
        out.mkdir(parents=True, exist_ok=True)
        (out / "radiative.toml").write_text(BLANK)
        (out / "sets-explicit.json").write_text(json.dumps(sets, indent=1) + "\n")
        cmd = ["tropoi", "run", "radiative.toml"]
        for s in sets:
            cmd += ["--set", s]
        cmd += ["--out", "runs"]
        (out / "command-explicit.txt").write_text(
            " \\\n  ".join(shlex.quote(x) for x in cmd) + "\n")
        (out / "equivalence.json").write_text(json.dumps(result, indent=1) + "\n")
    return 0 if all(same.values()) and not unstated else 1


if __name__ == "__main__":
    sys.exit(main())
