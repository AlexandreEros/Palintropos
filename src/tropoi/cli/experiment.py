"""``tropoi run EXPERIMENT``, ``tropoi list experiments`` and ``tropoi inspect EXPERIMENT``.

An experiment is a named definition (built in, or in a user directory) or a
path to a document (:mod:`tropoi.run.experiment`). Listing, inspection and
execution all resolve through the same catalogue, and resolution never
imports CuPy: ``--show-config`` and ``tropoi inspect`` show exactly what a
run would execute without initializing CUDA.
"""
from __future__ import annotations

import argparse
import json
import sys

__all__ = ["add_run_arguments", "add_source_arguments", "run_command", "list_experiments",
           "list_models", "inspect_experiment"]

_RUN_EXAMPLES = """\
examples:
  tropoi list experiments                     what can be run, and what each one is
  tropoi inspect held-suarez                  the resolved configuration (no CUDA)
  tropoi run rh4                              a built-in experiment
  tropoi run rh4 --set planet.rotation_period="12 h" --duration "2 d"
  tropoi run my_planet.toml                   a document of your own
  tropoi run held-suarez-smoke --out runs     checkpointed: rerun the same command to resume
  tropoi run mercury-vpw99 --set time.duration="10 d" --show-config

A document can start from another one:  extends = "earth-gray-dry"
User definitions live in the experiments/ (planets/, stars/, ...) subdirectory of
a definition root: --definitions DIR, $TROPOI_PATH, or the user data directory.
"""


def add_source_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE",
        help="Override one document value, e.g. planet.radius_m=3.4e6, "
             "time.duration=\"10 d\", physics.frictional_heating=false. Repeatable; "
             "applied after the document and its 'extends' chain.")
    parser.add_argument(
        "--definitions", action="append", default=[], metavar="DIR",
        help="A definition root (holding experiments/, planets/, stars/, surfaces/, "
             "systems/) searched before $TROPOI_PATH, the user data directory and the "
             "built-in definitions. A name defined twice is an error.")


def add_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("experiment", metavar="EXPERIMENT",
                        help="An experiment name ('tropoi list experiments') or a path to a "
                             "document (.toml or .json).")
    add_source_arguments(parser)
    parser.add_argument("--duration", metavar="DURATION",
                        help="Shorthand for --set time.duration=DURATION (seconds, or "
                             "'<number> <unit>' with s, min, h or d).")
    parser.add_argument("--out", metavar="DIR",
                        help="Base directory for results [default: the document's "
                             "output.directory, else 'runs'].")
    parser.add_argument("--show-config", action="store_true",
                        help="Print the resolved experiment and run nothing (no CUDA).")
    parser.add_argument("--until", metavar="DURATION",
                        help="Checkpointed models: stop at this model time and leave the run "
                             "resumable.")
    parser.add_argument("--max-wall-hours", type=float, metavar="H",
                        help="Checkpointed and periodic models: stop after a checkpoint "
                             "before H hours of wall time.")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="Run from a modified source tree (recorded in provenance).")
    parser.add_argument("--workers", type=int, default=1,
                        help="Airless: CPU worker processes for host-side work.")


def build_run_parser(prog: str = "tropoi run") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Run an experiment: a built-in definition, one of your own, or a "
                    "document file. 'tropoi run {bve,swe,pe,airless} --help' shows the "
                    "older per-model flag interfaces.",
        epilog=_RUN_EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_run_arguments(parser)
    return parser


def _resolve(target, args):
    from tropoi.run.experiment.catalog import resolve
    overrides = list(getattr(args, "overrides", []) or [])
    if getattr(args, "duration", None) is not None:
        overrides.append(f'time.duration="{args.duration}"')
    return resolve(target, overrides, getattr(args, "definitions", []) or [])


def describe(document, resolved) -> dict:
    return {"experiment": document.name, "model": resolved.model,
            "id": resolved.experiment_id,
            "description": document.content.get("description"),
            "sources": document.sources, "overrides": list(document.overrides),
            "document": document.content, "document_sha256": document.sha256(),
            "plan": resolved.plan, "config": resolved.config_dict(),
            "config_sha256": resolved.config_sha256()}


def run_command(argv) -> int:
    parser = build_run_parser()
    args = parser.parse_args(argv)
    from tropoi.run.experiment.document import DocumentError
    from tropoi.run.experiment.models import RunControl
    try:
        document, resolved = _resolve(args.experiment, args)
    except DocumentError as exc:
        parser.error(str(exc))
    if args.show_config:
        print(json.dumps(describe(document, resolved), indent=2, sort_keys=True, default=str))
        return 0
    print(f"experiment {document.name} ({resolved.model}): "
          f"{document.content.get('description', '')}")
    for line in resolved.summary_lines():
        print(line)
    control = RunControl(out=args.out, until=args.until, max_wall_hours=args.max_wall_hours,
                         allow_dirty=args.allow_dirty, workers=args.workers)
    from tropoi.run.experiment.record import RunDirectoryError
    try:
        return int(resolved.execute(control) or 0)
    except DocumentError as exc:
        parser.error(str(exc))
    except RunDirectoryError as exc:
        print(f"tropoi run: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        # The checkpointed runners' refusals (a modified source tree, a run
        # directory holding another experiment, a damaged checkpoint) are
        # reported as errors, not tracebacks. Their modules are already
        # imported by the run.
        from tropoi.run.held_suarez.checkpoint import CheckpointError
        from tropoi.run.held_suarez.experiment import RunError
        if not isinstance(exc, (RunError, CheckpointError)):
            raise
        print(f"tropoi run: {exc}", file=sys.stderr)
        return 2


def list_experiments(args) -> int:
    from tropoi.run.experiment.catalog import definitions, resolve
    from tropoi.run.experiment.document import DocumentError
    try:
        known = definitions(getattr(args, "definitions", []) or [])
    except DocumentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    status = 0
    width = max((len(n) for n in known), default=0)
    for name in sorted(known):
        entry = known[name]
        origin = "" if entry.builtin else f"  [{entry.path}]"
        try:
            document, resolved = resolve(name, extra=getattr(args, "definitions", []) or [])
        except DocumentError as exc:
            print(f"{name:<{width}}  INVALID: {exc}{origin}")
            status = 1
            continue
        model = resolved.model
        if args.model and model != args.model:
            continue
        description = document.content.get("description", "")
        if not args.long and len(description) > 100:
            description = description[:97].rstrip() + "..."
        print(f"{name:<{width}}  {model:<11}  {description}{origin}")
    return status


def list_models(args) -> int:
    from tropoi.run.experiment.models import MODELS
    width = max(len(n) for n in MODELS)
    for name, text in MODELS.items():
        print(f"{name:<{width}}  {text}")
    return 0


def inspect_experiment(target: str, args) -> int:
    """``tropoi inspect EXPERIMENT``: the resolved experiment, never CUDA."""
    from tropoi.run.experiment.document import DocumentError
    try:
        document, resolved = _resolve(target, args)
    except DocumentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if getattr(args, "json", False):
        print(json.dumps(describe(document, resolved), indent=2, sort_keys=True, default=str))
        return 0
    print(f"experiment: {document.name}")
    print(f"model: {resolved.model}")
    if document.content.get("description"):
        print(f"description: {document.content['description']}")
    for source in document.sources:
        kind = "built-in" if source["builtin"] else "user"
        print(f"source: {source['path']} ({kind}, sha256 {source['sha256'][:12]})")
    for text in document.overrides:
        print(f"override: {text}")
    for line in resolved.summary_lines():
        print(line)
    for key, value in resolved.plan.items():
        print(f"plan.{key}: {value}")
    print("configuration:")
    print(json.dumps(resolved.config_dict(), indent=2, sort_keys=True, default=str))
    return 0


def list_collection(collection: str, args) -> int:
    """``tropoi list planets|stars|surfaces|systems``: the definitions the
    experiment resolver finds, built-in and the user's."""
    from tropoi import inputs
    try:
        known = inputs.entries(collection, getattr(args, "definitions", []) or [])
    except inputs.InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    width = max((len(n) for n in known), default=0)
    status = 0
    for name in sorted(known):
        entry = known[name]
        origin = "" if entry.builtin else f"  [{entry.path}]"
        try:
            content, _ = inputs.read(entry.path)
        except inputs.InputError as exc:
            print(f"{name:<{width}}  INVALID: {exc}{origin}")
            status = 1
            continue
        text = content.get("name", "")
        description = content.get("description", "")
        if description and not getattr(args, "long", False) and len(description) > 80:
            description = description[:77].rstrip() + "..."
        print(f"{name:<{width}}  {text}" + (f": {description}" if description else "") + origin)
    return status


def inspect_component(kind: str, name: str, args) -> int:
    """``tropoi inspect planet|star|surface|system NAME``: the definition,
    where it comes from, and the quantities it implies. Never CUDA."""
    from tropoi import inputs
    from tropoi.run.experiment.components import derived
    from tropoi.run.experiment.document import DocumentError
    collection = {v: k for k, v in inputs.COLLECTIONS.items()}[kind]
    extra = getattr(args, "definitions", []) or []
    try:
        content, source = inputs.load(collection, name, extra)
        implied = derived(collection, source["name"] if not inputs.is_path(name) else name,
                          extra)
    except (inputs.InputError, DocumentError, KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    record = {"kind": kind, "name": source["name"], "source": source, "definition": content,
              "derived": implied}
    if getattr(args, "json", False):
        print(json.dumps(record, indent=2, sort_keys=True, default=str))
        return 0
    origin = "built-in" if source["builtin"] else "user"
    print(f"{kind}: {source['name']} ({content.get('name', '')})")
    print(f"source: {source['path']} ({origin}, sha256 {source['sha256'][:12]})")
    if content.get("description"):
        print(f"description: {content['description']}")
    print("definition:")
    print(json.dumps({k: v for k, v in content.items() if k not in ("description",)},
                     indent=2, default=str))
    print("derived:")
    print(json.dumps(implied, indent=2, default=str))
    return 0
