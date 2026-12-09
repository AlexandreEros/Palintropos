"""``python -m tropoi.run.airless {show-config,run} --config FILE [--steps N | --duration
SECONDS]``, also ``tropoi run airless [--show-config] ...``: replay a saved airless
configuration (a run's config.json) exactly as saved.

New airless experiments are built from definitions: ``tropoi run mercury-vpw99``
(``--set`` to change any value), or a document of one's own.

Runs execute on CUDA (CuPy); there is no CPU fallback. CPU execution is for
verification: the hidden ``--device cpu`` or
``TROPOI_EXECUTION=cpu-verification`` (:mod:`tropoi.run.execution`).

Without ``--steps``/``--duration`` a run iterates cycles until periodic or a
cycle limit (``AirlessRun.run``). With one of them it is a finite transient
at the production timestep that stops at that point (``AirlessRun.run_transient``).
"""
from __future__ import annotations

import argparse
import json
import sys

from tropoi.run.airless.config import load_config_document


def add_arguments(ap):
    """The options shared by ``python -m tropoi.run.airless`` and ``tropoi run airless``."""
    ap.add_argument("--config", metavar="FILE", required=True,
                    help="saved configuration JSON: the configuration itself or an "
                         "envelope holding it under \"config\" (e.g. a run's config.json); "
                         "used exactly as saved")
    ap.add_argument("--out")
    stop = ap.add_mutually_exclusive_group()
    stop.add_argument("--steps", type=int,
                      help="finite transient: this many steps at dt = cycle_s/cycle_steps "
                           "from the initial state, then stop (no periodicity test)")
    stop.add_argument("--duration", type=float, metavar="SECONDS",
                      help="finite transient: run until this simulated time (the first step "
                           "reaching it); the actual final time is reported")
    ap.add_argument("--workers", type=int, default=1,
                    help="worker processes (blocks of columns); 1 per GPU")
    # Runs execute on CUDA. CPU execution is for verification (tests/README.md):
    # --device cpu or TROPOI_EXECUTION=cpu-verification; hidden from --help.
    ap.add_argument("--device", choices=("cuda", "cpu"), help=argparse.SUPPRESS)
    ap.add_argument("--max-wall-s", type=float)
    ap.add_argument("--allow-dirty", action="store_true")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tropoi.run.airless")
    ap.add_argument("command", choices=("show-config", "run"))
    add_arguments(ap)
    return execute(ap.parse_args(argv), ap)


def execute(args, ap) -> int:
    """Show or run the configured experiment (``args.command``)."""
    if not args.config.strip():
        ap.error("--config needs a file path")
    try:
        cfg, source_info = load_config_document(args.config)
    except (OSError, ValueError) as exc:
        ap.error(f"--config {args.config}: {exc}")
    transient = args.steps is not None or args.duration is not None
    if transient and args.max_wall_s is not None:
        ap.error("a transient stops at --steps/--duration; --max-wall-s applies to periodic runs")
    plan = None
    if transient:
        from tropoi.run.airless.experiment import transient_steps
        try:
            steps, request = transient_steps(cfg, steps=args.steps, duration_s=args.duration)
        except ValueError as exc:
            ap.error(str(exc))
        plan = {"mode": "transient", **request}
    if args.command == "show-config":
        out = {"config": cfg.to_dict(), "config_sha256": cfg.sha256()}
        if source_info is not None:
            out["config_source"] = source_info
        if plan is not None:
            out["run_plan"] = plan
        print(json.dumps(out, indent=1))
        return 0
    if not args.out:
        ap.error("run needs --out")
    from tropoi.run.airless.experiment import AirlessRun
    from tropoi.run.execution import ExecutionError, resolve_backend
    try:
        backend = resolve_backend(device=args.device)
    except ExecutionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    run = AirlessRun(cfg, args.out, workers=args.workers, backend=backend,
                     allow_dirty=args.allow_dirty, config_source=source_info)
    if transient:
        result = run.run_transient(steps, request=request)
    else:
        result = run.run(max_wall_s=args.max_wall_s)
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
