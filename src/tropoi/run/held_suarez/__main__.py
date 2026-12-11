"""Command line for the Held–Suarez acceptance evaluation.

    python -m tropoi.run.held_suarez report --run-dir DIR --out DIR [--reference series.npz]
                                            [--reference-config JSON] [--reference-b2 JSON]
                                            [--tier-a JSON]
    python -m tropoi.run.held_suarez verify --run-dir DIR

The run directory is one written by ``tropoi run --equations primitive-dry``
or by the retired Held–Suarez driver. Exit codes: 0 ok; 2 usage, unreadable
run or corrupt checkpoint.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[4]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tropoi.run.held_suarez")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("report")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--reference")
    p.add_argument("--reference-config",
                   default=str(REPO / "docs" / "held_suarez" / "REFERENCE_CONFIG.json"))
    p.add_argument("--reference-b2", help="default: b2.json beside --reference")
    p.add_argument("--tier-a")
    p = sub.add_parser("verify")
    p.add_argument("--run-dir", required=True)
    args = ap.parse_args(argv)

    if args.cmd == "report":
        from tropoi.run.held_suarez.report import ReportError, build_report, write_report
        b2 = args.reference_b2
        if b2 is None and args.reference:
            b2 = str(pathlib.Path(args.reference).with_name("b2.json"))
        try:
            rep = build_report(pathlib.Path(args.run_dir),
                               reference=args.reference and pathlib.Path(args.reference),
                               reference_config=pathlib.Path(args.reference_config),
                               reference_b2=b2 and pathlib.Path(b2),
                               tier_a_evidence=args.tier_a and pathlib.Path(args.tier_a))
        except ReportError as exc:
            print(f"{args.run_dir}: {exc}", file=sys.stderr)
            return 2
        j, m = write_report(rep, pathlib.Path(args.out))
        print(m.read_text(encoding="utf-8"))
        print(f"wrote {j} and {m}")
        return 0

    from tropoi.run.checkpoint import CheckpointError, list_checkpoints, read_checkpoint
    found = list_checkpoints(pathlib.Path(args.run_dir) / "checkpoints")
    if not found:
        print("no checkpoints")
        return 2
    for step, path in found:
        try:
            _, meta = read_checkpoint(path)
        except CheckpointError as exc:
            print(f"CORRUPT {path.name}: {exc}")
            return 2
        print(f"OK {path.name}: day {meta['day']}, {len(meta['arrays'])} arrays verified, "
              f"config {meta['config_sha256'][:12]}, commit {meta['code']['git_commit']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
