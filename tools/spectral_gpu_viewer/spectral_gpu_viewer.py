"""Experimental GPU explorer of saved spectral archives (BVE, SWE, PE).

Loads every saved state of one archive onto the GPU as complex64 and lets
time, sigma, latitude and longitude each take a role: horizontal axis,
vertical axis, fixed (scrub or play it) or reduced (mean, min, max), with the
existing Viewer's selection rules. Maps, sections, Hovmoeller and time-height
diagrams are all role assignments of one evaluator.

Not part of the tropoi package; nothing in src/ imports it, and it only reads
archives (through the Viewer's own manifest reader).

Subcommands:
  view      interactive window (default)
  list      archives found under the roots
  compare   the same selections through the existing Viewer and the GPU engine
  bench     per-perspective GPU frame costs, and the layout benchmark
  png       render one selection headlessly
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from archive import REPO, describe, discover  # noqa: E402


def _archives(args):
    if args.archive:
        return [describe(a) for a in args.archive]
    return discover(args.roots or [REPO / "runs", REPO / "docs" / "runs"], args.filter)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("command", nargs="?", default="view",
                   choices=["view", "list", "compare", "bench", "png"])
    p.add_argument("--archive", action="append", help="archive directory (repeatable)")
    p.add_argument("--roots", nargs="*", help="directories to search (default: runs/ and docs/runs/)")
    p.add_argument("--filter", help="substring an archive path must contain")
    p.add_argument("--out", default=str(REPO / "runs" / "spectral-gpu-viewer"),
                   help="directory for results (default: runs/spectral-gpu-viewer, git-ignored)")
    p.add_argument("--json", help="file name for results in --out")
    # compare
    p.add_argument("--quantities", help="comma-separated quantity ids (compare)")
    p.add_argument("--perspectives", help="comma-separated perspective names (compare)")
    p.add_argument("--window", type=int, default=24, help="saved states in time windows (compare)")
    # bench
    p.add_argument("--frames", type=int, default=120, help="frames per perspective (bench)")
    p.add_argument("--layout-only", action="store_true", help="only the layout benchmark (bench)")
    # view / png
    p.add_argument("--layout", default="strided", choices=["strided", "rearranged"])
    p.add_argument("--size", default="1360x760", help="window size (view)")
    p.add_argument("--fps", type=float, default=0.0, help="redraw target; 0 = as fast as the loop allows")
    p.add_argument("--measure", default=None,
                   help="view: comma list of perspective names (or all) to measure in the window, then exit")
    p.add_argument("--measure-frames", type=int, default=600)
    p.add_argument("--screenshot", help="view: save one screenshot per measured perspective (prefix)")
    p.add_argument("--selection", help="png: selection JSON (the engine's language)")
    args = p.parse_args(argv)
    out = Path(args.out)

    if args.command == "list":
        for i, a in enumerate(_archives(args)):
            print(f"{i:2d} {a.solver:3s} {a.times.size:5d} states  L={a.l_max:<3d} nlev={a.nlev:<3d} "
                  f"rows={a.rows:<4d} {a.state_bytes() / 2**20:7.1f} MiB  {a.label}")
        return
    out.mkdir(parents=True, exist_ok=True)
    if args.command == "compare":
        import compare
        infos = _archives(args)
        log_path = out / (args.json or "compare.jsonl")
        with open(log_path, "w") as f:
            def log(line):
                print(line, flush=True)
                if line.startswith("{"):
                    f.write(line + "\n")
                    f.flush()
            rows = compare.run(infos, args.quantities.split(",") if args.quantities else None,
                               window=args.window, log=log,
                               perspective_filter=args.perspectives.split(",") if args.perspectives else None)
        print(json.dumps(compare.summarize(rows), indent=1))
        return
    if args.command == "bench":
        import bench
        infos = _archives(args)
        if not args.archive:
            infos = infos[:1]                   # discovered: the largest archive
        res = bench.run(infos, frames=args.frames, layout_only=args.layout_only)
        (out / (args.json or "bench.json")).write_text(json.dumps(res, indent=1))
        return
    if args.command == "png":
        import viewer
        viewer.render_png(_archives(args)[0], json.loads(args.selection), out, layout=args.layout)
        return
    import viewer
    res = viewer.run(_archives(args), args)
    if res is not None and args.json:
        (out / args.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
