"""Checks, benchmarks and headless renders of the GPU viewer (``tropoi viewer``).

The viewer itself is ``tropoi.representation.visual.gpu_viewer``; this tool
drives it with the options an ordinary session does not need. It only reads
archives (through the Viewer's own manifest reader).

Subcommands:
  view      interactive window (default)
  list      archives found under the roots
  compare   the same selections through the existing Viewer and the GPU engine
  bench     per-perspective GPU frame costs, and the layout benchmark
  png       render one selection headlessly
  check     drive the window's handlers and check the display kernels
  texts     look for texts of the window that are cut off or overlap
  grids     check a .trop capsule: its arrays, gridded quantities and their window
  fields    compare the derived fields with the host's double-precision evaluation
  surfaces  compare surfaces of constant pressure with diagnostics.pe_surfaces
  overlays  compare the contours and streamlines drawn over a map with the host
  kept      compare the plots of a run rebuilt from its strongest frequencies with those of the same run rebuilt on the host
  eddies    compare zonal anomalies and eddy products with the host, and the six Held–Suarez sections with the CPU's
  periods   compare frequencies in time with the host's double-precision transforms
  clip      film a map and its lines (needs Pillow and imageio-ffmpeg)
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))        # this checkout's tropoi, installed or not

from tropoi.representation.visual.gpu_viewer.archive import describe, discover  # noqa: E402


def _archives(args):
    if args.archive:
        return [describe(a) for a in args.archive]
    return discover(args.roots or [REPO / "runs", REPO / "docs" / "runs"], args.filter)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("command", nargs="?", default="view",
                   choices=["view", "list", "compare", "bench", "png", "check", "texts", "waves", "grids", "fields", "surfaces", "overlays", "eddies", "circulation", "periods", "parallels", "kept", "compact", "clip"])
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
    p.add_argument("--display-only", action="store_true", help="only the display-stage benchmark (bench)")
    p.add_argument("--options-only", action="store_true",
                   help="only the benchmark of vertical means, p_s weights, bands and spectra (bench)")
    p.add_argument("--part", default="",
                   help="check: engine, window, or one of checks, lines, drags, focus, late, paper, switch; texts: units, paper, or any with fewer before it ('fewer', 'fewer units', 'fewer 1/2'); texts, waves: the quantities of one share, as 1/2 or 2/2 (parts can run side by side)")
    # view / png
    p.add_argument("--layout", default="strided", choices=["strided", "rearranged"])
    p.add_argument("--size", default="1360x760", help="window size (view)")
    p.add_argument("--theme", default="night", choices=["night", "instrument"], help="colours of the window (view and its checks)")
    p.add_argument("--fps", type=float, default=0.0, help="redraw target; 0 = as fast as the loop allows")
    p.add_argument("--measure", default=None,
                   help="view: comma list of perspective names (or all) to measure in the window, then exit; "
                        "append +contours for the contour display, +lines for the map's own lines")
    p.add_argument("--measure-frames", type=int, default=600)
    p.add_argument("--screenshot", help="view: save one screenshot per measured perspective (prefix)")
    p.add_argument("--sigma-scale", default="linear", choices=["linear", "log"], help="vertical display (view, png)")
    p.add_argument("--contours", action="store_true", help="filled, labelled contours (view, png)")
    p.add_argument("--lines", action="store_true",
                   help="each map's own lines: contours or streamlines (view)")
    p.add_argument("--smooth", action="store_true",
                   help="colour map interpolated along sigma, linear in ln sigma (view, png)")
    p.add_argument("--limits", help="png: LOW,HIGH colour limits (write --limits=-40,40)")
    p.add_argument("--interval", type=float, help="png: contour interval (default: a round one)")
    p.add_argument("--selection", help="png: selection JSON (the engine's language); clip: see clip.py")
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
        res = bench.run(infos, frames=args.frames, layout_only=args.layout_only, display_only=args.display_only,
                        options_only=args.options_only)
        (out / (args.json or "bench.json")).write_text(json.dumps(res, indent=1))
        return
    if args.command in ("fields", "surfaces", "overlays", "eddies", "circulation", "periods", "parallels", "kept", "compact"):
        import importlib
        lines = []
        importlib.import_module("check_" + args.command).run(_archives(args), log=lambda t: (print(t, flush=True), lines.append(t)))
        if args.json:
            (out / args.json).write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    if args.command == "clip":
        import clip
        clip.run(_archives(args)[0], json.loads(args.selection), out)
        return
    if args.command == "png":
        from tropoi.representation.visual.gpu_viewer import frames
        limits = tuple(float(v) for v in args.limits.split(",")) if args.limits else None
        if limits is not None and not (len(limits) == 2 and limits[1] > limits[0]):
            raise SystemExit("--limits needs LOW,HIGH with HIGH > LOW")
        if args.interval is not None and not args.interval > 0:
            raise SystemExit("--interval must be positive")
        frames.render_png(_archives(args)[0], json.loads(args.selection), out, layout=args.layout,
                          sigma_scale=args.sigma_scale, contour=args.contours, smooth=args.smooth, limits=limits, interval=args.interval)
        return
    from tropoi.representation.visual.gpu_viewer.window import Options
    options = Options(**{f.name: getattr(args, f.name, f.default) for f in dataclasses.fields(Options)})
    if args.command == "grids":
        import check_grids
        check_grids.run(_archives(args)[0], options, shots=out if args.screenshot else None)
        return
    if args.command == "waves":
        import check_waves
        check_waves.run(_archives(args), options, shots=out if args.screenshot else None, part=args.part)
        return
    if args.command == "texts":
        import check_window
        check_window.run_texts(_archives(args)[0], options, part=args.part)
        return
    if args.command == "check":
        import check_window
        check_window.run(_archives(args)[0], options, shots=out if args.screenshot else None, part=args.part)
        return
    from tropoi.representation.visual.gpu_viewer import window
    res = window.run(_archives(args), options)
    if res is not None and args.json:
        (out / args.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
