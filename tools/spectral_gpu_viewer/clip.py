"""Film a map and its lines with the GPU viewer's own renderer.

    run.sh clip --archive RUN.trop --selection '{"quantity": "wind_speed", "seconds": 24}' --out DIR

``--selection`` takes: quantity; sigma (a level surface, PE runs; 0.5 by default); seconds, for which time plays
through every saved state, blended linearly between them; sweep, seconds for which the last state is
then held while sigma moves to sweep_to; title, subtitle and name. One colour scale holds for the whole
clip. Needs Pillow and imageio-ffmpeg on PYTHONPATH, which Palintropos itself does not use.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import cupy as cp
import numpy as np

from tropoi.representation.visual.gpu_viewer import contours, display, overlays
from tropoi.representation.visual.gpu_viewer.archive import GpuArchive
from tropoi.representation.visual.gpu_viewer.clock import Clock
from tropoi.representation.visual.gpu_viewer.engine import QUANTITIES, Engine, has_vertical
from tropoi.representation.visual.gpu_viewer.strokes import LineLayer
from tropoi.representation.visual.gpu_viewer.frames import colours
from tropoi.representation.visual.gpu_viewer.theme import colour_map

SIZE, MAP, AT, FPS = (1920, 1080), (1740, 870), (100, 118), 30
GROUND, TEXT, QUIET = "#0b1117", "#f1eee1", "#93a7ae"


class Film:
    def __init__(self, info, want):
        self.info, self.want, self.q, self.clock = info, want, QUANTITIES[want["quantity"]], Clock(info.sky)
        self.arch = GpuArchive(info, log=lambda *_: None)
        self.eng = Engine(self.arch)
        self.layer = LineLayer(self.eng, *MAP, scale=1.6)
        self.rgba = cp.empty(MAP[::-1], cp.uint32)
        self.sheet = cp.empty(contours.sheet_shape(*MAP), cp.int32)
        self.levels = has_vertical(info, self.q)
        self.sigma = want.get("sigma", 0.5)
        self.lay = display.build(info, self.selection(0.0, self.sigma), *MAP)
        self.at = [cp.asarray(self.lay[k]) for k in ("ix", "iy")]
        self.lut = colour_map(colours(self.q.id, self.q.signed))
        self.lut_d = cp.asarray(self.lut)
        self.hill = None
        if info.terrain.known and not info.terrain.flat:
            ground = dict(self.selection(0.0, self.sigma), quantity="terrain", vertical=dict(role="none"))
            self.hill = (ground, self.eng.evaluate(ground, self.lay["points"])[0] - 250.0)

    def selection(self, state, sigma):
        return dict(quantity=self.q.id, time=dict(role="fixed", index=float(state)),
                    vertical=dict(role="fixed", sigma=float(sigma)) if self.levels else dict(role="none"),
                    latitude=dict(role="y"), longitude=dict(role="x"))

    def schedule(self):
        """(state, sigma) of every frame."""
        last, w = self.info.times.size - 1, self.want
        out = [(p, self.sigma) for p in np.linspace(0, last, int(FPS * w.get("seconds", 20)))]
        if self.levels and w.get("sweep"):
            t = np.linspace(0, 1, int(FPS * w["sweep"]))
            t = t * t * (3 - 2 * t)
            out += [(last, np.exp((1 - x) * np.log(self.sigma) + x * np.log(w["sweep_to"]))) for x in t]
        return out

    def limits(self, frames):
        near = lambda s: self.info.full_levels[np.argmin(np.abs(np.log(self.info.full_levels / s)))]  # noqa: E731
        seen = [self.layer.extremes(self.selection(0.0, s), self.q.id)
                for s in ({near(s) for _, s in frames} if self.levels else (None,))]
        lo, hi = min(a for a, _ in seen), max(b for _, b in seen)
        if self.q.signed:
            hi = max(abs(lo), abs(hi))
            lo = -hi
        return (0.0 if self.q.id == "wind_speed" else lo), hi

    def frame(self, state, sigma, limits):
        sel = self.selection(state, sigma)
        values, _ = self.eng.evaluate(sel, self.lay["points"], interpolate_time=True)
        self.eng.present(values, *self.at, self.rgba, lut=self.lut_d,
                         limits=limits, signed=self.q.signed)
        if self.hill:
            self.layer.contours(self.hill[1], 1.0, 500.0, self.hill[0], self.lay, self.rgba, self.sheet)
        legend, step = self.layer.draw(sel, self.lay, values, self.rgba, self.sheet, True, 1.0 / FPS)
        host = self.eng.fetch(self.rgba)
        if step:
            contours.stamp(host, self.eng.fetch(self.sheet), step)
        return host[::-1], legend

    def page(self, limits):
        """The still parts of the picture: frame, axes, titles and colour bar."""
        from PIL import Image, ImageDraw
        img = Image.new("RGB", SIZE, GROUND)
        d, (x0, y0), (w, h) = ImageDraw.Draw(img), AT, MAP
        text = self.text = lambda xy, s, size, fill=TEXT, anchor="la", dd=d: dd.text(xy, s, font=font(size), fill=fill, anchor=anchor)
        text((x0, 26), "P A L I N T R O P O S", 17, "#88d4c3")
        text((x0, 54), self.want.get("title", self.info.run_id), 38)
        for lon in range(-180, 181, 60):
            x = x0 + (lon + 180) / 360 * w
            d.line((x, y0 + h, x, y0 + h + 6), fill=QUIET)
            text((x, y0 + h + 10), f"{abs(lon)}°" + ("" if lon in (0, 180, -180) else "E" if lon > 0 else "W"), 17, QUIET, "ma")
        for lat in range(-60, 61, 30):
            y = y0 + (90 - lat) / 180 * h
            d.line((x0 - 6, y, x0, y), fill=QUIET)
            text((x0 - 12, y), f"{abs(lat)}°" + ("" if lat == 0 else "N" if lat > 0 else "S"), 17, QUIET, "rm")
        n, (lo, hi) = 420, limits
        bar = self.lut[np.linspace(0, self.lut.size - 1, n).round().astype(int)]
        rgb = np.stack([bar & 255, bar >> 8 & 255, bar >> 16 & 255], -1).astype(np.uint8)
        x = x0 + w - n
        img.paste(Image.fromarray(np.repeat(rgb[None], 12, 0)), (x, 1046))
        text((x - 14, 1052), f"{self.q.name} ({self.q.units})", 18, anchor="rm")
        for px, s in display.value_ticks(lo, hi, n, 5):
            text((x + px, 1041), s, 15, QUIET, "mb")
        return img

    def shoot(self, out: Path, log):
        import imageio_ffmpeg
        from PIL import Image, ImageDraw
        frames = self.schedule()
        limits = self.limits(frames)
        page, text = self.page(limits), None
        name = out / f"{self.want.get('name', self.info.solver + '-' + self.q.id)}.mp4"
        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20",
               "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(name)]
        stills = {int(f * (len(frames) - 1)) for f in self.want.get("stills", (0.6,))}
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as pipe:
            for i, (state, sigma) in enumerate(frames):
                host, legend = self.frame(state, sigma, limits)
                img = page.copy()
                img.paste(Image.fromarray(np.ascontiguousarray(host).view(np.uint8).reshape(*host.shape, 4)[..., :3]), AT)
                d = ImageDraw.Draw(img)
                text = lambda xy, s, size, fill=TEXT, anchor="la": self.text(xy, s, size, fill, anchor, d)  # noqa: E731
                at = np.interp(state, np.arange(self.info.times.size), self.info.times)
                text((AT[0] + MAP[0], 98), self.clock.text(at) + (f"     σ = {sigma:.3f}" if self.levels else ""), 26, anchor="rs")
                text((AT[0], 1052), self.want.get("subtitle", legend[:1].upper() + legend[1:]), 18, QUIET, "lm")
                if i in stills:
                    img.save(name.with_name(f"{name.stem}-{i:04d}.png"))
                pipe.stdin.write(img.tobytes())
            pipe.stdin.close()
            if pipe.wait():
                raise SystemExit("the encoder failed")
        log(f"wrote {name}: {len(frames)} frames, {len(frames) / FPS:.1f} s, limits {limits[0]:.4g} to {limits[1]:.4g} {self.q.units}")


def font(size, cache={}):                                                    # noqa: B006
    from PIL import ImageFont
    if size not in cache:
        cache[size] = ImageFont.truetype("DejaVuSerif.ttf" if size > 30 else "DejaVuSans.ttf", size)
    return cache[size]


def run(info, want, out, log=print):
    if want["quantity"] not in overlays.LINES:
        raise SystemExit(f"a clip needs a quantity with lines: {', '.join(overlays.LINES)}")
    Film(info, want).shoot(Path(out), log)
