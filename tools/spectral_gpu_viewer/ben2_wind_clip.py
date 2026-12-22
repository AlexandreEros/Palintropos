"""Render the Ben 2 run C reference wind clip.

From a checkout with Palintropos installed and ffmpeg on PATH:
    python tools/spectral_gpu_viewer/ben2_wind_clip.py RUN/states fields-d976/grid.npz winds.mp4
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates
from tropoi.spatial.transforms.host_synthesis import synthesize_latlon, synthesize_wind_latlon

LAT = np.arange(-88., 89., 2)
LON = np.arange(0., 360., 2)
L, R, T, B = 80, 1200, 162, 660
SIZE = (1280, 800)
MAP = (R-L, B-T)
LIGHT, QUIET = '#f1eee1', '#a4b7bd'
palette = LinearSegmentedColormap.from_list('z', [
    '#ef9b51', '#af6944', '#614540', '#263444', '#17313e', '#186271', '#379f99', '#92d8c1'])
LUT = np.uint8(255 * palette(np.linspace(0, 1, 256))[:, :3])


def wind_lines(u, v):
    """Trace short instantaneous streamlines from fixed geographic positions."""
    rows = np.linspace(-76, 76, 15)
    x = np.concatenate([np.arange(0, 360, 12) + 3 + 5*(i % 2) for i in range(len(rows))])
    start = np.array((x, np.repeat(rows, 30)))

    def direction(x, y):
        coords = np.array([np.clip((y+88)/2, 0, len(LAT)-1), (x % 360)/2])
        east = map_coordinates(u, coords, order=1, mode='grid-wrap')
        north = map_coordinates(v, coords, order=1, mode='grid-wrap')
        east = east / np.maximum(.12, np.cos(np.radians(y)))
        return np.stack((east, north)) / np.maximum(.3, np.hypot(east, north))

    def trace(sign):
        p = start
        points = [p]
        for _ in range(23):
            mid = p + sign*.33*direction(*p)
            p = p + sign*.66*direction(*mid)
            points.append(p)
        return np.array(points)

    return np.concatenate((trace(-1)[:0:-1], trace(1))).transpose(2, 0, 1)


def draw_winds(u, v):
    overlay = Image.new('RGBA', (2*MAP[0], 2*MAP[1]))
    brush = ImageDraw.Draw(overlay)
    for j, line in enumerate(wind_lines(u, v)):
        x, y = line.T
        xy = 2*np.column_stack(((x % 360)*MAP[0]/360, (80-y)*MAP[1]/160))
        for segment in np.split(xy, np.where(abs(np.diff(x % 360)) > 180)[0]+1):
            if len(segment) > 1:
                brush.line([tuple(p) for p in segment], fill=(236,245,227,195), width=3)
        if j % 2 == 0:
            dx, dy = xy[31]-xy[30]
            length = np.hypot(dx, dy)
            if .01 < length < 20:
                dx, dy = dx/length, dy/length
                cx, cy = xy[31]
                brush.polygon([(cx+4*dx,cy+4*dy), (cx-6*dx-3.5*dy,cy-6*dy+3.5*dx),
                               (cx-6*dx+3.5*dy,cy-6*dy-3.5*dx)], fill=(245,247,230,200))
    return overlay.resize(MAP, Image.Resampling.LANCZOS)


def render(field, day, sigma, caption, fonts):
    u, v, z = field
    periodic = np.column_stack([z, z[:, 0]])
    raster = Image.fromarray(periodic.astype('float32')).resize(
        MAP, Image.Resampling.BICUBIC, box=(.5,4.5,len(LON)+.5,84.5)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    base = Image.new('RGB', SIZE, '#101b23')
    base.paste(Image.fromarray(LUT[np.uint8(np.clip((np.array(raster)+4)/8*255,0,255))]), (L,T))
    draw = ImageDraw.Draw(base)
    def sx(x):
        return L+x*MAP[0]/360
    def sy(y):
        return T+(80-y)*MAP[1]/160
    for x in range(0,361,90):
        draw.line((sx(x),T,sx(x),B),fill='#506269')
    for y in [-60,-30,0,30,60]:
        draw.line((L,sy(y),R,sy(y)),fill='#506269')
    overlay = draw_winds(u,v)
    base.paste(overlay,(L,T),overlay)
    def label(x,y,s,size,fill=LIGHT,anchor='la'):
        draw.text((x,y),s,font=fonts[size],fill=fill,anchor=anchor)
    label(L,24,'P A L I N T R O P O S     /     P L A N E T A R Y   A T M O S P H E R E S',15,'#88d4c3')
    label(L,54,'Simulated winds on TRAPPIST-1e',37)
    label(L,116,'THAI Ben 2   /   Run C',20,QUIET)
    label(R,116,f'Day {day:.1f}     ·     σ = {sigma:.5f}',20,anchor='ra')
    for x,name in [(0,'0°'),(90,'90°E'),(180,'180°'),(270,'90°W'),(360,'0°')]:
        label(sx(x),B+7,name,15,QUIET,'ma')
    for y,name in [(60,'60°N'),(0,'0°'),(-60,'60°S')]:
        label(L-10,sy(y),name,15,QUIET,'rm')
    label(L,708,caption,22)
    label(L,750,'Lines follow the horizontal wind. Arrowheads show direction.',17,QUIET)
    label(1035,700,'Relative vorticity  (10⁻⁵ s⁻¹)',17,anchor='ma')
    base.paste(Image.fromarray(np.repeat(LUT[None,:,:],8,axis=0)).resize((330,8)),(870,730))
    for x,name in [(870,'−4'),(1035,'0'),(1200,'+4')]:
        label(x,745,name,15,QUIET,'ma')
    return base


def field(state, k):
    u,v = synthesize_wind_latlon(state[k],state[k+40],5798000,LAT,LON)
    return np.stack((u,v,synthesize_latlon(state[k],LAT,LON)*1e5))


def blend(seq,p):
    j = min(int(p), len(seq)-2)
    w = p-j
    return (1-w)*seq[j] + w*seq[j+1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('states','grid','output'):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    evidence = root/'docs/radiation/evidence/dev-thai-ben2-ck-layer-linear-sand-T21L40-976d-720s-sponge-d85f607-t4'
    manifest = json.loads((evidence/'capsule-sha256.json').read_text())['files']
    steps = np.arange(115412,117121,122)
    days = steps/120
    with np.load(args.grid) as grid:
        sigma = grid['sigma']
    seq = []
    for step in steps:
        f = args.states/f'state-s{step:07d}.npy'
        if hashlib.sha256(f.read_bytes()).hexdigest() != manifest['states/'+f.name]:
            raise ValueError(f'Snapshot checksum mismatch: {f}')
        state = np.load(f)
        seq.append(field(state,39))
    levels = [field(state,k) for k in range(40)]
    fonts = {s:ImageFont.truetype(font_manager.findfont('DejaVu Serif' if s==37 else 'DejaVu Sans'),s)
             for s in [15,17,20,22,37]}
    command = ['ffmpeg','-loglevel','error','-n','-f','rawvideo','-pixel_format','rgb24',
               '-video_size','1280x800','-framerate','20','-i','-','-c:v','libx264','-crf','18',
               '-pix_fmt','yuv420p','-movflags','+faststart',str(args.output)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
        for frame in range(268):
            if frame < 110:
                p = min(frame/99,1)*(len(seq)-1)
                img = render(blend(seq,p),np.interp(p,np.arange(len(seq)),days),sigma[39],
                             'Time advances at a fixed level',fonts)
            else:
                p = 39*(1-min((frame-110)/145,1))
                sig = np.exp(np.interp(p,np.arange(40),np.log(sigma)))
                img = render(blend(levels,p),days[-1],sig,
                             'Day 976 held fixed · rising through the atmosphere',fonts)
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('ffmpeg failed')


if __name__ == '__main__':
    main()
