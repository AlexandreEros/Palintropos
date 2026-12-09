"""Generate src/tropoi/inputs/planets/*.toml from the NAIF text kernels.

    python tools/inputs/planets_from_naif.py NAIF_DIR OUT_DIR

NAIF_DIR holds the generic kernels, downloaded 2026-12-09:
  https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/pck00011.tpc
      sha256 3dff7b1dbeceaa01f25467767d3fa25816051c85d162d1edf04acb310ee28bb1
  https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/gm_de440.tpc
      sha256 924ddf4fb9ead9fe8a1aa55780bcabde40b09d00065d58226e24b68d8092f140
The mean radii are JPL SSD's physical-parameter tables, checked against the
pages by tools/inputs/check_jpl_tables.py. Run into an empty directory and
compare with the committed files; it reproduces them byte for byte.
"""
import re, sys, pathlib, json
naif = pathlib.Path(sys.argv[1]); out = pathlib.Path(sys.argv[2])
pck = (naif / "pck00011.tpc").read_text(); gm = (naif / "gm_de440.tpc").read_text()

def current(text, key):
    # the LAST assignment inside \begindata blocks wins in SPICE; collect only data blocks
    vals = None
    for block in re.findall(r"\\begindata(.*?)\\begintext", text, re.S):
        for m in re.finditer(rf"\b{key}\s*=\s*\(([^)]*)\)", block):
            vals = [float(x.replace("D", "E")) for x in m.group(1).split()]
    if vals is None:
        raise KeyError(key)
    return vals

# JPL SSD planets/phys_par mean radius (km), sats/phys_par mean radius (km)
MEAN_R = {"mercury": 2439.4, "venus": 6051.8, "earth": 6371.0084, "mars": 3389.50,
          "jupiter": 69911.0, "saturn": 58232.0, "uranus": 25362.0, "neptune": 24622.0,
          "moon": 1737.4, "io": 1821.49, "europa": 1560.80, "ganymede": 2631.20,
          "callisto": 2410.30, "titan": 2574.76, "titania": 788.9, "triton": 1352.60}
BODIES = [("mercury", "Mercury", 199, "sun"), ("venus", "Venus", 299, "sun"),
          ("earth", "Earth", 399, "sun"), ("mars", "Mars", 499, "sun"),
          ("jupiter", "Jupiter", 599, "sun"), ("saturn", "Saturn", 699, "sun"),
          ("uranus", "Uranus", 799, "sun"), ("neptune", "Neptune", 899, "sun"),
          ("moon", "the Moon", 301, "earth"), ("io", "Io", 501, "jupiter"),
          ("europa", "Europa", 502, "jupiter"), ("ganymede", "Ganymede", 503, "jupiter"),
          ("callisto", "Callisto", 504, "jupiter"), ("titan", "Titan", 606, "saturn"),
          ("titania", "Titania", 703, "uranus"), ("triton", "Triton", 801, "neptune")]
OLD = {399: "Earth", 301: "Moon"}
for key, name, code, primary in BODIES:
    ra = current(pck, f"BODY{code}_POLE_RA"); dec = current(pck, f"BODY{code}_POLE_DEC")
    pm = current(pck, f"BODY{code}_PM"); radii = current(pck, f"BODY{code}_RADII")
    g = current(gm, f"BODY{code}_GM")[0]
    import math
    def opt(k):
        try: return current(pck, k)
        except KeyError: return []
    angles = opt(f"BODY{code // 100}_NUT_PREC_ANGLES")
    m_ = re.search(rf"\bBODY{code // 100}_MAX_PHASE_DEGREE\s*=\s*(\d+)", pck)
    deg = int(m_.group(1)) if m_ else 1
    step = deg + 1
    th0 = [math.radians(angles[step * j]) for j in range(len(angles) // step)]
    a_ = opt(f"BODY{code}_NUT_PREC_RA"); d_ = opt(f"BODY{code}_NUT_PREC_DEC"); w_ = opt(f"BODY{code}_NUT_PREC_PM")
    ra0 = ra[0] + sum(c * math.sin(t) for c, t in zip(a_, th0))
    dec0 = dec[0] + sum(c * math.cos(t) for c, t in zip(d_, th0))
    w0 = pm[0] + sum(c * math.sin(t) for c, t in zip(w_, th0))
    periodic = any(re.search(rf"\bBODY{code}_NUT_PREC_{x}\s*=\s*\(([^)]*)\)", pck)
                   and any(float(v.replace('D','E')) != 0.0 for v in
                           re.search(rf"\bBODY{code}_NUT_PREC_{x}\s*=\s*\(([^)]*)\)", pck).group(1).split())
                   for x in ("RA", "DEC", "PM"))
    report = ("the IAU WGCCRE 2009 report (Archinal et al. 2011), which pck00011 keeps for this body "
              "because the 2015 report no longer gives it" if code in OLD else
              "the IAU WGCCRE 2015 report (Archinal et al. 2018, CMDA 130:22)")
    omitted = ["the secular drift of the pole (deg per century)"] if (ra[1] or dec[1]) else []
    if periodic:
        omitted.append("the time variation of the periodic nutation/precession terms (they are "
                       "evaluated at the epoch and included in the values above)")
    if pm[2]:
        omitted.append("the quadratic prime-meridian term")
    rot_source = (f"NAIF pck00011.tpc, BODY{code}_POLE_RA/DEC and BODY{code}_PM: {report}. "
                  "Epoch J2000 TDB (JD 2451545.0), frame ICRF; the rate is per day of 86 400 s TDB, as in "
                  "the source." + (" Not represented: " + "; ".join(omitted) + "." if omitted else ""))
    lines = ['schema = "palintropos.planet/1"', f'name = "{name}"', f'primary = "{primary}"',
             f'naif_id = {code}', "",
             "[figure]", f"mean_radius_km = {MEAN_R[key]!r}",
             f"radii_km = [{', '.join(repr(r) for r in radii)}]",
             'source = ' + json.dumps(f"mean radius (volume-equivalent sphere): JPL SSD physical parameters "
                                      f"({'planets' if primary == 'sun' else 'satellites'}), from Archinal et al. 2018; "
                                      f"triaxial radii: NAIF pck00011.tpc BODY{code}_RADII"),
             "", "[gravity]", f"gm_km3_s2 = {g!r}",
             'source = ' + json.dumps(f"NAIF gm_de440.tpc, BODY{code}_GM (DE440; the body alone, not its system)"),
             "", "[rotation]", 'frame = "ICRF"', 'epoch = "J2000 TDB"',
             f"pole_ra_deg = {round(ra0, 9)!r}", f"pole_dec_deg = {round(dec0, 9)!r}",
             f"prime_meridian_deg = {round(w0 % 360.0, 9)!r}", f"prime_meridian_rate_deg_per_day = {pm[1]!r}",
             'source = ' + json.dumps(rot_source)]
    if primary == "sun" or True:
        lines += ["", "[defaults]", 'system = "j2000"']
    (out / f"{key}.toml").write_text("\n".join(lines) + "\n")
    print(key, round(ra0,4), round(dec0,4), round(w0%360,4), "vs", ra[0], dec[0], pm[0])
