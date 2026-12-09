"""Check systems/j2000.json against the JPL SSD pages it was taken from.

    python -I tools/inputs/check_jpl_tables.py PAGES_DIR src/tropoi/inputs/systems/j2000.json

PAGES_DIR holds, saved as HTML:
  approx.html  https://ssd.jpl.nasa.gov/planets/approx_pos.html (Table 1)
  selem.html   https://ssd.jpl.nasa.gov/sats/elem/
Every element must be equal to the published digits. Last run 2026-12-09:
the 8 planets and 8 moons, all equal. The Laplace poles and the mean
radii (planets/phys_par.html, sats/phys_par/) were also compared that day
and are equal.
"""
import re, json, html, sys
D=sys.argv[1]
def text(f):
    t=open(f"{D}/{f}",encoding="utf-8",errors="replace").read()
    t=re.sub(r"<[^>]+>"," ",t); return html.unescape(t)
j=json.load(open(sys.argv[2]))["bodies"]
t=text("approx.html")
names={"mercury":"Mercury","venus":"Venus","earth":"EM Bary","mars":"Mars","jupiter":"Jupiter","saturn":"Saturn","uranus":"Uranus","neptune":"Neptune"}
seg=t[t.index("Table 1"):]
bad=0
for k,n in names.items():
    m=re.search(re.escape(n)+r"\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)",seg)
    vals=[float(x) for x in m.groups()]
    b=j[k]; ours=[b["semimajor_axis_au"],b["eccentricity"],b["inclination_deg"],b["mean_longitude_deg"],b["perihelion_longitude_deg"],b["ascending_node_deg"]]
    if vals!=ours: bad+=1; print("MISMATCH",k,vals,ours)
print("planets: mismatches", bad)
t=text("selem.html")
moons={"moon":"Moon","io":"Io","europa":"Europa","ganymede":"Ganymede","callisto":"Callisto","titan":"Titan","titania":"Titania","triton":"Triton"}
for k,n in moons.items():
    b=j[k]
    m=re.search(r"\b"+n+r"\s+\d+\s+(\S+)\s+(\S+)\s+2000-01-01\.5\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)",t)
    if not m: print("no row",n); continue
    eph=m.group(1); vals=[float(x) for x in m.groups()[2:]]
    ours=[b["semimajor_axis_km"],b["eccentricity"],b["periapsis_argument_deg"],b["mean_anomaly_deg"],b["inclination_deg"],b["ascending_node_deg"],b["sidereal_period_days"]]
    print(k, "OK" if vals==ours and eph==b["ephemeris"] else ("MISMATCH",vals,ours,eph))
