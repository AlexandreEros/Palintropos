"""Output of other climate models as .gcm files, on small synthetic files in each model's own layout."""
import json
import zipfile

import numpy as np
import pytest

from tropoi.representation.archive import external
from tropoi.representation.archive.external import External, ExternalError, import_netcdf

netCDF4 = pytest.importorskip("netCDF4")
S, K = 5, 4
rng = np.random.default_rng(3)


def field(*shape, low=0.0, high=1.0):
    return (low + (high - low) * rng.random(shape)).astype("f4")


def put(ds, name, dims, values, **attrs):
    fill = attrs.pop("_FillValue", None)
    v = ds.createVariable(name, np.asarray(values).dtype, dims, fill_value=fill)
    v.set_auto_maskandscale(False)
    v.setncatts(attrs)
    v[...] = values


def create(path, dims, model="NETCDF3_64BIT_OFFSET", record="time"):
    ds = netCDF4.Dataset(path, "w", format=model)
    for n, size in dims.items():
        ds.createDimension(n, None if n == record else size)
    return ds


def exocam(d):
    p = d / "cam.nc"
    lat = np.linspace(-90, 90, 6)
    with create(p, dict(time=S, lev=K, lat=6, lon=8)) as ds:
        ds.setncatts(dict(source="CAM", number=np.float32(0.1)))
        put(ds, "time", ("time",), 47450.25 + 0.25 * np.arange(S), units="days since 0001-01-01 00:00:00", calendar="noleap")
        put(ds, "lat", ("lat",), lat)
        put(ds, "lon", ("lon",), np.arange(8) * 45.0)
        put(ds, "gw", ("lat",), np.array([0.1, 0.4, 0.5, 0.5, 0.4, 0.1]))
        put(ds, "hyam", ("lev",), np.array([0.01, 0.1, 0.05, 0.0]))
        put(ds, "hybm", ("lev",), np.array([0.0, 0.2, 0.6, 0.99]))
        put(ds, "P0", (), np.array(1e5), units="Pa")
        put(ds, "label", ("lon",), np.array(list(b"abcdefgh"), "u1").view("S1"))
        for n in ("T", "U", "V"):
            put(ds, n, ("time", "lev", "lat", "lon"), field(S, K, 6, 8, high=250.0), units="K")
        for n in ("PS", "TS", "FLNT", "FSNT"):
            put(ds, n, ("time", "lat", "lon"), field(S, 6, 8, low=9e4 if n == "PS" else 0, high=1e5 if n == "PS" else 300))
        put(ds, "FDSTOA", ("time", "lat", "lon"), field(S, 6, 8, low=300, high=400))
    return [p]


def lmdg(d):
    p = d / "lmd.nc"
    with create(p, dict(Time=S, altitude=K, latitude=5, longitude=9), "NETCDF3_CLASSIC", "Time") as ds:
        put(ds, "Time", ("Time",), (0.25 * np.arange(1, S + 1)).astype("f4"), units="days since 0000-00-0 00:00:00")
        put(ds, "latitude", ("latitude",), np.linspace(90, -90, 5))
        put(ds, "longitude", ("longitude",), np.linspace(-180, 180, 9))
        put(ds, "aire", ("latitude", "longitude"), np.repeat(np.array([1.0, 3, 4, 3, 1])[:, None], 9, 1))
        put(ds, "aps", ("altitude",), np.zeros(K))
        put(ds, "bps", ("altitude",), np.array([0.9, 0.6, 0.3, 0.1]))
        cyclic = lambda x: np.concatenate([x, x[..., :1]], -1).astype("f8")  # noqa: E731
        for n in ("temp", "u", "v"):
            put(ds, n, ("Time", "altitude", "latitude", "longitude"), cyclic(field(S, K, 5, 8, high=99)))
        put(ds, "p", ("Time", "altitude", "latitude", "longitude"),
            cyclic(np.array([9e4, 6e4, 3e4, 1e4])[None, :, None, None] + field(S, K, 5, 8)))
        for n in ("tsurf", "ps", "ASR", "OLR"):
            put(ds, n, ("Time", "latitude", "longitude"), cyclic(field(S, 5, 8, high=300)))
        put(ds, "ISR", ("Time", "latitude", "longitude"), cyclic(field(S, 5, 8, low=300, high=400)))
    return [p]


def rocke3d(d, clouds=0):
    out = []
    names = dict(aij=("tgrnd", "p_surf"), rij=("olrcs", "lwcrf_toa", "swup_toa_clrsky", "incsw_toa"), aijl=("p_3d", "t", "u", "v"))
    for part, fields in names.items():
        out.append(d / f"r_{part}.nc")
        with create(out[-1], dict(time=S, level=K, lat=5, lon=8)) as ds:
            put(ds, "time", ("time",), 5.27e8 + 21082.0 * np.arange(S), units="seconds")
            put(ds, "lat", ("lat",), np.linspace(-90, 90, 5).astype("f4"))
            put(ds, "lon", ("lon",), (np.arange(8) * 45.0 - 157.5).astype("f4"))
            put(ds, "axyp", ("lat", "lon"), np.repeat(np.array([1, 3, 4, 3, 1], "f4")[:, None], 8, 1))
            for n in fields:
                if part != "aijl":
                    low, high = dict(tgrnd=(-90, 50), lwcrf_toa=(0, clouds), incsw_toa=(300, 400)).get(n, (100, 200))
                    put(ds, n, ("time", "lat", "lon"), field(S, 5, 8, low=low, high=high))
                else:
                    base = np.array([1000, 600, 300, 10], "f4")[None, :, None, None] if n == "p_3d" else 0
                    put(ds, n, ("time", "level", "lat", "lon"), (base + field(S, K, 5, 8)).astype("f4"))
    return out


def um(d):
    p = d / "um.nc"
    lat, lon = np.array([-67.5, -22.5, 22.5, 67.5], "f4"), np.arange(6, dtype="f4") * 60 + 30
    dims = dict(hourly=S, hourly_rad=S, rho=K, theta=K, latitude_t=4, latitude_cu=4, latitude_cv=5,
                longitude_t=6, longitude_cu=6, longitude_cv=6, b=2)
    with create(p, dims, "NETCDF4_CLASSIC", "hourly") as ds:
        for n in ("hourly", "hourly_rad"):
            put(ds, n, (n,), (86401 + 6 * np.arange(S)).astype("f4"), units="hours since 2004-05-13 09:00:00")
        for n, x in (("latitude_t", lat), ("latitude_cu", lat), ("latitude_cv", np.linspace(-90, 90, 5, dtype="f4"))):
            put(ds, n, (n,), x)
            put(ds, n + "_bounds", (n, "b"), np.stack([x - 22.5, x + 22.5], -1))
        for n, x in (("longitude_t", lon), ("longitude_cu", lon - 30), ("longitude_cv", lon)):
            put(ds, n, (n,), x)
        four = lambda n, lev, j, i, x: put(ds, "STASH_" + n, ("hourly", lev, j, i), x, _FillValue=np.float32(-2.0**30))  # noqa: E731
        base = np.array([9e4, 5e4, 2e4, 1e2], "f4")[None, :, None, None]
        four("m01s16i004", "theta", "latitude_t", "longitude_t", field(S, K, 4, 6, high=250))
        four("m01s00i408", "theta", "latitude_t", "longitude_t", base + field(S, K, 4, 6))
        four("m01s00i407", "rho", "latitude_t", "longitude_t", base * 1.1 + field(S, K, 4, 6))
        # u = cos(lon), v = latitude / 90: known at the centres
        four("m01s00i002", "rho", "latitude_cu", "longitude_cu",
             np.broadcast_to(np.cos(np.radians(lon - 30)), (S, K, 4, 6)).astype("f4"))
        four("m01s00i003", "rho", "latitude_cv", "longitude_cv",
             np.broadcast_to((np.linspace(-1, 1, 5))[:, None], (S, K, 5, 6)).astype("f4"))
        for n in ("m01s00i024", "m01s01i205", "m01s01i207", "m01s02i205"):
            put(ds, "STASH_" + n, ("hourly_rad" if "s02" in n else "hourly", "latitude_t", "longitude_t"), field(S, 4, 6, low=n.endswith("207")))
    return [p]


MAKE = dict(exocam=exocam, lmdg=lmdg, rocke3d=rocke3d, um=um)


@pytest.fixture(params=MAKE)
def made(request, tmp_path):
    sources = MAKE[request.param](tmp_path)
    out = tmp_path / f"{request.param}.gcm"
    return request.param, sources, out, import_netcdf(sources, out, title="A test")


def whole(x, q):
    return np.concatenate(list(x.quantity(q, 2)))


def test_every_native_value_and_attribute_is_kept(made):
    name, sources, out, meta = made
    assert meta["layout"] == name and meta["restartable"] is False
    count = 0
    with External(out) as x:
        assert x.verify() == len(x.meta["variables"])
        for s, described in zip(sources, x.meta["sources"]):
            with netCDF4.Dataset(s) as ds:
                ds.set_auto_maskandscale(False)
                ds.set_auto_chartostring(False)
                assert {k: v["size"] for k, v in described["dimensions"].items()} == {k: len(d) for k, d in ds.dimensions.items()}
                assert set(described["attributes"]) == set(ds.ncattrs())
                for n, var in ds.variables.items():
                    kept, native = x.meta["variables"][f"{s.stem}/{n}"], np.asarray(var[...])
                    got = x.array(f"{s.stem}/{n}")
                    assert got.dtype == native.dtype.newbyteorder("=") and got.shape == native.shape
                    assert got.tobytes() == native.astype(got.dtype).tobytes()
                    assert tuple(kept["dimensions"]) == var.dimensions
                    for a in var.ncattrs():
                        back, original = external.attribute(kept["attributes"][a]), var.getncattr(a)
                        assert np.array_equal(back, original) and np.asarray(back).dtype.kind == np.asarray(original).dtype.kind
                    count += 1
    assert count == len(meta["variables"])


def test_quantities_are_the_native_variables_in_si_units_from_the_top(made):
    name, sources, out, meta = made
    ds = {}
    for s in sources:
        with netCDF4.Dataset(s) as d:
            d.set_auto_maskandscale(False)
            ds.update({n: np.asarray(v[...], dtype="f8") for n, v in d.variables.items() if v.dtype.kind in "fiu"})
    with External(out) as x:
        T, ts, lw, net = (whole(x, q) for q in ("temperature", "surface_temperature", "lw_up", "net_down"))
        p, wind, u, v = (whole(x, q) for q in ("pressure", "wind_speed", "u", "v"))
        down, up = whole(x, "sw_down"), whole(x, "sw_up")
    assert (np.diff(p.mean((0, 2, 3))) > 0).all()                      # from the top down
    np.testing.assert_allclose(net, down - up - lw, atol=1e-9)
    if name == "exocam":
        np.testing.assert_array_equal(T, ds["T"])
        np.testing.assert_allclose(p, (ds["hyam"] * ds["P0"])[:, None, None] + ds["hybm"][:, None, None] * ds["PS"][:, None])
        np.testing.assert_array_equal(net[:, 0], ds["FSNT"] - ds["FLNT"])
    elif name == "lmdg":
        np.testing.assert_array_equal(T, ds["temp"][:, ::-1, :, :-1])
        np.testing.assert_array_equal(lw[:, 0], ds["OLR"][..., :-1])
    elif name == "rocke3d":
        np.testing.assert_array_equal(T, ds["t"][:, ::-1])
        np.testing.assert_allclose(ts[:, 0], ds["tgrnd"] + 273.15)
        np.testing.assert_allclose(p, ds["p_3d"][:, ::-1] * 100)
        np.testing.assert_allclose(lw[:, 0], ds["olrcs"] - ds["lwcrf_toa"])
    else:                                       # averaged to the centres from either side
        lon = np.radians(meta["display"]["grids"]["wind"]["longitudes"])
        lat = np.array(meta["display"]["grids"]["wind"]["latitudes"])
        np.testing.assert_allclose(
            wind[0, 0], np.hypot(np.broadcast_to(np.cos(lon) * np.cos(np.radians(30)), (4, 6)), (lat / 90)[:, None]), atol=1e-6)
        assert u.shape[2:] == (4, 6) and v.shape[2:] == (5, 6)
    if name != "um":
        np.testing.assert_allclose(wind, np.hypot(u, v))
    for g in meta["display"]["grids"].values():
        assert np.isclose(sum(g["row_weights"]), 1.0) and len(g["row_weights"]) == len(g["latitudes"])
    t = next(iter(meta["display"]["times"].values()))
    assert t["elapsed_s"][0] == 0 and np.allclose(np.diff(t["elapsed_s"]), 21082 if name == "rocke3d" else 21600)


def test_a_file_cut_short_is_refused(tmp_path):
    (p,) = lmdg(tmp_path)
    data = p.read_bytes()
    p.write_bytes(data[:len(data) // 2])
    with netCDF4.Dataset(p) as ds:
        assert (ds["OLR"][-1] == 0).all()                             # what the library makes of it
    with pytest.raises(ExternalError, match="incomplete"):
        import_netcdf([p], tmp_path / "x.gcm")
    assert not list(tmp_path.glob("x.gcm*"))


def test_a_flux_that_is_not_what_it_says_is_refused(tmp_path):
    (p,) = lmdg(tmp_path)
    with netCDF4.Dataset(p, "a") as ds:
        ds["ASR"][:] = 500.0                                          # more than arrives
    with pytest.raises(ExternalError, match="reflect"):
        import_netcdf([p], tmp_path / "x.gcm")


def test_a_clear_sky_flux_is_not_shown_for_a_cloudy_case(tmp_path):
    meta = import_netcdf(rocke3d(tmp_path, clouds=20), tmp_path / "x.gcm")
    assert "clouds" in meta["display"]["without"]["sw_up"] and "sw_up" not in meta["display"]["quantities"]
    assert "lw_up" in meta["display"]["quantities"]


def test_what_is_not_understood_is_refused(tmp_path):
    (p,) = exocam(tmp_path)
    out = tmp_path / "x.gcm"
    with pytest.raises(ExternalError, match="needs"):
        import_netcdf([p], out, layout="um")
    with pytest.raises(ExternalError, match="must end in"):
        import_netcdf([p], tmp_path / "x.trop")
    with pytest.raises(ExternalError, match="not those of one known layout"):
        import_netcdf(rocke3d(tmp_path)[:2], out)
    import_netcdf([p], out)
    with pytest.raises(ExternalError, match="exists"):
        import_netcdf([p], out)
    with zipfile.ZipFile(out) as z:                                   # a changed number is noticed
        meta, names = json.loads(z.read("external.json")), z.namelist()
        members = {n: z.read(n) for n in names if n != "external.json"}
    one = meta["variables"]["cam/T"]["member"]
    members[one] = members[one][:-4] + b"\0\0\0\0"
    bad = tmp_path / "bad.gcm"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("external.json", json.dumps(meta))
        for n, b in members.items():
            z.writestr(n, b)
    with External(bad) as x, pytest.raises(ExternalError, match="digest"):
        x.verify()


# -- not a run, whatever is asked of it (through the command line) ---------------------

@pytest.fixture
def cli(tmp_path, capsys, monkeypatch):
    from tropoi.cli.main import main
    monkeypatch.chdir(tmp_path)

    def run(*argv):
        try:
            code = main([str(a) for a in argv])
        except SystemExit as stop:
            code = stop.code
        out = capsys.readouterr()
        return code, out.out + out.err
    return run


def test_import_and_inspect_from_the_command_line(tmp_path, cli):
    code, said = cli("import-gcm", *rocke3d(tmp_path), "--out", "r.gcm", "--title", "Ben 1, ROCKE-3D", "--licence", "CC-BY")
    assert code == 0 and "not a Palintropos state" in said
    code, said = cli("inspect", "r.gcm")
    assert code == 0 and "Ben 1, ROCKE-3D" in said and "CC-BY" in said
    assert cli("import-gcm", tmp_path / "r_aij.nc", "--out", "s.gcm")[0] != 0


def test_no_command_takes_it_for_a_state(tmp_path, cli):
    (p,) = exocam(tmp_path)
    import_netcdf([p], tmp_path / "x.gcm")
    before = (tmp_path / "x.gcm").read_bytes()
    for argv in (("finalize", "x.gcm"), ("view", "x.gcm", "--no-browser"),
                 ("run", "pe", "--terrain", "x.gcm", "--out", "a"), ("run", "swe", "--initial-state", "x.gcm", "--out", "b")):
        code, said = cli(*argv)
        assert code not in (0, None), argv
        assert "another climate model" in said, (argv, said)
    from tropoi.representation.archive.initial_state import InitialStateError, load_initial_state
    from tropoi.run.continuation import ContinuationError, ParentCheckpoint
    from tropoi.run.fork import ForkCheckpoint
    with pytest.raises(InitialStateError, match="another climate model"):
        load_initial_state(tmp_path / "x.gcm")
    for parent in (ParentCheckpoint, ForkCheckpoint):
        with pytest.raises(ContinuationError, match="another climate model"):
            parent(tmp_path / "x.gcm", {}, physics=False, code={}, environment={})
    assert (tmp_path / "x.gcm").read_bytes() == before


# -- in the viewer (no GPU) --------------------------------------------------------------

def test_the_viewer_describes_every_layout_as_values_on_its_own_grid(made):
    from tropoi.representation.visual.gpu_viewer import archive, display, wording
    from tropoi.representation.visual.gpu_viewer.catalog import COORDS, TWINS
    from tropoi.representation.visual.gpu_viewer.layout import SMALLEST, Layout
    from tropoi.representation.visual.gpu_viewer.state import State
    name, _, out, meta = made
    info = archive.describe(out)
    assert info.solver == "external" and not info.fields and info.run_id == "A test"
    assert archive.candidates([out.parent]) == [out] and archive.is_run(out)
    s = State(info)
    assert s.quantity == "external_temperature" and s.name("vertical") == "level"
    assert "not a run" in wording.run_text(info)
    assert s.set_domain("spectral") and s.domain == "grid"             # refused, with a reason
    assert not s.allowed("vertical", "mean")[0] and s.allowed("latitude", "mean")[0]
    at = Layout(*SMALLEST)
    for q in s.quantities():
        s.set_quantity(q.id)
        native = meta["display"]["grids"][meta["display"]["quantities"][q.id.removeprefix("external_")]["grid"]]
        assert s.info.nlat == len(native["latitudes"]) and s.info.nlon == native["columns"]
        assert "q:" + q.id.removeprefix("external_") in at.controls(s)
        for role in ("slice", "mean"):
            s.set_role("latitude", role)
            sel = s.selection()
            assert all(wording.row_text(s, c) for c in COORDS)
            assert s.role["vertical"] == "none" or "level" in wording.value_text(s, "vertical")[0].lower()
            np.testing.assert_allclose(archive.grid_nodes(s.info)[1], native["row_weights"])
            assert sel["latitude"]["role"] == ("reduce" if role == "mean" else "fixed")
        s.set_role("latitude", "y")
        display.build(s.info, s.selection(), 948, 474)
    assert ("external_surface_pressure" in s.info.without) == (name == "um")
    assert len(s.quantities()) == len(TWINS) - (name == "um")
