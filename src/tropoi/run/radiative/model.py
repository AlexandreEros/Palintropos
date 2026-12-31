"""Build the model, the column physics, the stepper and the initial state of a
radiative–dynamical experiment from a :class:`RadiativeConfig`.

``build_physics`` and ``build_sigma`` are CPU-only (they also serve the
single-column reference model); everything that touches the dynamical core
needs CuPy.
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np

from tropoi.physics.column_model import ColumnPhysics, RadiativeConvectiveColumn
from tropoi.physics.convection import DryConvectiveAdjustment
from tropoi.physics.insolation import PrescribedInsolation, insolation_from_spec
from tropoi.physics.radiation.gray import (GrayLongwave, GrayShortwave, OpticalDepthProfile,
                                           SemiInfiniteScatteringShortwave, VerticalPathShortwave,
                                           frierson_longwave)
from tropoi.physics.radiation.scheme import Radiation
from tropoi.physics.surface import ConductiveSurface, SlabSurface
from tropoi.run.radiative.config import DAY_SECONDS, RadiativeConfig
from tropoi.spatial.sigma_coordinate import SigmaGrid

__all__ = ["build_sigma", "build_radiation", "build_insolation", "build_physics",
           "build_surface", "substrate_interfaces",
           "build_model", "build_boundary_layer", "build_stepper", "reference_column",
           "initial_state"]


def _options(spec: dict, *required, **defaults) -> dict:
    """The entries of a ``{"kind": ...}`` spec other than the kind, with
    defaults applied and unknown or missing keys rejected."""
    given = {k: v for k, v in spec.items() if k != "kind"}
    unknown = sorted(set(given) - set(required) - set(defaults))
    missing = sorted(set(required) - set(given))
    if unknown or missing:
        raise ValueError(f"{spec.get('kind')!r}: unknown keys {unknown}, missing keys {missing}")
    return {**defaults, **given}


def build_sigma(cfg: RadiativeConfig) -> SigmaGrid:
    v = cfg.vertical
    kind = v["kind"]
    if kind == "uniform":
        return SigmaGrid.uniform(int(_options(v, "nlev")["nlev"]))
    if kind == "frierson":
        return SigmaGrid.frierson(int(_options(v, "nlev")["nlev"]))
    if kind == "stretched":
        o = _options(v, "nlev", "sigma_top", linear_scale=None)
        return SigmaGrid.stretched(int(o["nlev"]), float(o["sigma_top"]), o["linear_scale"])
    if kind == "interfaces":
        # an explicit list of the K+1 interfaces, top (0) to bottom (1)
        return SigmaGrid(tuple(float(s) for s in _options(v, "sigma")["sigma"]))
    raise ValueError(f"unknown vertical grid kind {kind!r}")


def _correlated_k(spec: dict, cfg: RadiativeConfig, stream: str):
    """A correlated-k provider from named k-tables.

    ``{"kind": "correlated_k", "tables": [{"file": ..., "sha256": ...}, ...],
    "mass_fractions": {species: q}, "bounds": "error"}``, plus
    ``"diffusivity"`` (thermal) or ``"stellar_temperature"`` /
    ``"band_fractions"`` (stellar). Tables are located and their content
    hashes checked by :mod:`tropoi.physics.radiation.tables`; a state
    outside a table is an error unless ``bounds`` is ``"clamp"``. A
    premixed table must have been mixed for the model's own gas
    (``cfg.gas_constant``), so the radiative and the bulk composition
    cannot drift apart.
    """
    from tropoi.physics.radiation.kdist import CorrelatedKLongwave, CorrelatedKShortwave
    from tropoi.physics.radiation.tables import check_premixed, load_table
    extra = ({"diffusivity": 1.66} if stream == "longwave"
             else {"stellar_temperature": None, "band_fractions": None})
    o = _options(spec, "tables", "mass_fractions", bounds="error", **extra)
    if not isinstance(o["tables"], (list, tuple)) or not o["tables"]:
        raise ValueError("correlated_k: 'tables' must be a non-empty list")
    tables = [load_table(t) for t in o["tables"]]
    fractions = {str(k): float(v) for k, v in dict(o["mass_fractions"]).items()}
    unused = sorted(set(fractions) - {t.species for t in tables})
    if unused:
        raise ValueError(f"correlated_k: mass fractions given for {unused}, which no "
                         f"table provides (tables: {[t.species for t in tables]})")
    check_premixed(tables, fractions, gas_constant=cfg.gas_constant)
    if stream == "longwave":
        return CorrelatedKLongwave(tables, fractions, gravity=cfg.gravity,
                                   bounds=o["bounds"], diffusivity=o["diffusivity"])
    if o["band_fractions"] is None and o["stellar_temperature"] is None:
        raise ValueError("correlated_k shortwave needs 'stellar_temperature' (blackbody "
                         "star) or 'band_fractions'")
    kw = {} if o["stellar_temperature"] is None else {
        "stellar_temperature": float(o["stellar_temperature"])}
    if o["band_fractions"] is not None:
        kw["band_fractions"] = np.asarray(o["band_fractions"], dtype=np.float64)
    return CorrelatedKShortwave(tables, fractions, gravity=cfg.gravity, bounds=o["bounds"],
                                **kw)


def _longwave(spec: dict, cfg: Optional[RadiativeConfig] = None):
    kind = spec["kind"]
    if kind == "correlated_k":
        return _correlated_k(spec, cfg, "longwave")
    if kind == "frierson":
        return frierson_longwave(**_options(spec, tau_equator=6.0, tau_pole=1.5,
                                            linear_fraction=0.1))
    if kind == "power_law":
        o = _options(spec, "tau0", exponent=1.0, p0="surface", tau_pole=None, diffusivity=1.0)
        profile = OpticalDepthProfile([(1.0, o["exponent"])], equator=o["tau0"],
                                      pole=o["tau_pole"], reference=o["p0"])
        return GrayLongwave(profile, diffusivity=o["diffusivity"])
    raise ValueError(f"unknown longwave kind {kind!r}")


def _shortwave(spec: Optional[dict], cfg: Optional[RadiativeConfig] = None):
    if spec is None:
        return None
    kind = spec["kind"]
    if kind == "correlated_k":
        return _correlated_k(spec, cfg, "shortwave")
    if kind == "transparent":
        _options(spec)
        return GrayShortwave(OpticalDepthProfile([(1.0, 1.0)], equator=0.0))
    if kind == "semi_infinite_scattering":
        o = _options(spec, "tau0", "ssa", "asym", exponent=1.0, p0="surface")
        return SemiInfiniteScatteringShortwave(
            OpticalDepthProfile([(1.0, o["exponent"])], equator=o["tau0"], reference=o["p0"]),
            ssa=o["ssa"], asym=o["asym"])
    if kind == "vertical_path":
        o = _options(spec, "tau0", exponent=1.0, p0="surface")
        return VerticalPathShortwave(
            OpticalDepthProfile([(1.0, o["exponent"])], equator=o["tau0"], reference=o["p0"]))
    if kind == "power_law":
        o = _options(spec, "tau0", exponent=1.0, p0="surface", ssa=0.0, asym=0.0,
                     closure="quadrature")
        return GrayShortwave(
            OpticalDepthProfile([(1.0, o["exponent"])], equator=o["tau0"], reference=o["p0"]),
            ssa=o["ssa"], asym=o["asym"], closure=o["closure"])
    raise ValueError(f"unknown shortwave kind {kind!r}")


def build_radiation(cfg: RadiativeConfig) -> Radiation:
    return Radiation(_longwave(cfg.longwave, cfg), _shortwave(cfg.shortwave, cfg),
                     source=cfg.thermal_source)


def build_insolation(spec: Optional[dict]):
    """The configured insolation (see
    :func:`tropoi.physics.insolation.insolation_from_spec`)."""
    return insolation_from_spec(spec)


def _global_mean_insolation(cfg: RadiativeConfig) -> Optional[PrescribedInsolation]:
    """A uniform insolation equal to the configured one's global mean at
    t = 0 (for the horizontally uniform reference column)."""
    ins = build_insolation(cfg.insolation)
    if ins is None:
        return None
    lat = np.arcsin(np.linspace(-1.0, 1.0, 2001)[1::2])
    lon = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    flux, _ = ins(la.ravel(), lo.ravel(), 0.0)
    mean = float(np.mean(flux))
    return PrescribedInsolation(lambda latitude: mean + 0.0 * latitude, "global_mean",
                                {"flux": mean})


def build_physics(cfg: RadiativeConfig, *, insolation="configured") -> ColumnPhysics:
    """The column physics of ``cfg``; ``insolation`` may override the
    configured geometry (the reference column uses its global mean)."""
    convection = None
    if cfg.convection is not None:
        o = _options({"kind": "convection", **cfg.convection}, timescale=0.0,
                     lapse_fraction=1.0)
        convection = DryConvectiveAdjustment(cfg.kappa, timescale=o["timescale"],
                                             lapse_fraction=o["lapse_fraction"])
    surface = build_surface(cfg.surface)
    ins = build_insolation(cfg.insolation) if isinstance(insolation, str) else insolation
    return ColumnPhysics(build_radiation(cfg), gravity=cfg.gravity, cp=cfg.cp,
                         gas_constant=cfg.gas_constant, insolation=ins,
                         convection=convection, surface=surface,
                         internal_heat_flux=cfg.internal_heat_flux,
                         radiation_interval=cfg.radiation_interval, sensible=cfg.sensible)


def substrate_interfaces(strata, mesh: dict) -> tuple:
    """Cell faces of a conductive surface's substrate from its ``mesh``:
    ``{"kind": "stratified", "top_thickness": m, "max_stretch": r}`` (cells
    growing geometrically from the surface, a face at every stratum
    boundary; :func:`tropoi.spatial.vertical.stratified_interfaces`) or
    ``{"kind": "interfaces", "interfaces": [0, ..., depth]}``."""
    from tropoi.spatial.vertical import stratified_interfaces
    kind = mesh.get("kind")
    if kind == "stratified":
        o = _options(mesh, "top_thickness", "max_stretch")
        return stratified_interfaces([s.bottom for s in strata], float(o["top_thickness"]),
                                     float(o["max_stretch"]))
    if kind == "interfaces":
        return tuple(float(z) for z in _options(mesh, "interfaces")["interfaces"])
    raise ValueError(f"unknown substrate mesh kind {kind!r}")


def build_surface(spec: Optional[dict]):
    """The lower boundary of ``spec`` (a configuration's ``surface``):

    * no ``kind`` (the recorded form): a slab, ``{"heat_capacity": J m^-2
      K^-1, "albedo", "emissivity", "initial_temperature"}``;
    * ``{"kind": "conductive", "strata": [Stratum.to_dict() ...], "mesh":
      {...}, "albedo", "emissivity", "geothermal_flux": W m^-2,
      "initial_temperature": K}``: a conductive substrate
      (:class:`~tropoi.physics.surface.ConductiveSurface`). Every entry is
      required: none of them has a physical default.
    """
    if spec is None:
        return None
    if spec.get("kind") == "conductive":
        from tropoi.run.airless.config import strata_from_dicts
        o = _options(spec, "strata", "mesh", "albedo", "emissivity", "geothermal_flux",
                     "initial_temperature", max_iterations=50)
        strata = strata_from_dicts(o["strata"])
        return ConductiveSurface(strata, interfaces=substrate_interfaces(strata, o["mesh"]),
                                 albedo=float(o["albedo"]), emissivity=float(o["emissivity"]),
                                 bottom_heat_flux=float(o["geothermal_flux"]),
                                 initial_temperature=o["initial_temperature"],
                                 max_iterations=int(o["max_iterations"]))
    o = _options({"kind": "surface", **spec}, "heat_capacity", albedo=0.0,
                 emissivity=1.0, initial_temperature=None)
    return SlabSurface(o["heat_capacity"], albedo=o["albedo"], emissivity=o["emissivity"])


def reference_column(cfg: RadiativeConfig, *, tolerance: float = 1e-3, xp=np) -> dict:
    """Radiative(-convective) equilibrium of one column under the
    global-mean insolation. Returns the profile and its fluxes (NumPy).

    ``xp`` is the array module the column is solved with: NumPy (the
    ``column`` command; the native CPU radiation library) or CuPy (the
    initial state of a GPU ``run``, so that it needs no CPU library)."""
    if (cfg.surface or {}).get("kind") == "conductive":
        raise ValueError("the reference column steps a slab surface only; start a run over "
                         "a conductive surface from an isothermal state")
    sigma = build_sigma(cfg)
    physics = build_physics(cfg, insolation=_global_mean_insolation(cfg))
    physics.sensible = None              # no wind in a column at rest
    p = (sigma.interfaces_array() * cfg.reference_pressure)[:, None]
    ts = None
    if physics.surface is not None:
        ts = xp.full(1, float((cfg.surface or {}).get("initial_temperature") or 280.0))
    col = RadiativeConvectiveColumn(physics, xp.asarray(p), xp.full((sigma.nlev, 1), 200.0),
                                    latitude=xp.zeros(1), longitude=xp.zeros(1),
                                    surface_temperature=ts)
    result = col.equilibrate(tolerance=tolerance)
    out = col.evaluate()

    def host(a):
        return a.get() if hasattr(a, "get") else a

    return {"temperature": np.array(host(col.temperature[:, 0])),
            "surface_temperature": None if ts is None
            else float(host(col.surface_temperature)[0]),
            "olr": float(host(out.fluxes.olr)[0]),
            "absorbed_stellar": float(host(out.fluxes.absorbed_stellar)[0]),
            "pressure_interfaces": p[:, 0].copy(), **result}


# ---------------------------------------------------------------------------
# GPU from here on
# ---------------------------------------------------------------------------

def build_model(cfg: RadiativeConfig, topography_lm=None):
    """``topography_lm``: the elevation coefficients (m) of the terrain that
    ``cfg.terrain_digest`` names, ``None`` for a flat surface. The surface
    geopotential is ``g h``."""
    from tropoi.spatial.environment import PlanetaryParameters
    from tropoi.spatial.planet import Planet
    from tropoi.temporal.tendencies.primitive_equations import PrimitiveEquationsModel

    if (topography_lm is None) != (cfg.terrain_digest is None):
        raise ValueError("a configuration with a terrain_digest needs that terrain's "
                         "coefficients, and a flat one takes none")
    phi_s = None
    if topography_lm is not None:
        import cupy as cp
        phi_s = cfg.gravity * cp.asarray(topography_lm)
    period = 2.0 * math.pi / abs(cfg.omega) if cfg.omega != 0.0 else 1.0e30
    params = PlanetaryParameters.ideal_sphere(cfg.radius, period)
    params.angular_velocity = float(cfg.omega)
    planet = Planet.generate(params=params, grid_type="latlon", nlat=cfg.nlat, nlon=cfg.nlon,
                             l_max=cfg.l_max, product_quadrature="fine")
    return PrimitiveEquationsModel(planet, build_sigma(cfg), r_dry=cfg.gas_constant,
                                   cp_dry=cfg.cp, batched_transforms=True,
                                   retained_truncation=cfg.retained_truncation,
                                   surface_geopotential_lm=phi_s)


def _drag(cfg: RadiativeConfig, model):
    """(dampers, lagged_terms) for the configured drag."""
    from tropoi.temporal.tendencies.drag import (LatitudeDependentRayleighDrag,
                                                 schneider_liu_drag_profile)
    from tropoi.temporal.tendencies.held_suarez import (HeldSuarezParameters,
                                                        rayleigh_drag_damping)
    spec = cfg.drag
    if spec is None:
        return (), ()
    kind = spec["kind"]
    if kind == "held_suarez":
        o = _options(spec, k_f_per_day=1.0, sigma_b=0.7)
        params = HeldSuarezParameters(k_f=o["k_f_per_day"] / DAY_SECONDS, sigma_b=o["sigma_b"])
        return (rayleigh_drag_damping(model.sigma.full_levels_array(), cfg.l_max + 1,
                                      params),), ()
    if kind == "schneider_liu":
        o = _options(spec, k0_per_day=0.05, sigma_b=0.8, cutoff_deg=16.3, decay_deg=2.0)
        k0 = o["k0_per_day"] / DAY_SECONDS

        def profile(latitude):
            return schneider_liu_drag_profile(latitude, k0, o["cutoff_deg"], o["decay_deg"])

        return (), (LatitudeDependentRayleighDrag(model, profile, sigma_b=o["sigma_b"],
                                                  params=o),)
    raise ValueError(f"unknown drag kind {kind!r}")


def _frictional_heating(cfg: RadiativeConfig, model, dampers, lagged_drag):
    """The heating that returns what ``dampers`` (implicit, diagonal) and
    ``lagged_drag`` (explicit) remove from the kinetic energy."""
    from tropoi.temporal.tendencies.drag import MomentumSinkHeating
    sinks = [damper.tendency for damper in dampers]
    sinks += [lambda x, term=term: term(x, 0.0, 0.0) for term in lagged_drag]
    return MomentumSinkHeating(model, sinks, cfg.cp)


def build_boundary_layer(cfg: RadiativeConfig, model, coupling):
    """The configured boundary layer as a lagged term, or None.

    Needs the coupling's slab temperature, so an adiabatic run
    (``coupling=None``) runs without it like without any other physics.
    """
    if cfg.boundary_layer is None or coupling is None:
        return None
    from tropoi.temporal.tendencies.boundary_layer import BoundaryLayerDiffusion
    o = _options({"kind": "boundary_layer", **cfg.boundary_layer}, "roughness_length",
                 critical_richardson=1.0, rich_crit_pbl=1.0, frac_inner=0.1,
                 gustiness=0.0, scheme="fhz06", roughness_heat=None,
                 monin_obukhov=None, fused_kernel=False)
    return BoundaryLayerDiffusion(model, coupling, gravity=cfg.gravity, cp=cfg.cp,
                                  gas_constant=cfg.gas_constant, dt=cfg.dt,
                                  heating=cfg.frictional_heating, **o)


def build_stepper(cfg: RadiativeConfig, model, coupling, *,
                  boundary_layer=None, stage_validator: Optional[Callable] = None):
    """Semi-implicit leapfrog with del^(2n) hyperdiffusion, the configured
    drag, the optional boundary layer and the column physics as lagged
    terms (``coupling=None`` gives the adiabatic model with the same
    numerics)."""
    from tropoi.temporal.semi_implicit import (SemiImplicitLeapfrogStepper,
                                               SemiImplicitOperator)
    from tropoi.temporal.tendencies.held_suarez import hyperdiffusion_damping
    op = SemiImplicitOperator.from_model(model, t_ref=cfg.t_ref)
    hyper = hyperdiffusion_damping(model.nlev, cfg.l_max, cfg.radius,
                                   cfg.hyperdiffusion_efold_days * DAY_SECONDS,
                                   cfg.retained_cut, order=cfg.hyperdiffusion_order)
    dampers, lagged = _drag(cfg, model)
    if cfg.sponge is not None:
        from tropoi.temporal.tendencies.drag import rayleigh_sponge_damping
        o = _options({"kind": "sponge", **cfg.sponge}, "bottom_pressure", "efold_days")
        dampers = dampers + (rayleigh_sponge_damping(
            model.sigma.full_levels_array(), cfg.l_max + 1,
            reference_pressure=cfg.reference_pressure, bottom_pressure=o["bottom_pressure"],
            efold_days=o["efold_days"]),)
    explicit = ()
    if cfg.frictional_heating:
        explicit = (_frictional_heating(cfg, model, dampers + (hyper,), lagged),)
    if boundary_layer is not None:
        # before the coupling, so both see the same slab temperature
        lagged = lagged + (boundary_layer,)
    if coupling is not None:
        lagged = lagged + (coupling,)
    return SemiImplicitLeapfrogStepper(
        model.tendency, op, cfg.dt, raw_nu=cfg.raw_nu, raw_alpha=cfg.raw_alpha,
        stage_validator=stage_validator, explicit_terms=explicit, dampers=dampers + (hyper,),
        damping_scheme=cfg.damping_scheme, lagged_terms=lagged, model=model,
        precision=cfg.precision,
        hold_mass=cfg.hold_mass)


def initial_state(cfg: RadiativeConfig, topography_lm=None):
    """A resting, horizontally uniform state plus a seeded rotational
    perturbation. Returns ``(coeffs (CuPy), surface_temperature or None,
    info)``. The perturbation is vertically uniform (so it carries no
    vertical shear to radiate as gravity waves) with a grid RMS wind of
    about ``perturbation_wind``.

    Over terrain (``topography_lm``, elevation coefficients in m) the
    isothermal state at temperature T is in hydrostatic balance with it:
    ``ln p_s = ln p_ref - g h / (R T)``, so ``reference_pressure`` is the
    surface pressure at zero elevation, and only the seeded perturbation
    moves the air."""
    import cupy as cp
    from tropoi.spatial.states.primitive_equations import isothermal_rest_state
    sigma = build_sigma(cfg)
    K, n = sigma.nlev, cfg.l_max + 1
    kind = cfg.initial["kind"]
    info: dict = {"kind": kind}
    surface_t = None
    if kind == "isothermal":
        profile = np.full(K, float(cfg.initial["temperature"]))
        if cfg.surface is not None and cfg.surface.get("kind") == "conductive":
            surface_t = None             # the substrate starts from its own state
        elif cfg.surface is not None:
            surface_t = float(cfg.surface.get("initial_temperature") or profile[-1])
    elif kind == "radiative_convective":
        # on the GPU, like the run: the CPU radiation library is not needed
        ref = reference_column(cfg, xp=cp)
        profile = ref["temperature"]
        surface_t = ref["surface_temperature"]
        info.update({k: ref[k] for k in ("olr", "absorbed_stellar", "iterations",
                                         "imbalance", "converged")})
    else:
        raise ValueError(f"unknown initial kind {kind!r}")
    x0 = isothermal_rest_state(cfg.l_max, K, temperature=float(profile[0]),
                               surface_pressure=cfg.reference_pressure).coeffs
    x0[2 * K:3 * K, 0, 0] = cp.asarray(profile) * math.sqrt(4.0 * math.pi)
    if topography_lm is not None:
        if kind != "isothermal":
            raise ValueError("a run over terrain starts from an isothermal state, which "
                             "is the one this initial state balances")
        x0[3 * K] -= cp.asarray(topography_lm) * (
            cfg.gravity / (cfg.gas_constant * float(profile[0])))
    from tropoi.spatial.laplacian import laplacian_eigenvalues
    c_l = -laplacian_eigenvalues(cfg.l_max, cfg.radius)        # l (l+1) / a^2
    rng = np.random.Generator(np.random.PCG64(cfg.seed))
    zeta = np.zeros((n, n), dtype=np.complex128)
    for l in range(1, cfg.perturbation_lmax + 1):
        for m in range(l + 1):
            re, im = rng.standard_normal(2)
            zeta[l, m] = complex(re, im if m > 0 else 0.0) / math.sqrt(c_l[l])
    # mean of |V|^2 = sum |zeta_lm|^2 / c_l / (4 pi), m > 0 counted twice
    with np.errstate(divide="ignore", invalid="ignore"):
        fac = np.where(c_l > 0, 1.0 / c_l, 0.0)[:, None]
    power = (fac * np.abs(zeta) ** 2)
    mean_v2 = (power[:, 0].sum() + 2.0 * power[:, 1:].sum()) / (4.0 * math.pi)
    zeta *= cfg.perturbation_wind / math.sqrt(mean_v2)
    x0[0:K] += cp.asarray(zeta)[None]
    info["temperature_profile"] = [float(t) for t in profile]
    return x0, surface_t, info
