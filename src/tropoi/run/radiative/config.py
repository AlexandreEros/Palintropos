"""Configuration of a radiative–dynamical experiment (CPU-only, hashable).

Every quantity that determines the result is a field of
:class:`RadiativeConfig`; its canonical JSON is hashed into
``config_sha256``, which every checkpoint carries and every resume
compares. Physics components are plain ``{"kind": ..., ...}`` dictionaries
resolved by :mod:`tropoi.run.radiative.model`, so a configuration file is
readable without importing any solver. Nothing here imports CuPy.
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Optional

__all__ = ["RadiativeConfig", "PRESETS", "CONFIG_SCHEMA", "DAY_SECONDS",
           "jupiter_schneider_liu", "earth_gray_dry", "thai_dry_dev", "THAI_DRY_TABLES"]

CONFIG_SCHEMA = "palintropos.radiative.config/1"
DAY_SECONDS = 86400.0


#: Options left out of the canonical form at their default, so that
#: configurations that predate them keep their hash.
_WRITTEN_WHEN_SET = ("output_precision", "save_ground", "radiation_steps",
                     "keep_final_checkpoint", "stop")


@dataclass(frozen=True)
class RadiativeConfig:
    """One experiment. SI units; times in seconds unless named *_days.

    A "day" here is a unit of duration, 86400 s whatever the planet's
    rotation, used for the run length and the reporting cadence. It places
    no condition on ``dt``: an event due at time T (a daily sample, a state
    file, a checkpoint, the end of the run) happens after the first step
    whose time reaches it (:meth:`step_at`, which allows only floating-point
    rounding), and its records carry that step's model time. When ``dt`` divides 86400 s every
    event falls exactly on its time."""

    experiment_id: str
    # planet and gas
    radius: float
    omega: float
    gravity: float
    gas_constant: float
    cp: float
    reference_pressure: float
    # horizontal discretization (Gauss lat-lon)
    l_max: int
    retained_truncation: Optional[int]
    nlat: int
    nlon: int
    # vertical grid: {"kind": "uniform"|"stretched"|"frierson", "nlev": ...}
    vertical: dict
    # time integration
    dt: float
    days: int
    t_ref: float = 300.0
    raw_nu: float = 0.1
    raw_alpha: float = 0.53
    damping_scheme: str = "centred"
    #: Arithmetic of the leapfrog steps: "double", "mixed"
    #: (FP32 transforms and column terms) and "single" (FP32 state too), around
    #: FP64 references (SEMI_IMPLICIT.md §11). The physics stays in FP64.
    #: "auto" is "double": no radiative configuration has been validated in FP32.
    precision: str = "auto"
    #: hold the area mean of p_s at the initial state's (SEMI_IMPLICIT.md §12);
    #: the FP32 precisions always do
    hold_mass: bool = True
    hyperdiffusion_order: int = 4
    hyperdiffusion_efold_days: float = 0.1
    # physics (see model.py for the kinds)
    longwave: dict = field(default_factory=dict)
    shortwave: Optional[dict] = None
    insolation: Optional[dict] = None
    convection: Optional[dict] = None
    surface: Optional[dict] = None
    # bulk surface exchange: tropoi.physics.surface.sensible_heat_flux
    # options, plus "implicit" for the backward-Euler exchange. "scheme":
    # "monin_obukhov" with "monin_obukhov": {...} selects the full
    # Monin-Obukhov surface layer instead of FHZ06, and must match the same two keys in
    # "boundary_layer" (see _check_surface_layer_scheme)
    sensible: Optional[dict] = None
    drag: Optional[dict] = None
    # top Rayleigh sponge {"bottom_pressure": Pa, "efold_days": d} (Polvani &
    # Kushner 2002, para. 24); left out of the canonical form when unset
    sponge: Optional[dict] = None
    # dry boundary layer (Frierson et al. 2006): bulk surface stress plus
    # implicit K-profile diffusion of momentum and dry static energy,
    # {"roughness_length": m, "critical_richardson": ..., "rich_crit_pbl":
    # ..., "frac_inner": ..., "gustiness": m/s}; left out of the canonical
    # form when unset so every earlier configuration keeps its hash.
    # "scheme": "monin_obukhov" with "monin_obukhov": {...} selects the
    # full Monin-Obukhov surface layer instead, and must match the same two keys in
    # "sensible" (see _check_surface_layer_scheme)
    boundary_layer: Optional[dict] = None
    internal_heat_flux: float = 0.0
    # return the kinetic energy removed by drag and hyperdiffusion as heat.
    # The field default stays False: configurations recorded before the
    # option existed omit it and must keep meaning (and hashing as) the
    # unheated experiment. The presets pass True explicitly.
    frictional_heating: bool = False
    radiation_interval: int = 1
    thermal_source: str = "linear"
    # initial state: {"kind": "radiative_convective"} or {"kind": "isothermal",
    # "temperature": T}; a seeded vorticity perturbation is added
    initial: dict = field(default_factory=lambda: {"kind": "radiative_convective"})
    perturbation_wind: float = 0.1          # m/s, grid RMS wind scale of the seed
    perturbation_lmax: int = 8
    seed: int = 20261110
    # output
    checkpoint_every_days: int = 10
    keep_checkpoints: int = 2
    state_every_days: int = 10
    # 0 = off. Otherwise full states are also written every this many
    # steps, named by step (states/state-s<step>.npy), for snapshots at a
    # cadence that is not a whole number of days (issue #99).
    state_every_steps: int = 0
    #: Steps between saved samples of the radiative fluxes; 0 takes every
    #: fourth atmospheric sample (:meth:`radiation_sample_steps`).
    radiation_every_steps: int = 0
    mean_last_days: int = 0                 # 0 = second half of the run
    #: "single" writes the states, samples and time means as 32-bit floats.
    #: Checkpoints are always written in the precision of the model.
    output_precision: str = "double"
    #: False leaves the ground below the skin out of the saved states (it
    #: stays in the checkpoints).
    save_ground: bool = True
    #: Steps at which the radiative fluxes of the state are saved, in place of
    #: a regular interval; 0 is the initial state. The run's actual last step
    #: is always added. The fluxes are evaluated on the state of that step.
    radiation_steps: Optional[list] = None
    #: Keep the checkpoint of the run's last step beside the
    #: ``keep_checkpoints`` rolling ones before it.
    keep_final_checkpoint: bool = False
    #: Stop before ``days`` once a rule holds (tropoi.run.radiative.equilibrium).
    stop: Optional[dict] = None

    def __post_init__(self):
        if not self.experiment_id or any(c in self.experiment_id for c in "/\\ "):
            raise ValueError(f"bad experiment_id {self.experiment_id!r}")
        for name in ("radius", "gravity", "gas_constant", "cp", "reference_pressure", "dt"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v > 0):
                raise ValueError(f"{name} must be finite and > 0, got {v}")
        if not self.cp > self.gas_constant:
            raise ValueError("cp must exceed the gas constant")
        if self.nlat < self.l_max + 1 or self.nlon < 2 * self.l_max + 1:
            raise ValueError("state grid too coarse for exact analysis at l_max")
        rt = self.retained_truncation
        if rt is not None and not (1 <= int(rt) <= self.l_max - 1):
            raise ValueError("retained_truncation must be in [1, l_max - 1]")
        if self.days < 1 or self.radiation_interval < 1:
            raise ValueError("days and radiation_interval must be >= 1")
        if self.state_every_steps < 0:
            raise ValueError("state_every_steps must be >= 0 (0 = off)")
        if self.radiation_every_steps < 0:
            raise ValueError("radiation_every_steps must be >= 0 (0 = every fourth state)")
        if self.output_precision not in ("double", "single"):
            raise ValueError("output_precision must be 'double' or 'single'")
        if self.radiation_steps is not None:
            if self.radiation_every_steps:
                raise ValueError("give radiation_steps or radiation_every_steps, not both")
            steps = [int(s) for s in self.radiation_steps]
            if steps != list(self.radiation_steps) or steps != sorted(set(steps)) \
                    or (steps and steps[0] < 0):
                raise ValueError("radiation_steps must be increasing step numbers >= 0")
            object.__setattr__(self, "radiation_steps", steps)
        if self.stop is not None:
            from tropoi.run.radiative.equilibrium import check_stop
            check_stop(self.stop, self.insolation)
        if self.damping_scheme not in ("lagged", "centred"):
            raise ValueError("damping_scheme must be 'lagged' or 'centred'")
        if self.precision == "auto":
            object.__setattr__(self, "precision", "double")
        if self.precision not in ("double", "mixed", "single"):
            raise ValueError("precision must be 'auto', 'double', 'mixed' or 'single', "
                             f"got {self.precision!r}")
        if self.precision != "double" and not self.hold_mass:
            raise ValueError("precision 'mixed' and 'single' always hold the mass; "
                             "hold_mass = false needs precision 'double'")
        if "kind" not in self.vertical or "kind" not in self.longwave:
            raise ValueError("vertical and longwave need a 'kind'")
        if self.sensible is not None and self.surface is None:
            raise ValueError("sensible exchange needs a surface")
        if self.boundary_layer is not None and self.surface is None:
            raise ValueError("the boundary layer needs a surface")
        self._check_surface_layer_scheme()
        if self.surface is None and self.shortwave is None and self.internal_heat_flux <= 0:
            raise ValueError("a surface-less column needs a stellar or interior heat source")

    def automatic_precision(self) -> str:
        """Why "auto" resolves as it does here."""
        return "no radiative configuration has been validated in FP32"

    def _check_surface_layer_scheme(self) -> None:
        """The surface exchange and the vertical diffusion must agree on the
        surface-layer scheme and on its parameters.

        They are separate objects evaluated on different grids - the bulk
        flux in the column physics, the stress and the K profile in the
        lagged tendency - so nothing structural stops a configuration from
        asking for a Monin-Obukhov heat flux over an FHZ06 K profile. That
        combination is not a scheme either model implements, and the two
        would disagree about the stability of the same column, so it is
        rejected here rather than left to produce a quietly meaningless
        run.
        """
        flux = (self.sensible or {}).get("scheme", "fhz06")
        diffusion = (self.boundary_layer or {}).get("scheme", "fhz06")
        if self.sensible is not None and self.boundary_layer is not None:
            if flux != diffusion:
                raise ValueError(
                    f"the sensible flux asks for scheme {flux!r} and the boundary "
                    f"layer for {diffusion!r}; the surface-layer scheme must be the "
                    "same for both")
            a = (self.sensible or {}).get("monin_obukhov") or {}
            b = (self.boundary_layer or {}).get("monin_obukhov") or {}
            if flux == "monin_obukhov" and a != b:
                raise ValueError(
                    "the sensible flux and the boundary layer must use the same "
                    f"monin_obukhov options, not {a} and {b}")
            for key in ("roughness_length", "gustiness"):
                if key in (self.sensible or {}) and key in (self.boundary_layer or {}):
                    if self.sensible[key] != self.boundary_layer[key]:
                        raise ValueError(
                            f"the sensible flux and the boundary layer disagree on "
                            f"{key}: {self.sensible[key]} and {self.boundary_layer[key]}")
        elif flux == "monin_obukhov" or diffusion == "monin_obukhov":
            # one of the two is absent; Monin-Obukhov is a surface-layer
            # scheme, so half of it is a configuration error
            raise ValueError("the monin_obukhov scheme needs both a sensible flux "
                             "and a boundary layer")

    @property
    def kappa(self) -> float:
        return self.gas_constant / self.cp

    def step_at(self, seconds: float) -> int:
        """The step after which an event due at model time ``seconds``
        happens (:func:`tropoi.temporal.schedule.step_at`)."""
        from tropoi.temporal.schedule import step_at
        return step_at(seconds, self.dt)

    @property
    def steps_per_day(self) -> int:
        """The step of the first daily report (exactly 86400 s / dt when
        ``dt`` divides a day)."""
        return self.step_at(DAY_SECONDS)

    @property
    def total_steps(self) -> int:
        return self.step_at(self.days * DAY_SECONDS)

    def radiation_sample_steps(self) -> frozenset:
        """The steps after which the radiative fluxes are saved: every
        ``radiation_every_steps``, or every fourth scheduled state (four
        interface fluxes take several times the room of a spectral state),
        and always the last step."""
        total = self.total_steps
        if self.radiation_steps is not None:
            return frozenset(s for s in self.radiation_steps if s <= total) | {total}
        every = self.radiation_every_steps or 4 * self.state_every_steps
        if every:
            steps = range(every, total + 1, every)
        else:
            days = 4 * self.state_every_days
            steps = (self.step_at(d * DAY_SECONDS) for d in range(days, self.days + 1, days))
        return frozenset(steps) | {total}

    @property
    def retained_cut(self) -> int:
        from tropoi.spatial.truncation import product_truncation_cut
        if self.retained_truncation is None:
            return product_truncation_cut(self.l_max)
        return int(self.retained_truncation)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d["sponge"] is None:
            del d["sponge"]
        if d["boundary_layer"] is None:
            del d["boundary_layer"]
        if not d["state_every_steps"]:
            # written only when set, so configurations that predate the
            # option keep their hash
            del d["state_every_steps"]
        if not d["radiation_every_steps"]:
            del d["radiation_every_steps"]          # likewise
        if d["hold_mass"] == (d["precision"] != "double"):
            del d["hold_mass"]          # what a configuration without the key means (from_dict)
        if d["precision"] == "double":
            del d["precision"]          # likewise
        for name in _WRITTEN_WHEN_SET:
            if d[name] == getattr(type(self), name):
                del d[name]                         # likewise
        if not d["frictional_heating"]:
            # written only when set, so configurations that predate the
            # option keep their hash
            del d["frictional_heating"]
        d["schema"] = CONFIG_SCHEMA
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RadiativeConfig":
        d = dict(d)
        schema = d.pop("schema", CONFIG_SCHEMA)
        if schema != CONFIG_SCHEMA:
            raise ValueError(f"unknown config schema {schema!r}")
        # a configuration without the keys is FP64; FP64 without the second did
        # not hold the mass, FP32 did
        d.setdefault("precision", "double")
        d.setdefault("hold_mass", d["precision"] != "double")
        return cls(**d)

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def with_(self, **changes) -> "RadiativeConfig":
        return replace(self, **changes)


def _t21() -> dict:
    return {"l_max": 22, "retained_truncation": 21, "nlat": 32, "nlon": 64}


def _preset_id(experiment_id: Optional[str], name: str, resolution: str,
               frictional_heating: bool) -> str:
    """The preset's default experiment id: ``<name>-heated-<resolution>``
    with frictional heating, ``<name>-<resolution>`` without. These are the
    ids of the runs recorded for each formulation (docs/radiation/evidence),
    so each default reproduces a recorded configuration hash."""
    if experiment_id is not None:
        return experiment_id
    return f"{name}-heated-{resolution}" if frictional_heating else f"{name}-{resolution}"


def jupiter_schneider_liu(experiment_id: Optional[str] = None, *, days: int = 200,
                          dt: float = 1200.0, frictional_heating: bool = True) -> RadiativeConfig:
    """The physics of Schneider & Liu (2009), appendix B and Table 1, at T21.

    Matched to the paper: planetary constants, gray thermal optical depth
    80 (p / 3 bar)^2, semi-infinite scattering solar flux (tau 3 p / 3 bar,
    single-scattering albedo 0.8, asymmetry 0.204), insolation (F0 / pi)
    cos(lat) with F0 = 50.7 W m^-2, interior heat 5.7 W m^-2 into the lowest
    layer, dry convective relaxation with 6 h, Rayleigh drag 0.05 / day
    below sigma = 0.8 poleward of 16.3 degrees, 30 uniform sigma levels to
    3 bar. NOT matched: horizontal resolution (T21, not T213), the form of
    the hyperdiffusion, the drag's equatorial shoulder (not specified in the
    paper), and the integration length (theirs: > 28,000 days).

    ``frictional_heating`` (default on) returns what drag and
    hyperdiffusion remove as heat; ``frictional_heating=False`` is the
    configuration of the recorded unheated run (``80f280d2…``).
    """
    return RadiativeConfig(
        experiment_id=_preset_id(experiment_id, "jupiter-sl09", "T21L30", frictional_heating),
        frictional_heating=frictional_heating, radius=69.86e6, omega=1.7587e-4, gravity=26.0,
        gas_constant=3605.38, cp=12619.0, reference_pressure=3.0e5,
        vertical={"kind": "uniform", "nlev": 30}, dt=dt, days=days,
        longwave={"kind": "power_law", "tau0": 80.0, "p0": 3.0e5, "exponent": 2.0},
        shortwave={"kind": "semi_infinite_scattering", "tau0": 3.0, "p0": 3.0e5,
                   "ssa": 0.8, "asym": 0.204},
        insolation={"kind": "diurnal_mean", "stellar_constant": 50.7,
                    "period": 11.862 * 365.25 * DAY_SECONDS},
        convection={"timescale": 21600.0}, internal_heat_flux=5.7,
        drag={"kind": "schneider_liu", "k0_per_day": 0.05, "sigma_b": 0.8,
              "cutoff_deg": 16.3, "decay_deg": 2.0},
        **_t21())


def earth_gray_dry(experiment_id: Optional[str] = None, *, days: int = 300,
                   dt: float = 1200.0, frictional_heating: bool = True) -> RadiativeConfig:
    """A dry Earth with the gray radiation, slab surface and bulk sensible
    exchange of Frierson, Held & Zurita-Gotor (2006), Table 1.

    Matched: constants, longwave optical depth (6 at the equator, 1.5 at the
    poles, linear fraction 0.1), net surface solar flux, slab heat capacity
    1e7 J K^-1 m^-2, simplified Monin-Obukhov drag coefficient, their sigma
    levels. NOT matched: their K-profile boundary-layer diffusion (dry
    convective adjustment redistributes heat instead), momentum exchange
    (Held-Suarez Rayleigh drag instead of surface stress), del^4 vs del^8
    diffusion, and resolution (T21, theirs T85/T170). This is therefore not
    the FHZ06 dry limit and is not presented as a reproduction of it.

    ``frictional_heating`` (default on) returns what drag and
    hyperdiffusion remove as heat; without it the eddying run fails the
    energy criteria A2/A3 (docs/radiation/README.md §6).
    ``frictional_heating=False`` is the configuration of the recorded
    unheated run (``e31ae183…``).
    """
    return RadiativeConfig(
        experiment_id=_preset_id(experiment_id, "earth-gray-dry", "T21L25", frictional_heating),
        frictional_heating=frictional_heating, radius=6.376e6, omega=7.292e-5, gravity=9.8,
        gas_constant=287.04, cp=1004.64, reference_pressure=1.0e5,
        vertical={"kind": "frierson", "nlev": 25}, dt=dt, days=days,
        longwave={"kind": "frierson", "tau_equator": 6.0, "tau_pole": 1.5,
                  "linear_fraction": 0.1},
        shortwave={"kind": "transparent"},
        insolation={"kind": "frierson", "net_solar_constant": 938.4, "delta_s": 1.4},
        convection={"timescale": 0.0},
        surface={"heat_capacity": 1.0e7, "albedo": 0.0, "emissivity": 1.0,
                 "initial_temperature": 285.0},
        sensible={"roughness_length": 3.21e-5, "critical_richardson": 1.0, "gustiness": 1.0},
        drag={"kind": "held_suarez", "k_f_per_day": 1.0, "sigma_b": 0.7},
        initial={"kind": "isothermal", "temperature": 264.0},
        **_t21())


def _time_of_perihelion_for_equinox_start(period: float, eccentricity: float,
                                          ls_perihelion_deg: float) -> float:
    """The ``time_of_perihelion`` that puts t = 0 at L_s = 0 (northern spring
    equinox), from Kepler's equation."""
    nu = math.radians((0.0 - ls_perihelion_deg) % 360.0)        # true anomaly at L_s = 0
    e = eccentricity
    ecc_anomaly = 2.0 * math.atan(math.sqrt((1.0 - e) / (1.0 + e)) * math.tan(nu / 2.0))
    mean = (ecc_anomaly - e * math.sin(ecc_anomaly)) % (2.0 * math.pi)
    return -mean / (2.0 * math.pi) * period


#: The k-tables of the THAI dry development cases, pinned by content hash
#: (docs/radiation/OPACITY.md: sources, coverage, assumptions, and the two
#: commands that fetch and import them into ``opacity_cache/tables``).
THAI_DRY_TABLES = {
    "ben1": {"composition": "thai_ben1", "longwave": {
        "file": "thai-ben1-sp-lw-15-dsa-ar10bar.npz",
        "sha256": "699c00492b5e5d5b9e6642da054a8daeee3f3269670a351ef689356c350e9038"},
        "shortwave": {
            "file": "thai-ben1-sp-sw-43-dsa-ar10bar-trappist1.npz",
            "sha256": "c473fca1eceb69cbb69016d856eff67093d0183e3c5542301cf28429ae35c09d"},
        # TRAPPIST-1 flux fraction of the table's 43 bands, increasing in
        # wavenumber (block 2 of sp_sw_43_dsa_ar10bar_trappist1)
        "stellar_band_fractions": (
            0.02656221023, 0.01482918161, 0.01508034607, 0.02695592583, 0.02959266107,
            0.02208575483, 0.01866939112, 0.01676674122, 0.07782652617, 0.0106526464,
            0.02536404824, 0.01529585662, 0.04146680899, 0.05677867426, 0.03676360419,
            0.01185539372, 0.02286220581, 0.02136834353, 0.01518227359, 0.01474203956,
            0.01975398087, 0.04499964863, 0.03198620258, 0.05168204686, 0.03599036771,
            0.03338955765, 0.03444872077, 0.01685195291, 0.01830330962, 0.0628369022,
            0.05388278132, 0.01439385132, 0.01384145534, 0.04184376402, 0.002530298546,
            0.00102034457, 0.0007771275866, 0.0005825989255, 0.0001044206189,
            5.747656744e-05, 1.116784097e-05, 1.136564469e-05, 2.481091694e-08)},
    "ben2": {"composition": "thai_ben2", "longwave": {
        "file": "thai-ben2-sp-lw-17-dsa-mars.npz",
        "sha256": "9d4c18a6822690aa12051598695ca4d6946324bb36f8752a35d57b9963087e18"},
        "shortwave": {
            "file": "thai-ben2-sp-sw-42-dsa-mars-trappist1.npz",
            "sha256": "c2e873d40e3da41dd52a9b3187fd47cf65631481b03a152363f6bfc6300e8386"},
        # the same for the 42 bands of sp_sw_42_dsa_mars_trappist1
        "stellar_band_fractions": (
            0.007258484028, 0.006780315862, 0.002870869908, 0.009652540429, 0.0395083342,
            0.02363320203, 0.01990910171, 0.02146444856, 0.02269817405, 0.01096201485,
            0.01248332998, 0.02849879125, 0.02621123844, 0.06775044413, 0.0348666271,
            0.03048862789, 0.03289022826, 0.09284954726, 0.01518227359, 0.01474203956,
            0.01975398087, 0.04499964863, 0.04929574556, 0.03437250387, 0.03599036771,
            0.0508297636, 0.05216377736, 0.04110577227, 0.09996624428, 0.003882973633,
            0.02612883711, 0.004724752917, 0.01099017399, 0.002530298546, 0.00102034457,
            0.0007771275866, 0.0005825989255, 0.0001044206189, 5.747656744e-05,
            1.116784097e-05, 1.136564469e-05, 2.481091694e-08)},
}
#: Temperature (K) at which the constant c_p of the THAI dry cases is evaluated.
THAI_CP_TEMPERATURE = 250.0


def thai_dry_dev(case: str, experiment_id: Optional[str] = None, *, days: int = 5,
                 dt: float = 1200.0, frictional_heating: bool = True,
                 radiation_interval: int = 3,
                 stellar_absorption: bool = False,
                 thermal_source: str = "linear") -> RadiativeConfig:
    """DEVELOPMENT EXPERIMENT with a THAI dry composition and real-gas
    longwave absorption; not a THAI reproduction (docs/radiation/OPACITY.md,
    docs/radiation/THAI_BEN_PLAN.md).

    ``case`` is ``"ben1"`` (1 bar N2 with 400 ppmv CO2) or ``"ben2"`` (1 bar
    CO2). The two differ only through inputs: the composition preset
    (``thai_ben1`` / ``thai_ben2`` of ``tropoi.physics.composition``) and
    the premixed longwave k-table imported for it. The bulk thermodynamics
    come from that same composition - ``gas_constant`` from its molar mass
    and a constant ``cp`` from its heat capacity at 250 K - and the table
    loader refuses a table mixed for another gas constant.

    Matched to the THAI protocol (Fauchez et al. 2020): radius 5798 km,
    g = 9.12 m s^-2, synchronous 6.1-day rotation, 900 W m^-2 on a fixed
    substellar point, 1 bar, surface albedo 0.3, roughness 1e-2 m, a 300 K
    isothermal start at rest, dry.

    Longwave: correlated-k, 1-3000 cm^-1, from the ROCKE-3D SOCRATES
    spectral files ``sp_lw_17_dsa_mars`` (Ben 2: self-broadened CO2 lines,
    sub-Lorentzian wings, CO2-CO2 CIA) and ``sp_lw_15_dsa_ar10bar`` (Ben 1:
    air-broadened CO2 lines, N2-N2 CIA; no N2-CO2 CIA). States outside
    1 Pa - 10 bar or 100 - 400 K are an error.

    SHORTWAVE, two variants. By default (``dev-thai-ben1`` / ``-ben2``, id
    ``...-lwck-...``) the atmosphere is transparent to starlight: the
    surface absorbs 70 % of the incident flux. THAI's Bond albedos
    (0.27-0.30 Ben 1, 0.18-0.22 Ben 2) show the atmosphere absorbs a large
    share of an M dwarf's light in Ben 2, so that is the largest known
    departure of the default. ``stellar_absorption=True``
    (``dev-thai-ben1-ck`` / ``-ben2-ck``, id ``...-ck-...``) adds real-gas
    stellar absorption, 500-50000 cm^-1, from the TRAPPIST-1 files
    ``sp_sw_42_dsa_mars_trappist1`` and ``sp_sw_43_dsa_ar10bar_trappist1``
    with the star's band fluxes as those files give them. Still an
    approximation: absorption only, NO Rayleigh scattering (its
    flux-weighted optical depth for this star is 0.008 and 0.005).

    ``thermal_source`` selects the longwave source inside a layer (see
    :class:`tropoi.physics.radiation.scheme.Radiation`). Any value other
    than the default ``"linear"`` is appended to the experiment id, so a
    configuration with another source never shares an id with the recorded
    ``linear`` runs: ``dev-thai-ben2-ck-layer-linear`` (id
    ``dev-thai-ben2-ck-layer-linear-heated-T21L40``) centers the linear
    source on each layer's Planck flux. In the matched 5-day replay of the
    stellar-absorbing Ben 2 run this reduced the layer-scale temperature
    alternation about tenfold (docs/radiation/OPACITY.md section 6, issue
    #47). It does not address the upper-level wind decoherence or the
    dt = 1200 s instability of #47.

    NOT matched: T21 L40 to 4 Pa with del^8 and no sponge; a one-layer slab
    of 2e6 J m^-2 K^-1 (the UM's); the FHZ06 dry boundary layer in place of
    each THAI model's own; constant c_p;
    radiation every ``radiation_interval`` steps (hourly at 1200 s). Short
    runs from the isothermal start are nowhere near equilibrium.
    """
    if case not in THAI_DRY_TABLES:
        raise ValueError(f"case must be one of {sorted(THAI_DRY_TABLES)}, not {case!r}")
    from tropoi.physics.composition import COMPOSITIONS
    from tropoi.physics.thermodynamics import heat_capacity
    entry = THAI_DRY_TABLES[case]
    composition = COMPOSITIONS[entry["composition"]]
    roughness = 1.0e-2
    shortwave: dict = {"kind": "transparent"}
    if stellar_absorption:
        shortwave = {"kind": "correlated_k", "tables": [dict(entry["shortwave"])],
                     "mass_fractions": {composition.label: 1.0}, "bounds": "error",
                     "band_fractions": list(entry["stellar_band_fractions"])}
    tag = "ck" if stellar_absorption else "lwck"
    if thermal_source != "linear":
        tag += f"-{thermal_source}"
    return RadiativeConfig(
        experiment_id=_preset_id(experiment_id, f"dev-thai-{case}-{tag}", "T21L40",
                                 frictional_heating),
        frictional_heating=frictional_heating, radius=5.798e6,
        omega=2.0 * math.pi / (6.1 * DAY_SECONDS), gravity=9.12,
        gas_constant=float(composition.gas_constant),
        cp=float(heat_capacity(composition, THAI_CP_TEMPERATURE)),
        reference_pressure=1.0e5,
        vertical={"kind": "stretched", "nlev": 40, "sigma_top": 4.0e-5,
                  "linear_scale": 0.15},
        dt=dt, days=days,
        longwave={"kind": "correlated_k", "tables": [dict(entry["longwave"])],
                  "mass_fractions": {composition.label: 1.0}, "bounds": "error"},
        thermal_source=thermal_source,
        shortwave=shortwave,
        insolation={"kind": "orbital", "stellar_constant": 900.0,
                    "period": 6.1 * DAY_SECONDS, "eccentricity": 0.0,
                    "spin": {"spins_per_orbit": 1,
                             "subsolar_longitude_at_epoch_deg": 0.0}},
        convection=None,
        surface={"heat_capacity": 2.0e6, "albedo": 0.3, "emissivity": 1.0,
                 "initial_temperature": 300.0},
        sensible={"roughness_length": roughness, "critical_richardson": 1.0,
                  "gustiness": 0.0, "implicit": True},
        boundary_layer={"roughness_length": roughness, "critical_richardson": 1.0,
                        "rich_crit_pbl": 1.0, "frac_inner": 0.1, "gustiness": 0.0},
        drag=None, radiation_interval=radiation_interval,
        initial={"kind": "isothermal", "temperature": 300.0},
        checkpoint_every_days=1, state_every_days=1,
        **_t21())


PRESETS = {"jupiter-schneider-liu": jupiter_schneider_liu, "earth-gray-dry": earth_gray_dry,
           "dev-thai-ben1": functools.partial(thai_dry_dev, "ben1"),
           "dev-thai-ben2": functools.partial(thai_dry_dev, "ben2"),
           "dev-thai-ben1-ck": functools.partial(thai_dry_dev, "ben1",
                                                 stellar_absorption=True),
           "dev-thai-ben2-ck": functools.partial(thai_dry_dev, "ben2",
                                                 stellar_absorption=True),
           "dev-thai-ben2-ck-layer-linear": functools.partial(
               thai_dry_dev, "ben2", stellar_absorption=True,
               thermal_source="layer-linear")}
