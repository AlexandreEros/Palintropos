"""Held–Suarez experiment configuration (CPU-only, hashable).

Every quantity that determines the numerical result of a run is a field of
:class:`HeldSuarezConfig`; its canonical JSON (sorted keys, repr floats) is
hashed into ``config_sha256``, which every checkpoint carries and every
resume compares (PROTOCOL.md §2, plan §2 B5). Nothing here imports CuPy.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Optional

from tropoi.spatial.truncation import product_truncation_cut
from tropoi.temporal.tendencies.held_suarez import (DAY_SECONDS,
                                                    HeldSuarezParameters)

__all__ = ["HeldSuarezConfig", "production_config", "legacy_production_config",
           "development_config",
           "smoke_config", "PRESETS", "CONFIG_SCHEMA"]

CONFIG_SCHEMA = "palintropos.held_suarez.config/1"


#: Where FP32 has been compared with FP64 over whole climates: Held-Suarez
#: T42L20, 1200 days (docs/validation/leapfrog-precision/README.md, #182).
#: "auto" does not go beyond this resolution.
VALIDATED_SINGLE = {"retained_cut": 42, "nlev": 20}


@dataclass(frozen=True)
class HeldSuarezConfig:
    """One Held–Suarez experiment. Times in seconds unless named *_days."""

    experiment_id: str
    l_max: int
    nlat: int
    nlon: int
    nlev: int
    dt: float
    days: int
    spinup_days: int = 200
    block_days: int = 200
    # planet and gas (PROTOCOL §1.1 / §2)
    radius: float = 6.371e6
    omega: float = 7.292e-5
    gravity: float = 9.8
    cp_dry: float = 1004.0
    kappa: float = 2.0 / 7.0
    # initial state
    t_init: float = 300.0
    ps_init: float = 1.0e5
    seed: int = 20260927
    perturbation_amplitude: float = 1.0e-6     # grid RMS of zeta' per level, s^-1
    perturbation_lmin: int = 1
    perturbation_lmax: int = 8
    # time scheme (frozen at launch)
    t_ref: float = 300.0
    raw_nu: float = 0.1
    raw_alpha: float = 0.53
    # "lagged" (default, S4: 1/(1 + 2 dt r) on X^{n+1} after the SI solve) or
    # "centred" (opt-in: Crank–Nicolson damping inside the solve, DEVLOG 2026-09-28)
    damping_scheme: str = "lagged"
    startup_substeps: Optional[int] = None     # None = the stepper's rule
    # dissipation (frozen at launch)
    hyperdiffusion_order: int = 4
    hyperdiffusion_efold_days: float = 0.1
    hyperdiffusion_reference_degree: Optional[int] = None   # None = l_max (PROTOCOL §2)
    forcing: HeldSuarezParameters = field(default_factory=HeldSuarezParameters)
    # evolved spectral resolution: None = the core's historical 2/3 product
    # cut (l_max 42 evolves l <= 28); an int L <= l_max - 1 retains every
    # degree <= L (store l_max = L + 1, retain L: src/tropoi/temporal/tendencies/RETAINED_TRUNCATION.md)
    retained_truncation: Optional[int] = None
    # numerics of the transforms
    grid: str = "latlon"
    product_quadrature: str = "fine"
    batched_transforms: bool = True
    # arithmetic of the leapfrog steps: "double", "mixed" (FP32 transforms and
    # column terms) or "single" (FP32 state too), around FP64 references
    # (SEMI_IMPLICIT.md §11). "auto" becomes one of them here, once, by
    # _automatic; the resolved value is what the configuration holds
    precision: str = "auto"
    # hold the area mean of p_s at the initial state's (SEMI_IMPLICIT.md §12);
    # the FP32 precisions always do
    hold_mass: bool = True
    # output cadence
    checkpoint_every_days: int = 10
    keep_checkpoints: int = 3
    state_every_days: int = 10

    def __post_init__(self):
        if not self.experiment_id or any(c in self.experiment_id for c in "/\\ "):
            raise ValueError(f"bad experiment_id {self.experiment_id!r}")
        if self.grid != "latlon":
            raise ValueError("the Held–Suarez experiment runs on the Gauss lat-lon grid")
        for name in ("l_max", "nlat", "nlon", "nlev", "days", "block_days",
                     "checkpoint_every_days", "keep_checkpoints", "state_every_days"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be >= 1")
        if self.nlat < self.l_max + 1 or self.nlon < 2 * self.l_max + 1:
            raise ValueError("state grid too coarse for exact analysis at l_max")
        if not (math.isfinite(self.dt) and self.dt > 0):
            raise ValueError("dt must be finite and > 0")
        spd = DAY_SECONDS / self.dt
        if abs(spd - round(spd)) > 1e-9:
            raise ValueError(f"dt = {self.dt} s must divide one day")
        if self.spinup_days < 0:
            raise ValueError("spinup_days must be >= 0")
        rt = self.retained_truncation
        if rt is not None and not (1 <= int(rt) <= self.l_max - 1):
            raise ValueError(f"retained_truncation must be in [1, l_max - 1], got {rt}")
        cut = self.retained_cut
        if not (1 <= self.perturbation_lmin <= self.perturbation_lmax <= cut):
            raise ValueError(
                f"perturbation degrees [{self.perturbation_lmin}, {self.perturbation_lmax}] "
                f"must lie in [1, retained cut {cut}] (SEMI_IMPLICIT.md §2)")
        ref = self.hyperdiffusion_reference_degree
        if ref is not None and not (1 <= ref <= self.l_max):
            raise ValueError("hyperdiffusion_reference_degree must be in [1, l_max]")
        if self.damping_scheme not in ("lagged", "centred"):
            raise ValueError(f"damping_scheme must be 'lagged' or 'centred', got {self.damping_scheme!r}")
        if self.precision == "auto":
            object.__setattr__(self, "precision", self._automatic()[0])
            object.__setattr__(self, "_chosen", True)       # not a field: see with_
        if self.precision not in ("double", "mixed", "single"):
            raise ValueError("precision must be 'auto', 'double', 'mixed' or 'single', "
                             f"got {self.precision!r}")
        if self.precision != "double" and not self.hold_mass:
            raise ValueError("precision 'mixed' and 'single' always hold the mass; "
                             "hold_mass = false needs precision 'double'")
        if self.precision != "double" and not (self.batched_transforms
                                               and self.product_quadrature == "fine"):
            raise ValueError("precision 'mixed' and 'single' need batched_transforms and "
                             "product_quadrature = 'fine'")
        if self.startup_substeps is not None and int(self.startup_substeps) < 1:
            raise ValueError("startup_substeps must be >= 1")
        if isinstance(self.forcing, dict):
            object.__setattr__(self, "forcing", HeldSuarezParameters(**self.forcing))

    # ------------------------------------------------------------------
    @property
    def r_dry(self) -> float:
        return self.kappa * self.cp_dry

    @property
    def steps_per_day(self) -> int:
        return int(round(DAY_SECONDS / self.dt))

    @property
    def total_steps(self) -> int:
        return self.days * self.steps_per_day

    def _automatic(self) -> tuple[str, str]:
        """``(precision, reason)`` that ``precision = "auto"`` stands for."""
        if not (self.batched_transforms and self.product_quadrature == "fine"
                and self.grid == "latlon"):
            return "double", "the FP32 step needs the lat-lon grid with exact products"
        if not self.hold_mass:
            return "double", "the FP32 step always holds the mass, and hold_mass is false"
        cut, levels = VALIDATED_SINGLE["retained_cut"], VALIDATED_SINGLE["nlev"]
        if self.retained_cut > cut or self.nlev > levels:
            return "double", (f"FP32 is validated up to T{cut}L{levels}, "
                              f"this is T{self.retained_cut}L{self.nlev}")
        return "single", f"FP32 is validated up to T{cut}L{levels}"

    def automatic_precision(self) -> str:
        """Why "auto" resolves as it does here."""
        return self._automatic()[1]

    @property
    def retained_cut(self) -> int:
        """Highest degree the core evolves (analyzed products are truncated
        here): the effective spectral truncation of the run."""
        if self.retained_truncation is None:
            return product_truncation_cut(self.l_max)
        return int(self.retained_truncation)

    @property
    def product_cut(self) -> int:
        """Alias of :attr:`retained_cut` (historical name)."""
        return self.retained_cut

    @property
    def hyperdiffusion_degree(self) -> int:
        """Degree with e-folding ``hyperdiffusion_efold_days``: explicit, else
        the retained truncation when one is set, else l_max (historical)."""
        if self.hyperdiffusion_reference_degree is not None:
            return int(self.hyperdiffusion_reference_degree)
        if self.retained_truncation is not None:
            return int(self.retained_truncation)
        return self.l_max

    @property
    def n_blocks(self) -> int:
        return max(0, (self.days - self.spinup_days) // self.block_days)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d["hold_mass"] == (d["precision"] != "double"):
            del d["hold_mass"]          # what a configuration without the key means (from_dict)
        if d["precision"] == "double":
            del d["precision"]          # configurations that predate it keep their hash
        d["schema"] = CONFIG_SCHEMA
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "HeldSuarezConfig":
        d = dict(d)
        schema = d.pop("schema", CONFIG_SCHEMA)
        if schema != CONFIG_SCHEMA:
            raise ValueError(f"unknown config schema {schema!r}")
        # a configuration without the keys is FP64; FP64 without the second did
        # not hold the mass, FP32 did
        d.setdefault("precision", "double")
        d.setdefault("hold_mass", d["precision"] != "double")
        d["forcing"] = HeldSuarezParameters(**d["forcing"])
        return cls(**d)

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def with_(self, **changes) -> "HeldSuarezConfig":
        """A copy with ``changes``. A precision that "auto" chose is chosen
        again for the copy; one that was asked for is kept."""
        if getattr(self, "_chosen", False):
            changes.setdefault("precision", "auto")
        return replace(self, **changes)


def production_config(experiment_id: str = "hs-T42L20-prod-001", *,
                      dt: float = 900.0) -> HeldSuarezConfig:
    """The protocol configuration (PROTOCOL.md §2): evolved T42 (store l_max 43,
    retain 42 — Dinosaur's spectral layout), L20, 64x128 state grid, 1200 days,
    dt 900 s. The fine product grid for l_max 43 is 65x130 while Dinosaur
    samples 64x128: the match is the retained spectral resolution and the
    checked reference parameters, not identical product sampling."""
    return HeldSuarezConfig(experiment_id=experiment_id, l_max=43, retained_truncation=42,
                            nlat=64, nlon=128, nlev=20, dt=dt, days=1200)


def legacy_production_config(experiment_id: str = "hs-T42L20-legacy", *,
                             dt: float = 900.0) -> HeldSuarezConfig:
    """The pre-audit layout: l_max 42 with the 2/3 product cut (evolves T28)."""
    return HeldSuarezConfig(experiment_id=experiment_id, l_max=42, nlat=64, nlon=128,
                            nlev=20, dt=dt, days=1200)


def development_config(experiment_id: str = "hs-T21L10-dev", *, days: int = 5,
                       dt: float = 1200.0, nlev: int = 10,
                       retained: bool = False) -> HeldSuarezConfig:
    """Local development resolution on 32x64. ``retained=False`` (the S4/S4b
    evidence): l_max 21 with the 2/3 cut (evolves T14); ``retained=True``: the
    production layout at T21 (store 22, retain 21). Statistics blocks scaled
    to the run so the pipeline is exercised end to end."""
    layout = ({"l_max": 22, "retained_truncation": 21} if retained else {"l_max": 21})
    return HeldSuarezConfig(experiment_id=experiment_id, nlat=32, nlon=64,
                            nlev=nlev, dt=dt, days=days, spinup_days=0,
                            block_days=max(1, days // 2), checkpoint_every_days=1,
                            state_every_days=1, **layout)


def smoke_config(experiment_id: str = "hs-T21L10-smoke") -> HeldSuarezConfig:
    """Plan tier A3: T21 L10, 2 days, SI, checkpoint every day; one 2-day
    statistics block (so the accumulators sum more than one sample)."""
    return development_config(experiment_id, days=2, retained=True).with_(block_days=2)


PRESETS = {"production": production_config, "legacy-production": legacy_production_config,
           "development": development_config, "smoke": smoke_config}
