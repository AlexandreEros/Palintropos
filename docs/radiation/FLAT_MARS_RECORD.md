# The flat-Mars development runs (November 2026)

Ten gray-radiation runs of a flat, dry Mars, made from 13 to 15 November 2026
to develop the top sponge, the implicit surface exchange, the boundary layer
and the Monin–Obukhov surface layer. They worked toward the M-I model of
Thomson & Vallis (2019), *Atmosphere* 10, 803, and did not reproduce it: that
needs T42 and a seasonal integration. The programme is discontinued and
reproducing Isca is not a goal. Nothing here is a current requirement.

The run files are not in the repository. They contain vertical levels copied
from Isca (GPL-3.0), which the project's license does not cover. The owner
keeps complete private copies;
[flat-mars-removed-files.sha256](flat-mars-removed-files.sha256) lists the
SHA-256 of each of the 119 files removed, so a copy can be checked. This page
replaces the plan, the requirements audit and the per-run pages, which are in
Git history up to `36f922a`.

## Runs

All at T21 with 25 levels, a 600 s step and daily output, from clean trees.
Each pair differs only in frictional heating.

| Run | Added to the previous pair | Heating | Days | Commit | Configuration | GPU |
| --- | --- | --- | --- | --- | --- | --- |
| H | pilot: Rayleigh drag and dry adjustment stand in for a boundary layer | on | 30 | `b3aaef8` | `9f7eaa0a…` | L4 |
| U | | off | 30 | `b3aaef8` | `28281209…` | L4 |
| Hs | top sponge | on | 30 | `e38890e` | `d2e44058…` | L4 |
| Us | | off | 30 | `e38890e` | `1f91ab18…` | L4 |
| Hi | backward-Euler surface heat exchange | on | 60 | `63d05a2` | `18ee5dc5…` | T4 |
| Ui | | off | 60 | `63d05a2` | `7d28666a…` | T4 |
| Hb | boundary layer (FHZ06) in place of both stand-ins | on | 60 | `06f5356` | `004fd4b8…` | L4 |
| Ub | | off | 60 | `06f5356` | `f01c4203…` | L4 |
| Hm | Monin–Obukhov surface layer in place of FHZ06 | on | 60 | `8e98d7b` | `8cc1ade2…` | T4 |
| Um | | off | 60 | `8e98d7b` | `2069b1c3…` | T4 |

## Verdicts, as recorded

The criteria were committed before the runs they judged (`fba92fb`, `2bdf13f`,
`6701d02`, `04f4547`). Hm and Um had none and were not judged; their
comparison with Hb and Ub is in [MONIN_OBUKHOV.md](MONIN_OBUKHOV.md) §10.
F is the mean absorbed stellar flux, about 100 W m⁻².

| Criterion | H, U | Hs, Us | Hi, Ui | Hb, Ub |
| --- | --- | --- | --- | --- |
| M1: completes; max \|u\| < 150 m s⁻¹; 100 K < T < 400 K | **not met**: 282, 295 m s⁻¹ | met: 118, 118 | **not met**: 182, 178 | **not met**: 170, 186 |
| M2, M3: atmosphere, and atmosphere with surface, close to 10⁻³ F | met: 1.1 × 10⁻⁴ F | met: 1.1 × 10⁻⁴ F | met: 1.2 × 10⁻⁴ F | met: 1.5 × 10⁻⁴ F |
| M4: the unheated run's residual equals its measured sinks | met | met | met | met, after a correction (below) |
| M5: thermal tide detected; surface temperature peaks at 11–16 h | **not met**: peak at 17.0 h | **not met**: 17.0 h | **not met**: 17.0 h | **not met**: 17.05 h, and tide only 2.5 × noise |
| M6: drift of mean surface pressure ≤ 10⁻⁵ (Hb, Ub: also ≤ 2 × 10⁻⁵ at day 60) | met: −6 × 10⁻⁶ | met: −8 × 10⁻⁶ | **not met**: −1.97, −1.89 × 10⁻⁵ | **not met**: −2.57, −2.21 × 10⁻⁵ |
| M7: lowest-level wind ≤ 40 m s⁻¹ | — | — | — | **not met**: 46.7, 47.2 m s⁻¹ |
| N1: stays finite two sols past the end | — | — | met | met |

Corrections made at the time, without changing a run or a threshold:

- The first tide sample of Hs came from a continuation that became non-finite.
  It was replaced by the run's last two sols, replayed from a checkpoint.
- The first verdict on Hb and Ub reported M4 as not met because it left out
  the boundary layer's own sink. Adding it, as recorded by the run, gave "met".
- M7 was registered for \|u\| and judged on wind speed. It is not met either way
  (\|u\|: 43.1 and 46.3 m s⁻¹).

A later audit found that none of the criteria comes from the paper. The energy
and mass bounds were reused from dry gray Earth runs, and the others had no
recorded basis. The "not met" verdicts are failed project predictions, not
evidence of a model defect.

## What the runs showed

- **Sponge.** The pilot's excessive winds were confined to its undamped top
  levels, and the sponge removed them.
- **Explicit surface exchange is unstable here.** The bottom layer is so thin
  that the forward step became unstable near day 20. The implicit exchange ran
  through the same conditions and did not otherwise change the first 30 days.
- **Boundary layer.** Surface stress lowered the strongest lowest-level winds
  from 63 to 47 m s⁻¹.
- **Jet.** A southern westerly jet was still strengthening at day 60, as the
  season would suggest. Whether its strength is realistic was not established.
- **Frictional heating** returned the energy the dissipative terms removed. A
  remainder of about 10⁻⁴ F came from the time integration.
- **Mass.** The drift of the ln p_s core grows with the flow. It is negligible
  for these budgets and matters for year-long runs
  ([KNOWN_LIMITATIONS.md](../KNOWN_LIMITATIONS.md)).
- **Monin–Obukhov against FHZ06.** Only the boundary layer's kinetic-energy
  sink and depth shifted consistently.

Every component listed here remains available to any experiment.
