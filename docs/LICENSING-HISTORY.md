# Licensing of earlier revisions

The [license](../LICENSE) and the [third-party notices](../THIRD_PARTY_NOTICES.md)
describe the revision they are part of. Earlier public revisions had no license
file, and some contain third-party material that has since been removed or
replaced. The 0BSD license does not cover that material, in any revision.

| Material | Concern | In public history | Now |
| --- | --- | --- | --- |
| Monin–Obukhov surface layer and its test values, adapted from Isca | Isca is GPL-3.0; the files did not carry its license | from `3b85af4` (14 November 2026) | Rewritten from the Apache-2.0 NOAA-GFDL FMS |
| Isca's 25 vertical levels, in the `dev-mars-gray-flat*` definitions and the flat-Mars run archives | The same | from `9035e9e` (13 November 2026) | Removed; [record of the runs](radiation/FLAT_MARS_RECORD.md) |
| Figures that draw the MRI-JMA Williamson 5 fields | The archive states no terms for its data | from `d9116ec` (28 August 2026) | Removed; the results and notebooks stay |
| Spherical-harmonic basis kernel that matched a *Numerical Recipes* routine | That code is not freely licensed | from the first commit, `3a28396` | Rewritten from the normalized recurrence |

Tags:

- `v0.2.0`, `pe-tendency` and `dual-grid-backends-v0` contain the old basis
  kernel, and none of the other items.
- `substrate-cpu-verified-v1` contains all four.

The owner decided on 19 December 2026 not to rewrite the public history and not
to delete tags. The material therefore stays reachable in old commits, tags,
branches, forks and clones. Whether that needs any further action is not
settled here. No GitHub release or package has been published from these
revisions. Anyone reusing an earlier revision should check these items first.
