# Sky colour data

[CIE_xyz_1931_2deg.csv](CIE_xyz_1931_2deg.csv) is the CIE 1931 2° standard
observer colour-matching table (CIE 2019, DOI `10.25039/CIE.DS.xvudnb9b`).
It contains wavelength in nanometres and the three XYZ matching functions
from 360 to 830 nm at 1 nm spacing.

The table is © CIE and licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), not under the
project's 0BSD license; numbers computed from it, such as the binned weights
in a generated sky page, keep that license. See
[THIRD_PARTY_NOTICES.md](../../../../../THIRD_PARTY_NOTICES.md).

[colour.py](../colour.py) loads the packaged CSV and checks its SHA-256
before using it to integrate spectral bins into XYZ values for the
[sky viewer](../../../../../docs/SKY_VIEW.md). Preserve the original file
bytes, including line endings.
