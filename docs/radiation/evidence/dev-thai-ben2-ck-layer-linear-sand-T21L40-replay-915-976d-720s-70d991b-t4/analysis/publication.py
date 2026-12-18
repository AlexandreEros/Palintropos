"""Publication versions of this capsule's figures: the same scripts, at 300 dpi and as vector PDF.

    python publication.py SCRIPT [SCRIPT ARGS...]

Runs SCRIPT (thai_figs.py or thai_flux_figs.py, unchanged) as ``__main__``
with every ``Figure.savefig`` redirected. Each PNG is written at 300 dpi
instead of the script's 150, and a PDF is written beside it. Nothing else
changes: the data, layout, colours and text are the script's own.

Inputs, as for the scripts themselves:

* thai_figs.py: ``window-replay30-915-976.npz`` and the THAI time-mean
  files in ``thai/`` next to the scripts. ``thai-time-mean-SHA256SUMS``
  identifies them.
* thai_flux_figs.py: radflux.py's full output (``fluxes-replay30.npz``,
  SHA-256 49357965…), fields.py's per-snapshot fields, and the capsule
  directory.

The figures under ``../figures/publication/`` were made this way.
``../figures/publication/PROVENANCE.json`` records the inputs' SHA-256 and
the software versions.
"""
import runpy
import sys

import matplotlib

matplotlib.use("Agg")
from matplotlib.figure import Figure  # noqa: E402

DPI = 300
_savefig = Figure.savefig


def _publication_savefig(self, fname, *args, **kwargs):
    kwargs["dpi"] = DPI
    _savefig(self, fname, *args, **kwargs)
    name = str(fname)
    if name.endswith(".png"):
        kwargs.pop("dpi", None)
        _savefig(self, name[:-4] + ".pdf", *args, **kwargs)


Figure.savefig = _publication_savefig
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
