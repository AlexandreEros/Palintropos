"""Experiment documents and the catalogue behind ``tropoi run EXPERIMENT``.

From Python, the same resolution the command line uses::

    from tropoi.run.experiment import configure, resolve

    cfg = configure("earth-gray-dry", "time.duration=30 d")   # the solver's config
    document, resolved = resolve("rh4", ["planet.rotation_period=12 h"])

See README.md in this directory for the document format. CPU only.
"""
from tropoi.run.experiment.catalog import (PATH_VARIABLE, definitions, find, load,
                                           resolve)
from tropoi.run.experiment.document import Document, DocumentError
from tropoi.run.experiment.models import MODELS, Resolved, RunControl

__all__ = ["MODELS", "PATH_VARIABLE", "Document", "DocumentError", "Resolved",
           "RunControl", "configure", "definitions", "find", "load", "resolve"]


def configure(target: str, *overrides: str, definitions_dirs=()):
    """The resolved solver configuration of an experiment (CPU only)."""
    return resolve(target, list(overrides), definitions_dirs)[1].config
